# The particle-filter adapters over the shared dynamics and observation model, and the online
# PF + Liu-West engine.

# Under `threads = true` LLPF propagates particles in `@threads :static` loops, so noisy draws
# come from one Xoshiro stream per thread, all seeded from a single draw of the caller's rng.
struct PerThreadRNGs{R <: Random.AbstractRNG}
    rngs::Vector{R}
end

function _per_thread_rngs(rng::Random.AbstractRNG)
    seeder = Random.Xoshiro(rand(rng, UInt64))
    return PerThreadRNGs([Random.Xoshiro(rand(seeder, UInt64)) for _ in 1:Threads.maxthreadid()])
end

@inline _local_rng(pool::PerThreadRNGs) = pool.rngs[Threads.threadid()]
@inline _local_rng(rng::Random.AbstractRNG) = rng

# Reseed a threaded filter's per-thread noise streams from one value; an unthreaded filter draws
# its noise from `filter.rng`, which the caller reseeds.
_reseed_pool!(::Random.AbstractRNG, _seed) = nothing
function _reseed_pool!(pool::PerThreadRNGs, seed)
    seeder = Random.Xoshiro(seed)
    foreach(rng -> Random.seed!(rng, rand(seeder, UInt64)), pool.rngs)
    return nothing
end

"""
    build_pf_dynamics(dynamics, layout; rng = Random.default_rng(), learned = nothing, threads = false)
        -> pf_dynamics(x, u, p, t, noise = false)

Adapt the augmented `dynamics` from [`build_full_dynamics`](@ref) to the `AdvancedParticleFilter`
convention: `noise = true` draws the process noise (and fires the jump drivers) from `rng`, or
from a per-thread pool when `threads = true`, so a seeded run reproduces for a fixed thread count.
With `learned` each particle's tail overrides `p` and is carried forward unchanged.
"""
function build_pf_dynamics(
        dynamics, layout::StateLayout; rng = Random.default_rng(), learned = nothing, threads::Bool = false,
    )
    nw = n_latent(layout) + length(layout.accumulator_indices)
    zerow = zeros(nw)
    slots = learned === nothing ? (1:0) : hyper_range(learned)
    noise_rng = threads ? _per_thread_rngs(rng) : rng
    @inline function pf_dynamics(x, u, p, t, noise = false)
        r = noise ? _local_rng(noise_rng) : nothing
        w = noise ? randn(r, nw) : zerow
        learned === nothing && return dynamics(x, u, p, t, w, r)
        return [dynamics(x, u, _effective_params(learned, p, x), t, w, r); x[slots]]
    end
    return pf_dynamics
end

"""
    build_pf_measurement(layout, obs_specs, stochastic; rng = Random.default_rng(), learned = nothing)
        -> pf_measure(x, u, p, t, noise = false)

The particle filter's measurement: the observation means (floored at `1e-6`), or with
`noise = true` a draw from the exact observation distribution via [`sample_observation`](@ref).
"""
function build_pf_measurement(
        layout::StateLayout, obs_specs::Tuple{Vararg{ObservationSpec}}, stochastic::StochasticUpdate;
        rng = Random.default_rng(), learned = nothing,
    )
    specs = _resolve_specs(obs_specs, layout)
    accumulators = layout.accumulator_indices
    extract = stochastic.extract
    n_val = Val(length(specs))
    @inline function pf_measure(x, u, p, t, noise = false)
        p_eff = _effective_params(learned, p, x)
        latent = extract(x)
        means = _observation_means(specs, x, latent, p_eff, t, accumulators, n_val)
        noise || return SVector(map(m -> max(m, 1.0e-6), means))
        return SVector(ntuple(i -> sample_observation(specs[i].noise_spec, means[i], latent, p_eff, t, rng), n_val))
    end
    return pf_measure
end

# Kish effective sample size, `(Σw)² / Σw²`.
function _effective_sample_size(weights)
    total, sq = sum(weights), sum(abs2, weights)
    return (total > 0 && sq > 0) ? Float64(total^2 / sq) : 0.0
end

function _weighted_sample_indices(weights, n_draws::Integer, rng)
    cumulative = cumsum(weights)
    total = cumulative[end]
    isfinite(total) && total > 0 || throw(ArgumentError("particle weights must have a positive finite sum, got $total"))
    return [searchsortedfirst(cumulative, rand(rng) * total) for _ in 1:n_draws]
end

# Initial particle distribution whose model state is a function of the particle's own sampled
# parameters: draw the tail from `tail_prior`, rebuild the state through `build_x0`, add the
# per-compartment noise the shared `P0` would have applied, and pass it to the model's
# `initial_particle`.
struct ParameterDependentInitial{F, D, L, H, S, Q}
    build_x0::F
    tail_prior::D
    learned::L
    base_hyperparams::H
    model_sd::S
    initial_particle::Q
end

Base.length(d::ParameterDependentInitial) = length(d.model_sd) + length(d.tail_prior)

function Base.rand(rng::Random.AbstractRNG, d::ParameterDependentInitial)
    θ = rand(rng, d.tail_prior)
    hyperparams = merge(d.base_hyperparams, d.learned.extract(vcat(zeros(length(d.model_sd)), θ)))
    x0 = d.build_x0(hyperparams)
    return vcat(d.initial_particle(rng, hyperparams, x0 .+ d.model_sd .* randn(rng, length(x0))), θ)
end

"""
    PFLiuWestEngine

PF + Liu-West: one persistent particle cloud carrying the learned hyperparameters in its tail,
assimilating only the observations it has not yet seen.
"""
struct PFLiuWestEngine{C <: EngineCore, F, L <: LearnedHyperparams, U, R} <: InferenceEngine
    core::C
    filter_cfg::PF
    hyper::LiuWest
    filter::F
    learned::L
    update!::U
    rng::R
    resampling_rng::Random.Xoshiro
end

function build_inference(
        filter::PF, hyper::LiuWest, model::EpiModel;
        dt, supersample = 2, integrator::Type{<:AbstractIntegrator} = Rk4, n_ahead, n_draws = 2000, rng = Random.default_rng(),
    )
    _validate(filter)
    _validate(hyper)
    core = EngineCore(model, EngineSettings(; dt, supersample, integrator, n_ahead, n_draws), 0.0)
    (; assembly, settings) = core
    layout, base = model.layout, model.hyperparams
    learned = build_learned_hyperparams(model.priors, layout)
    as_days(entries) = Dict{Symbol, Float64}(Symbol(k) => Float64(v) for (k, v) in entries)
    forgetting = merge(as_days(pairs(model.forgetting_memory_days)), as_days(hyper.forgetting_memory_days))
    _check_liu_west_coupling(model.joint_prior, model, forgetting)
    update! = build_hyperparam_updater(
        learned; discount = hyper.discount, jitter_floor_fraction = hyper.jitter_floor_fraction,
        forgetting_memory_days = forgetting, rng, dt = settings.dt, moments = prior_moments(core.bundle),
    )
    pf_dynamics = build_pf_dynamics(assembly.dynamics, layout; rng, learned, threads = filter.threads)
    pf_measure = build_pf_measurement(layout, model.observation, model.stochastic; rng, learned)
    logpdf = build_measurement_logpdf(layout, model.observation, model.stochastic; learned)

    θ0 = collect(learned.to_unconstrained(NamedTuple{learned.names}(Tuple(base[n] for n in learned.names))))
    learned_variance = [
        Float64(get(model.initial_learned_variance, name, prior_unconstrained_variance(prior)))
            for (name, prior) in zip(learned.names, learned.priors)
    ]
    P0 = _initial_state_covariance(layout, initial_state(model), learned_variance; latent_variance = model.initial_latent_variance)
    d = layout.total_dim
    d0 = ParameterDependentInitial(
        model.build_x0, _initial_learned(model.joint_prior, core.bundle, θ0, diag(P0)[(d + 1):end]), learned, base,
        sqrt.(diag(P0)[1:d]), model.initial_particle,
    )
    pf = AdvancedParticleFilter(
        filter.n_particles, pf_dynamics, pf_measure, logpdf, nothing, d0;
        p = base, ny = assembly.n_obs, nu = 0, rng, Ts = settings.dt, threads = filter.threads,
    )
    reset!(pf)
    # LowLevelParticleFilters resamples from the task-local stream; the engine owns one instead,
    # drawn without consuming `rng`.
    resampling_rng = Random.Xoshiro(rand(copy(rng), UInt64))
    return PFLiuWestEngine(core, filter, hyper, pf, learned, update!, rng, resampling_rng)
end

# Predict with the engine's resampling stream lent to the task, then hand the task its own back,
# so a fork's resampling is invisible to its parent and to anything else on the task.
function _predict_lw!(e::PFLiuWestEngine, t)
    task_rng = Random.default_rng()
    before = copy(task_rng)
    copy!(task_rng, e.resampling_rng)
    try
        predict!(e.filter, _NO_INPUT, e.core.model.hyperparams, t)
    finally
        copy!(e.resampling_rng, task_rng)
        copy!(task_rng, before)
    end
    return e
end

# The learned slots start around their starting values with independent priors, and are drawn
# from the prior itself when it is coupled.
_initial_learned(::Independent, _bundle, θ0, variance) = MvNormal(θ0, Matrix(Diagonal(variance)))
_initial_learned(::PriorCoupling, bundle, _θ0, _variance) = _PriorSampler(bundle)

# Liu-West keeps a coupled prior's moments, not its shape: per-parameter initial variances and the
# marginal Gaussian forgetting would treat the coupled parameters as independent.
_check_liu_west_coupling(::Independent, _model, _forgetting) = nothing
function _check_liu_west_coupling(coupling::PriorCoupling, model, forgetting)
    coupled = joint_prior_parameters(coupling)
    isempty(intersect(keys(model.initial_learned_variance), keys(model.priors))) ||
        throw(ArgumentError("a joint prior starts the learned slots from the prior; drop initial_learned_variance overrides"))
    all(n -> !isfinite(get(forgetting, n, Inf)), coupled) ||
        throw(ArgumentError("forgetting is unsupported for the parameters $coupled under a joint prior; use Inf"))
    return nothing
end

function fit_forecast!(
        e::PFLiuWestEngine, observations, forecast_number;
        update_range = LLPF.index(e.filter):length(observations), emit_forecast::Bool = true,
    )
    T = _validate_fit(observations, update_range, forecast_number)
    (; model, settings) = e.core
    pf, layout, s, base, learned = e.filter, model.layout, settings, model.hyperparams, e.learned
    first(update_range) == LLPF.index(pf) || throw(
        ArgumentError(
            "the particle cloud has assimilated grid slots 1:$(LLPF.index(pf) - 1), so update_range must " *
                "start at $(LLPF.index(pf)); got $(first(update_range)):$(last(update_range)). Call " *
                "`reset!(engine.filter)` to replay from the start.",
        )
    )
    ys = _observation_vectors(observations)
    n_particles = e.filter_cfg.n_particles
    fitted = Matrix{Float64}(undef, length(update_range), pf.ny)
    ess, latent_path, latent_path_sd = Float64[], Vector{Vector{Float64}}(), Vector{Vector{Float64}}()
    final_particles = final_weights = nothing
    n_updates = length(update_range)
    progress_interval = max(cld(n_updates, 10), 1)
    @info "PF: assimilating observations" forecast_number observations_to_assimilate = n_updates total_observations =
        T particles = n_particles
    for (progress, k) in enumerate(update_range)
        t = (k - 1) * s.dt
        observed = ys[k] !== missing
        observed && correct!(pf, _NO_INPUT, ys[k], base, t)
        cloud, weights = particles(pf), expweights(pf)
        wsum = sum(weights)
        observed && push!(ess, _effective_sample_size(weights))
        fitted[progress, :] = sum(weights[i] * pf.measurement(cloud[i], _NO_INPUT, base, t, false) for i in eachindex(cloud)) / wsum
        latent_mean, latent_sd = _cloud_latent_moments(cloud, weights, layout.latent_range)
        push!(latent_path, latent_mean)
        push!(latent_path_sd, latent_sd)
        if emit_forecast && k == last(update_range)
            final_particles, final_weights = deepcopy(cloud), copy(weights)
        end
        observed && e.update!(state(pf).xprev, weights)
        _predict_lw!(e, t)
        (progress == 1 || progress == n_updates || progress % progress_interval == 0) &&
            @info "PF: assimilation progress" forecast_number completed = progress total = n_updates observation_index = k
    end
    latents = _stack_latents(latent_path, latent_path_sd, length(layout.latent_names))
    emit_forecast || return ForecastResult(; fitted_means = fitted, summary = _summary(), latents)

    @info "PF: generating forecast ensemble" forecast_number draws = s.n_draws horizons = s.n_ahead
    forecast_filter = deepcopy(pf)   # forecast sampling must not touch the live filter's RNG
    initial_states = final_particles[_weighted_sample_indices(final_weights, s.n_draws, forecast_filter.rng)]
    samples, latent_samples = forecast_ensemble(
        forecast_filter, initial_states, base;
        n_ahead = s.n_ahead, t0 = (T - 1) * s.dt, dt = s.dt, latent_range = layout.latent_range, n_obs = pf.ny,
    )

    summary = _summary()
    function summarise!(name, values)
        for (stat, q) in (("q05", 0.05), ("q50", 0.5), ("q95", 0.95))
            push!(summary, (string(name), stat, quantile(values, q)))
        end
        push!(summary, (string(name), "mean", sum(values) / length(values)))
        return nothing
    end
    # `sd_ratio` is the filtered cloud's sd over the prior's (unconstrained): a collapsed cloud
    # reads far below 1 while its quantiles merely look precise.
    _, V = _weighted_theta_moments(_theta_block(final_particles, learned), final_weights)
    prior_variance = diag(last(prior_moments(e.core.bundle)))
    for (slot, name) in enumerate(learned.names)
        summarise!(name, [learned.extract(p)[name] for p in initial_states])
        push!(summary, (string(name), "sd_ratio", sqrt(max(V[slot, slot], 0.0) / prior_variance[slot])))
    end
    derived = model.derived_hyperparameters
    if derived !== nothing && !isempty(initial_states)
        values = [derived(merge(base, learned.extract(p))) for p in initial_states]
        for name in keys(first(values))
            summarise!(name, [Float64(v[name]) for v in values])
        end
    end
    if !isempty(ess)
        fraction = ess ./ n_particles
        for (stat, value) in (("ess_frac_min", minimum(fraction)), ("ess_frac_median", quantile(fraction, 0.5)), ("ess_frac_final", last(fraction)))
            push!(summary, ("particle_filter", stat, value))
        end
        minimum(fraction) < 0.02 && @warn(
            "PF: effective sample size collapsed; Liu-West estimates are frozen, not converged. " *
                "Raise `jitter_floor_fraction`, lower `discount`, or add particles.",
            forecast_number, min_ess_fraction = minimum(fraction), n_particles,
        )
    end
    append_latent_spread!(summary, layout.latent_names, _latent_sd(latent_samples))
    append_latent_audit!(summary, layout.latent_names, latent_path, 1:length(layout.latent_names); dt = s.dt)
    @info "PF: forecast complete" forecast_number learned_parameters = collect(learned.names)
    return ForecastResult(; quantiles = forecast_quantiles(samples), fitted_means = fitted, summary, samples, latents)
end
