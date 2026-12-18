# The split-mixture engine (experimental): a grid of PF + Liu-West members over one slow static,
# weighted by the forecast score of the mixture they form, shrunk towards a reference.

# One grid value: a PF + Liu-West engine with the slow static fixed at `value`.
mutable struct SplitMember{E <: PFLiuWestEngine, X}
    const engine::E
    const value::Float64                # the slow static on its model scale
    origin_cloud::Vector{X}             # the corrected cloud and weights at the last assimilated slot
    origin_weights::Vector{Float64}
    fitted::Matrix{Float64}             # `[slot, observation]` over the last advance
    latent_mean::Matrix{Float64}        # `[slot, latent]` over the last advance
    latent_sd::Matrix{Float64}
    ess::Vector{Float64}                # ESS fraction per slot of the last advance, NaN where unobserved
    failed::Bool
    failure::String
end

SplitMember(engine::PFLiuWestEngine, value::Real) = SplitMember(
    engine, Float64(value), similar(particles(engine.filter), 0), Float64[], zeros(0, 0), zeros(0, 0), zeros(0, 0),
    Float64[], false, "",
)

"""
    SplitMixtureEngine

Experimental. A grid of PF + Liu-West members over one slow static, weighted by the forecast score
of their mixture ([`SplitMixture`](@ref)). Each [`fit_forecast!`](@ref) appends slots: every member
filters them once, forecasts from the score origins among them, origins whose targets are now
observed join the score table, and the weights are refitted against the reference. A fork made
with [`reseed_split_mixture!`](@ref) filters and forecasts only.
"""
mutable struct SplitMixtureEngine{C <: EngineCore, S <: SplitMember, R} <: InferenceEngine
    const core::C
    const filter_cfg::PF
    const hyper::SplitMixture
    const parameter::Symbol
    const index::Int                    # of the slow static among the bundle's names
    const n_obs::Int
    members::Vector{S}
    grid::Vector{Float64}               # the slow static's unconstrained coordinate per member
    logprior::Vector{Float64}
    const reference::R                  # the reference's own engine, `nothing` for `PriorReference`
    table::CRPSTable
    pending::Dict{Int, Vector{Matrix{Float32}}}   # score origin => each member's draws, until scored
    moments::Vector{NTuple{2, Matrix{Float64}}}   # per scored origin: mean and second moment, `[member, horizon]`
    truth::Vector{Float64}              # the scored signal per assimilated slot, NaN where absent
    tabulated::Int                      # score origins already examined
    weights::Vector{Float64}
    logreference::Vector{Float64}
    rate::Float64
    n_eff::Float64
    sigma_bar::Float64
    last_score::Float64
    solver_iterations::Int
    solver_residual::Float64
    solver_converged::Bool
    slot::Int                           # next slot to assimilate
    failed_members::Int
    fork::Bool
    hyperparams::NamedTuple             # the mixture's estimates, merged over the model's
    score_seed::UInt64                  # reset by `restore_engine_state!`
    const rng_forecast::Random.Xoshiro
end

"""
    build_inference(filter::PF, hyper::SplitMixture, model; dt, supersample = 2, integrator = Rk4,
                    n_ahead, n_draws = 2000, rng = Random.default_rng())

Experimental. A [`SplitMixtureEngine`](@ref): one PF + Liu-West member per grid value of the slow
static, all started from one seed, and the reference's own filter. `rng` seeds the members, the
reference, the score forecasts and the forecast stream.
"""
function build_inference(
        filter::PF, hyper::SplitMixture, model::EpiModel;
        dt, supersample = 2, integrator::Type{<:AbstractIntegrator} = Rk4, n_ahead, n_draws = 2000, rng = Random.default_rng(),
    )
    _validate(filter)
    _validate(hyper)
    hyper.threads && filter.threads && throw(
        ArgumentError("split_mixture.threads and filter.pf.threads cannot both be true: threading is over members or over particles")
    )
    core = EngineCore(model, EngineSettings(; dt, supersample, integrator, n_ahead, n_draws), 0.0)
    bundle = core.bundle
    parameter = Symbol(only(hyper.parameters))
    index = findfirst(==(parameter), bundle.names)
    index === nothing && throw(
        ArgumentError("split_mixture.parameters names $parameter, which is not a learned parameter (learned: $(collect(bundle.names)))")
    )
    maximum(hyper.score.horizons) <= n_ahead || throw(
        ArgumentError("split_mixture.score.horizons reach $(maximum(hyper.score.horizons)) steps but n_ahead is $n_ahead")
    )
    centre, covariance = prior_moments(bundle)
    spread = sqrt(covariance[index, index])
    grid = collect(range(centre[index] - hyper.grid_span * spread, centre[index] + hyper.grid_span * spread; length = hyper.grid_points))
    at(u) = (full = collect(Float64, centre); full[index] = u; full)
    logprior = [Float64(prior_logpdf(bundle, at(u))) for u in grid]
    score_seed = rand(rng, UInt64)
    rng_forecast = Random.Xoshiro(rand(rng, UInt64))
    # One seed for every member: common random numbers cut the noise in score differences
    # between neighbouring grid values.
    member_seed = rand(rng, UInt64)
    members = map(grid) do u
        value = Float64(constrained_values(bundle, at(u))[parameter])
        fixed = with_fixed_hyperparams(model, NamedTuple{(parameter,)}((value,)))
        engine = build_inference(
            filter, hyper.liu_west, fixed;
            dt, supersample, integrator, n_ahead, n_draws, rng = Random.Xoshiro(member_seed),
        )
        SplitMember(engine, value)
    end
    n_obs = first(members).engine.filter.ny
    hyper.score.signal <= n_obs || throw(
        ArgumentError("split_mixture.score.signal = $(hyper.score.signal) but the model has $n_obs observation signals")
    )
    reference = _build_reference(hyper.reference, model; dt, supersample, integrator, n_ahead, n_draws, rng)
    return SplitMixtureEngine(
        core, filter, hyper, parameter, index, n_obs, members, grid, logprior, reference, CRPSTable(length(grid)),
        Dict{Int, Vector{Matrix{Float32}}}(), NTuple{2, Matrix{Float64}}[], Float64[], 0, Float64[], Float64[],
        NaN, NaN, NaN, NaN, 0, NaN, false, 1, 0, false, model.hyperparams, score_seed, rng_forecast,
    )
end

_build_reference(::PriorReference, model; kwargs...) = nothing
_build_reference(r::LiuWestReference, model; rng, kwargs...) = build_inference(
    PF(n_particles = r.n_particles, threads = r.threads), r.liu_west, model; kwargs..., rng = Random.Xoshiro(rand(rng, UInt64)),
)

_fit_reference!(::PriorReference, e::SplitMixtureEngine, observations, forecast_number, update_range) = nothing
_fit_reference!(::LiuWestReference, e::SplitMixtureEngine, observations, forecast_number, update_range) =
    fit_forecast!(e.reference, observations, forecast_number; update_range, emit_forecast = false)

# Score origins sit on a fixed grid of slots.
_split_origin_slot(h::SplitMixture, o::Integer) = h.score_warmup + (o - 1) * h.score_stride
_split_is_origin(h::SplitMixture, k::Integer) = k >= h.score_warmup && (k - h.score_warmup) % h.score_stride == 0
_split_origin_index(h::SplitMixture, k::Integer) = (k - h.score_warmup) ÷ h.score_stride + 1
_split_n_origins(h::SplitMixture, T::Integer) = T < h.score_warmup ? 0 : (T - h.score_warmup) ÷ h.score_stride + 1

_split_threads(e::SplitMixtureEngine) = e.hyper.threads && Threads.nthreads() > 1

function _foreach_member(f, members; threads::Bool)
    threads || return foreach(f, members)
    previous_blas_threads = BLAS.get_num_threads()
    BLAS.set_num_threads(1)
    try
        Threads.@threads for member in members
            f(member)
        end
    finally
        BLAS.set_num_threads(previous_blas_threads)
    end
    return nothing
end

# Forecast paths from score origin `o` at slot `k`, on the log(y + 1) scale. Every member uses the
# origin's one seed, as it shares its filter seed: common random numbers across the grid.
function _split_score_draws(e::SplitMixtureEngine, m::SplitMember, cloud, weights, k::Integer, o::Integer)
    score, dt = e.hyper.score, e.core.settings.dt
    rng = Random.Xoshiro(hash(o, e.score_seed))
    initial_states = cloud[_weighted_sample_indices(weights, score.draws, rng)]
    forecaster = deepcopy(m.engine.filter)
    Random.seed!(forecaster.rng, rand(rng, UInt64))
    samples, _ = forecast_ensemble(
        forecaster, initial_states, m.engine.core.model.hyperparams;
        n_ahead = maximum(score.horizons), t0 = (k - 1) * dt, dt, n_obs = e.n_obs,
    )
    return Float32.(log1p.(samples[score.horizons, :, score.signal]))
end

# Filter member `i` through `range`: correct, Liu-West update of its own statics, predict. With
# `score`, forecast from each score origin; with `capture`, keep the corrected cloud at the last
# slot, or the predicted cloud when `range` is empty. A non-finite likelihood, weight or forecast
# marks the member failed.
function _advance_split_member!(e::SplitMixtureEngine, i::Integer, ys, range; score::Bool, capture::Bool)
    m = e.members[i]
    lw, dt = m.engine, e.core.settings.dt
    pf, base = lw.filter, lw.core.model.hyperparams
    latent_range = lw.core.model.layout.latent_range
    m.fitted = zeros(length(range), e.n_obs)
    m.latent_mean = zeros(length(range), length(latent_range))
    m.latent_sd = zeros(length(range), length(latent_range))
    m.ess = fill(NaN, length(range))
    LLPF.index(pf) == first(range) || error("member filter is at slot $(LLPF.index(pf)), not $(first(range))")
    for (j, k) in enumerate(range)
        t = (k - 1) * dt
        observed = ys[k] !== missing
        if observed
            ll = first(correct!(pf, _NO_INPUT, ys[k], base, t))
            isfinite(ll) || (m.failed = true; return m)
        end
        cloud, weights = particles(pf), expweights(pf)
        total = sum(weights)
        (isfinite(total) && total > 0) || (m.failed = true; return m)
        m.fitted[j, :] .= sum(weights[p] * pf.measurement(cloud[p], _NO_INPUT, base, t, false) for p in eachindex(cloud)) / total
        latent_mean, latent_sd = _cloud_latent_moments(cloud, weights, latent_range)
        m.latent_mean[j, :] .= latent_mean
        m.latent_sd[j, :] .= latent_sd
        observed && (m.ess[j] = _effective_sample_size(weights) / length(cloud))
        if score && _split_is_origin(e.hyper, k)
            o = _split_origin_index(e.hyper, k)
            draws = _split_score_draws(e, m, cloud, weights, k, o)
            all(isfinite, draws) || (m.failed = true; return m)
            e.pending[o][i] = draws
        end
        if capture && k == last(range)
            m.origin_cloud, m.origin_weights = deepcopy(cloud), copy(weights)
        end
        observed && lw.update!(state(pf).xprev, weights)
        predict!(pf, _NO_INPUT, base, t)
    end
    capture && isempty(range) && (m.origin_cloud = deepcopy(particles(pf)); m.origin_weights = copy(expweights(pf)))
    return m
end

function _advance_split!(e::SplitMixtureEngine, ys, range; score::Bool, capture::Bool)
    if score
        for k in range
            _split_is_origin(e.hyper, k) || continue
            e.pending[_split_origin_index(e.hyper, k)] = Vector{Matrix{Float32}}(undef, length(e.members))
        end
    end
    # A grid value far out in the prior can make the filter throw instead of returning a
    # non-finite likelihood. Either way that member is unusable, not the run.
    _foreach_member(eachindex(e.members); threads = _split_threads(e)) do i
        try
            _advance_split_member!(e, i, ys, range; score, capture)
        catch failure
            failure isa InterruptException && rethrow()
            e.members[i].failed = true
            e.members[i].failure = sprint(showerror, failure)
        end
    end
    return nothing
end

function _drop_failed_split!(e::SplitMixtureEngine)
    failed = findall(m -> m.failed, e.members)
    isempty(failed) && return nothing
    keep = setdiff(eachindex(e.members), failed)
    first_failure = e.members[first(failed)].failure
    reason = isempty(first_failure) ? "non-finite likelihood, weights or forecast draws" : first_failure
    length(keep) >= 2 || error("split mixture: fewer than two grid values are left after the filter failed: $reason")
    @warn "split mixture: dropping grid values the filter failed on" failed = length(failed) values = [e.members[i].value for i in failed] first_reason = reason
    e.failed_members += length(failed)
    e.members, e.grid, e.logprior = e.members[keep], e.grid[keep], e.logprior[keep]
    _keep!(e.table, keep)
    e.moments = [(mu[keep, :], m2[keep, :]) for (mu, m2) in e.moments]
    for (o, draws) in e.pending
        e.pending[o] = draws[keep]
    end
    isempty(e.weights) || (e.weights = e.weights[keep] ./ sum(e.weights[keep]))
    return nothing
end

_split_truth(score::MarginalCRPS, y) = (y === missing || ismissing(y[score.signal])) ? NaN : Float64(y[score.signal])

# Add to the score table the origins whose furthest target is now observed.
function _tabulate_split!(e::SplitMixtureEngine)
    score = e.hyper.score
    resolved = _split_n_origins(e.hyper, length(e.truth) - maximum(score.horizons))
    for o in (e.tabulated + 1):resolved
        slot = _split_origin_slot(e.hyper, o)
        draws = pop!(e.pending, o)
        outcome = [log1p(e.truth[slot + h]) for h in score.horizons]
        _add_crps_origin!(e.table, score, draws, outcome) || continue
        horizons = eachindex(score.horizons)
        mu = [sum(Float64, view(d, h, :)) / size(d, 2) for d in draws, h in horizons]
        m2 = [sum(x -> abs2(Float64(x)), view(d, h, :)) / size(d, 2) for d in draws, h in horizons]
        push!(e.moments, (mu, m2))
    end
    e.tabulated = max(e.tabulated, resolved)
    return nothing
end

_normalised(logweights) = exp.(logweights .- logsumexp(logweights))

# The reference as weights on the grid.
_reference_weights(::PriorReference, e::SplitMixtureEngine) = _normalised(e.logprior)
function _reference_weights(r::LiuWestReference, e::SplitMixtureEngine)
    source = e.reference
    cloud, w = particles(source.filter), expweights(source.filter)
    u = [unconstrained_values(e.core.bundle, source.learned.extract(p))[e.index] for p in cloud]
    w = w ./ sum(w)
    centre = dot(w, u)
    u = centre .+ r.inflation .* (u .- centre)
    spread = sqrt(dot(w, abs2.(u .- centre)))
    # A weighted kernel density on the grid. The bandwidth never falls below half a grid step, so
    # a cloud narrower than the grid still lands on its nearest values.
    step_size = (last(e.grid) - first(e.grid)) / (length(e.grid) - 1)
    bandwidth = max(1.06 * spread * _effective_sample_size(w)^(-1 / 5), step_size / 2)
    density = [sum(w[p] * exp(-0.5 * abs2((x - u[p]) / bandwidth)) for p in eachindex(u)) for x in e.grid]
    total = sum(density)
    prior = _normalised(e.logprior)
    total > 0 || return prior
    return (1 - r.prior_share) .* density ./ total .+ r.prior_share .* prior
end

_split_rate(r::FixedRate, ::SplitMixtureEngine, _b) = (; rate = r.rate, n_eff = NaN, sigma_bar = NaN)
function _split_rate(r::SpreadMatchedRate, e::SplitMixtureEngine, b)
    score, n = e.hyper.score, e.table.n
    n > 0 || return (; rate = 0.0, n_eff = 0.0, sigma_bar = NaN)
    n_eff = min(n, n * e.hyper.score_stride / maximum(score.horizons))
    # The pooled predictive variance per horizon of the reference-weighted mixture.
    variance = zeros(length(score.horizons))
    for (mu, m2) in e.moments
        variance .+= max.(vec(b' * m2) .- abs2.(vec(b' * mu)), 0.0)
    end
    sigma = sqrt.(variance ./ length(e.moments))
    precision = sum(s -> 1 / max(s, 1.0e-6), sigma) / length(sigma)
    return (; rate = r.multiplier * _CRPS_INFORMATION_RATIO * n_eff * precision, n_eff, sigma_bar = 1 / precision)
end

function _refit_split!(e::SplitMixtureEngine)
    b = _reference_weights(e.hyper.reference, e)
    e.logreference = log.(b)
    (; rate, n_eff, sigma_bar) = _split_rate(e.hyper.learning_rate, e, b)
    e.rate, e.n_eff, e.sigma_bar = rate, n_eff, sigma_bar
    fit = fit_mixture_weights(e.table, e.logreference; rate)
    fit.converged || @warn "split mixture: the weight solve did not converge" iterations = fit.iterations residual = fit.residual rate
    e.weights, e.last_score = fit.weights, fit.score
    e.solver_iterations, e.solver_residual, e.solver_converged = fit.iterations, fit.residual, fit.converged
    return fit
end

# The fast statics as the mixture holds them: every member's cloud, weighted by the member's
# weight times the particle's.
function _split_fast_statics(e::SplitMixtureEngine)
    names = first(e.members).engine.learned.names
    values = Dict(name => Float64[] for name in names)
    weights = Float64[]
    for (i, m) in enumerate(e.members)
        e.weights[i] > 0 || continue
        cloud, w = particles(m.engine.filter), expweights(m.engine.filter)
        scale = e.weights[i] / sum(w)
        for p in eachindex(cloud)
            learned = m.engine.learned.extract(cloud[p])
            foreach(name -> push!(values[name], Float64(learned[name])), names)
            push!(weights, scale * w[p])
        end
    end
    return names, values, weights
end

function _split_summary!(e::SplitMixtureEngine)
    summary = _summary()
    slow = [m.value for m in e.members]
    reference = exp.(e.logreference)
    push!(summary, (string(e.parameter), "estimate", dot(e.weights, slow)))
    for (stat, q) in (("q05", 0.05), ("q50", 0.5), ("q95", 0.95))
        push!(summary, (string(e.parameter), "mixture_" * stat, _weighted_quantile(slow, e.weights, q)))
        push!(summary, (string(e.parameter), "reference_" * stat, _weighted_quantile(slow, reference, q)))
    end
    names, values, weights = _split_fast_statics(e)
    estimates = Dict{Symbol, Float64}(e.parameter => dot(e.weights, slow))
    for name in names
        estimates[name] = dot(weights, values[name]) / sum(weights)
        push!(summary, (string(name), "mean", estimates[name]))
        for (stat, q) in (("q05", 0.05), ("q50", 0.5), ("q95", 0.95))
            push!(summary, (string(name), stat, _weighted_quantile(values[name], weights, q)))
        end
    end
    learned = Tuple(keys(estimates))
    e.hyperparams = merge(e.core.model.hyperparams, NamedTuple{learned}(Tuple(estimates[name] for name in learned)))
    for (stat, value) in (
            ("members", Float64(length(e.members))), ("weight_ess", _effective_sample_size(e.weights)),
            ("max_weight", maximum(e.weights)), ("failed_members", Float64(e.failed_members)),
            ("learning_rate", e.rate), ("n_eff", e.n_eff), ("sigma_bar", e.sigma_bar),
            ("scored_origins", Float64(e.table.n)), ("mean_score", e.fork ? NaN : e.last_score),
            ("solver_iterations", Float64(e.solver_iterations)), ("solver_residual", e.solver_residual),
            ("solver_converged", Float64(e.solver_converged)),
            ("kl_from_reference", _kl(e.weights, log.(e.weights), e.logreference)),
        )
        push!(summary, ("split_mixture", stat, value))
    end
    return summary
end

# Forecast draws from the members by weight, each from the member's captured cloud by particle
# weight (`predicted` when that cloud is already at the first target); `labels[j]` is draw `j`'s member.
function _split_forecast(e::SplitMixtureEngine, T::Integer; predicted::Bool = false)
    s = e.core.settings
    labels = _weighted_sample_indices(e.weights, s.n_draws, e.rng_forecast)
    samples = zeros(s.n_ahead, s.n_draws, e.n_obs)
    seeds = rand(e.rng_forecast, UInt64, length(e.members))
    for (i, m) in enumerate(e.members)
        indices = findall(==(i), labels)
        isempty(indices) && continue
        rng = Random.Xoshiro(seeds[i])
        forecaster = deepcopy(m.engine.filter)
        Random.seed!(forecaster.rng, rand(rng, UInt64))
        initial_states = m.origin_cloud[_weighted_sample_indices(m.origin_weights, length(indices), rng)]
        paths, _ = forecast_ensemble(
            forecaster, initial_states, m.engine.core.model.hyperparams;
            n_ahead = s.n_ahead, t0 = (T - 1) * s.dt, s.dt, e.n_obs, predicted,
        )
        all(isfinite, paths) || error("split mixture: the member at $(e.parameter) = $(m.value) produced non-finite forecast paths")
        samples[:, indices, :] = paths
    end
    return samples, labels
end

# The members' filtered latents as one mixture per slot (total variance over the grid weights),
# and their weighted ESS fraction.
function _split_paths(e::SplitMixtureEngine)
    w, members = e.weights, e.members
    mean = sum(w[i] .* members[i].latent_mean for i in eachindex(members))
    second = sum(w[i] .* (members[i].latent_sd .^ 2 .+ members[i].latent_mean .^ 2) for i in eachindex(members))
    ess_fraction = sum(w[i] .* members[i].ess for i in eachindex(members))
    return (; mean, sd = sqrt.(max.(second .- mean .^ 2, 0.0))), ess_fraction
end

function fit_forecast!(
        e::SplitMixtureEngine, observations, forecast_number;
        update_range = e.slot:length(observations), emit_forecast::Bool = true,
    )
    T = _validate_fit(observations, update_range, forecast_number)
    first(update_range) == e.slot && step(update_range) == 1 || throw(
        ArgumentError("the split mixture appends to its history: update_range must start at slot $(e.slot), got $(first(update_range)):$(last(update_range))")
    )
    ys = _observation_vectors(observations)
    # A fork keeps its parent's weights, unless it is itself the first call (no settled data
    # reached the persistent engine), when it takes the reference as they are. With nothing to
    # assimilate the weights stand as they are too.
    fitting = (!e.fork && !isempty(update_range)) || isempty(e.weights)
    @info "split mixture: assimilating observations" forecast_number observations_to_assimilate = length(update_range) total_observations = T members = length(e.members) parameter = e.parameter
    fitting && _fit_reference!(e.hyper.reference, e, observations, forecast_number, update_range)
    _advance_split!(e, ys, update_range; score = !e.fork, capture = emit_forecast)
    if e.fork
        broken = findfirst(m -> m.failed, e.members)
        broken === nothing || error(
            "split mixture: the member at $(e.parameter) = $(e.members[broken].value) failed in a forecast fork, which cannot refit the weights"
        )
    else
        _drop_failed_split!(e)
        append!(e.truth, (_split_truth(e.hyper.score, ys[k]) for k in update_range))
        _tabulate_split!(e)
    end
    e.slot = T + 1
    fitting && _refit_split!(e)
    fitted_means = sum(e.weights[i] .* e.members[i].fitted for i in eachindex(e.members))
    latents, ess_fraction = _split_paths(e)
    summary = _split_summary!(e)
    for m in e.members
        m.fitted = zeros(0, e.n_obs)
        m.latent_mean = m.latent_sd = zeros(0, 0)
        m.ess = Float64[]
    end
    emit_forecast || return ForecastResult(; fitted_means, summary, latents, ess_fraction)
    samples, labels = _split_forecast(e, T; predicted = isempty(update_range))
    return ForecastResult(;
        quantiles = forecast_quantiles(samples), fitted_means, summary, samples, latents, ess_fraction,
        forecast_members = labels,
    )
end

"""
    reseed_split_mixture!(engine, seed) -> engine

Experimental. Turn an already copied [`SplitMixtureEngine`](@ref) into a forecast fork: reseed
every member's streams with one value (keeping the common random numbers), including a threaded
filter's per-thread noise streams, and the forecast stream, and stop it scoring or refitting.
Typically `reseed_split_mixture!(deepcopy(engine), seed)`.
"""
function reseed_split_mixture!(e::SplitMixtureEngine, seed::Integer)
    rng = Random.Xoshiro(seed)
    filter_seed = rand(rng, UInt64)
    foreach(m -> Random.seed!(m.engine.filter.rng, filter_seed), e.members)
    Random.seed!(e.rng_forecast, rand(rng, UInt64))
    pool_seed = rand(rng, UInt64)
    foreach(m -> _reseed_pool!(m.engine.filter.dynamics.noise_rng, pool_seed), e.members)
    e.fork = true
    return e
end

"""
    split_mixture_state(engine) -> (; parameter, values, weights, reference, learning_rate, scored_origins)

Experimental. A fitted [`SplitMixtureEngine`](@ref)'s grid: the slow static's `values` on its
model scale, their `weights`, and the `reference` weights they were shrunk towards.
"""
function split_mixture_state(e::SplitMixtureEngine)
    isempty(e.weights) && throw(ArgumentError("the split mixture has not been fitted"))
    return (;
        parameter = e.parameter, values = [m.value for m in e.members], weights = copy(e.weights),
        reference = exp.(e.logreference), learning_rate = e.rate, scored_origins = e.table.n,
    )
end
