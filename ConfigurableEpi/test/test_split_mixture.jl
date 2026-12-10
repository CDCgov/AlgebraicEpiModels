using Test, ConfigurableEpi, Random, Statistics, LinearAlgebra
import ScoringRules
import ConfigurableEpi as CE
import LowLevelParticleFilters as LLPF

include("split_mixture_fixtures.jl")

# Four learned parameters, two of them (`Rt_sigma_stat`, `phi`) coupled by the joint prior.
function split_coupled_model()
    layout = StateLayout((:X,), (:reports,), ())
    vf!(du, x, p, t) = (fill!(du, 0); nothing)
    return EpiModel(;
        vectorfield! = vf!, layout, stochastic = build_stochastic_update(layout, ()),
        observation = (WeightedStateSpec([:X], [1.0], NegBinomialNoise(phi = HyperPhi()); name = :reports),),
        hyperparams = (Rt_sigma_stat = 0.05, R0_baseline = 1.2, ascertainment_trend_wander = 0.1, phi = 250.0),
        priors = (
            Rt_sigma_stat = positive_gaussian(:Rt_sigma_stat, 0.05, 0.02), R0_baseline = positive_gaussian(:R0_baseline, 1.2, 0.3),
            ascertainment_trend_wander = positive_gaussian(:ascertainment_trend_wander, 0.1, 0.05),
            phi = positive_gaussian(:phi, 140.0, 50.0),
        ),
        initial_state = hp -> [100hp.R0_baseline, 0.0], joint_prior = RtNBVariancePrior(transmission_weight = 14.0),
    )
end

split_crps() = MarginalCRPS(horizons = [3, 6, 9], draws = 16, pairings = 3)
small_split(; kwargs...) = SplitMixture(;
    parameters = ["amp"], grid_points = 9, grid_span = 2.0, score_stride = 3, score_warmup = 6, score = split_crps(),
    reference = LiuWestReference(n_particles = 200), kwargs...,
)
build_split(hyper; seed = 7, n_particles = 40) = build_inference(
    PF(n_particles = n_particles, threads = false), hyper, bump_model();
    dt = 1.0, supersample = 1, n_ahead = 10, n_draws = 400, rng = Xoshiro(seed),
)
split_statistic(summary, parameter, name) = only(summary.value[(summary.parameter .== parameter) .& (summary.statistic .== name)])

@testset "a model with some learned parameters fixed" begin
    model = bump_model()
    fixed = with_fixed_hyperparams(model, (amp = 1.3,))
    @test keys(fixed.priors) == (:sigma_level,) && fixed.hyperparams.amp == 1.3
    @test fixed.hyperparams.sigma_level == model.hyperparams.sigma_level
    @test keys(model.priors) == (:amp, :sigma_level) && model.hyperparams.amp == 0.5
    @test_throws ArgumentError with_fixed_hyperparams(model, (scale = 2.0,))                 # not learned
    @test_throws ArgumentError with_fixed_hyperparams(model, (amp = 1.0, sigma_level = 0.1))  # nothing left to learn
    # Under a joint prior only the coupled parameters stay unfixable.
    coupled = split_coupled_model()
    @test keys(with_fixed_hyperparams(coupled, (R0_baseline = 1.4,)).priors) == (:Rt_sigma_stat, :ascertainment_trend_wander, :phi)
    @test with_fixed_hyperparams(coupled, (R0_baseline = 1.4,)).joint_prior === coupled.joint_prior
    @test_throws "joint prior" with_fixed_hyperparams(coupled, (phi = 100.0,))
end

@testset "the grid, its members and the reference filter" begin
    e = build_split(small_split())
    @test length(e.members) == 9 && e.parameter == :amp
    values = [m.value for m in e.members]
    @test issorted(values) && all(>(0), values)
    # Uniform in the slow static's unconstrained coordinate, two prior sds either side.
    @test diff(e.grid) ≈ fill(first(diff(e.grid)), 8)
    centre, covariance = prior_moments(e.core.bundle)
    @test [first(e.grid), last(e.grid)] ≈ [centre[1] - 2 * sqrt(covariance[1, 1]), centre[1] + 2 * sqrt(covariance[1, 1])]
    @test all(m -> m.engine.learned.names == (:sigma_level,), e.members)
    @test [m.engine.core.model.hyperparams.amp for m in e.members] == values
    @test e.reference.learned.names == (:amp, :sigma_level) && e.reference.filter_cfg.n_particles == 200
    @test build_split(small_split(reference = PriorReference())).reference === nothing
    @test isconcretetype(eltype(e.members))
end

@testset "weights follow the forecast score, shrunk towards the reference" begin
    ys = bump_data(Xoshiro(3), 150)
    e = build_split(small_split())
    result = fit_forecast!(e, ys, 1)
    @test result isa ForecastResult
    @test sum(e.weights) ≈ 1 && all(>=(0), e.weights)
    @test size(result.samples) == (10, 400) && all(isfinite, result.samples)
    @test length(result.fitted_means) == 150
    @test length(result.forecast_members) == 400 && all(in(eachindex(e.members)), result.forecast_members)
    # The filtered latents are the members' mixed over the grid weights; so is the ESS fraction.
    @test size(result.latents.mean) == size(result.latents.sd) == (150, length(e.core.model.layout.latent_names))
    @test all(isfinite, result.latents.mean) && all(>=(0), result.latents.sd)
    @test length(result.ess_fraction) == 150 && all(x -> isnan(x) || 0 < x <= 1, result.ess_fraction)
    @test all(m -> LLPF.index(m.engine.filter) == 151, e.members) && LLPF.index(e.reference.filter) == 151
    # Origins every 3 slots from 6 whose 9-step target is observed.
    scored = split_statistic(result.summary, "split_mixture", "scored_origins")
    @test scored == CE._split_n_origins(e.hyper, 150 - 9)
    @test isempty(setdiff(keys(e.pending), (scored + 1):CE._split_n_origins(e.hyper, 150)))
    @test length(e.moments) == scored
    # The plug-in rate: stride 3 against a longest horizon of 9, so three origins make one target.
    @test e.n_eff ≈ scored / 3
    @test e.rate ≈ CE._CRPS_INFORMATION_RATIO * e.n_eff / e.sigma_bar
    @test 0 < split_statistic(result.summary, "split_mixture", "solver_iterations") <= 500
    @test split_statistic(result.summary, "split_mixture", "solver_converged") == 1.0
    @test 0 <= split_statistic(result.summary, "split_mixture", "solver_residual") < 1.0e-4
    # The data's amplitude is 1; the prior's centre is 0.5.
    @test 0.7 < split_statistic(result.summary, "amp", "estimate") < 1.3
    @test split_statistic(result.summary, "amp", "mixture_q05") <= split_statistic(result.summary, "amp", "mixture_q95")
    @test 0 < split_statistic(result.summary, "sigma_level", "mean") < 0.3
    @test split_statistic(result.summary, "split_mixture", "kl_from_reference") >= 0
    @test e.hyperparams.amp == split_statistic(result.summary, "amp", "estimate")
    state = split_mixture_state(e)
    @test state.values == [m.value for m in e.members] && sum(state.reference) ≈ 1

    # No tilt returns the reference; a strong one departs from it towards what forecast well.
    untilted = build_split(small_split(learning_rate = FixedRate(rate = 0.0)))
    fit_forecast!(untilted, ys, 1; emit_forecast = false)
    @test untilted.weights ≈ exp.(untilted.logreference)
    tilted = build_split(small_split(learning_rate = FixedRate(rate = 200.0)))
    fit_forecast!(tilted, ys, 1; emit_forecast = false)
    @test exp.(tilted.logreference) ≈ exp.(untilted.logreference)
    @test tilted.weights != untilted.weights && tilted.last_score <= untilted.last_score
    # The prior reference needs no extra filter, and with no tilt it is the prior on the grid.
    prior_engine = build_split(small_split(reference = PriorReference(), learning_rate = FixedRate(rate = 0.0)))
    fit_forecast!(prior_engine, ys, 1; emit_forecast = false)
    @test prior_engine.weights ≈ CE._normalised(prior_engine.logprior)
    scored_prior = build_split(small_split(reference = PriorReference()))
    scored_result = fit_forecast!(scored_prior, ys, 1)
    @test split_statistic(scored_result.summary, "amp", "estimate") > dot(prior_engine.weights, [m.value for m in prior_engine.members])
    # A stretched reference is wider.
    spread(engine) = (b = exp.(engine.logreference); v = [m.value for m in engine.members]; sqrt(dot(b, abs2.(v .- dot(b, v)))))
    wide = build_split(small_split(reference = LiuWestReference(n_particles = 200, inflation = 3.0), learning_rate = FixedRate(rate = 0.0)))
    fit_forecast!(wide, ys, 1; emit_forecast = false)
    @test spread(wide) > 1.5 * spread(untilted)
end

@testset "appending, forking and reseeding" begin
    ys = bump_data(Xoshiro(5), 120)
    whole = build_split(small_split())
    fit_forecast!(whole, ys, 1; emit_forecast = false)
    chunked = build_split(small_split())
    for (call, T) in enumerate((40, 41, 77, 120))
        fit_forecast!(chunked, ys[1:T], call; emit_forecast = false)
    end
    # However the history was chunked, the scores and the weights are the same.
    @test chunked.table.n == whole.table.n && chunked.table.A ≈ whole.table.A
    @test chunked.weights ≈ whole.weights
    @test_throws ArgumentError fit_forecast!(chunked, ys, 5; update_range = 100:120)

    # A fork filters the remaining slots and forecasts; the persistent engine is untouched.
    persistent = build_split(small_split())
    persistent_result = fit_forecast!(persistent, ys[1:100], 1; emit_forecast = false)
    before = (weights = copy(persistent.weights), scored = persistent.table.n, truth = length(persistent.truth))
    fork = reseed_split_mixture!(deepcopy(persistent), 21)
    forked = fit_forecast!(fork, ys, 1; update_range = 101:120)
    @test all(isfinite, forked.samples) && fork.weights == before.weights
    @test fork.table.n == before.scored && length(fork.truth) == before.truth
    @test LLPF.index(fork.reference.filter) == 101   # the fork does not advance the reference
    @test persistent.weights == before.weights && all(m -> LLPF.index(m.engine.filter) == 101, persistent.members)
    @test isnan(split_statistic(forked.summary, "split_mixture", "mean_score"))
    # A fork carries the last persistent solve's diagnostics without solving again.
    for stat in ("solver_iterations", "solver_residual", "solver_converged")
        @test split_statistic(forked.summary, "split_mixture", stat) == split_statistic(persistent_result.summary, "split_mixture", stat)
    end
    # A fork that is itself the first call takes the reference as its weights.
    first_call = reseed_split_mixture!(build_split(small_split()), 4)
    first_result = fit_forecast!(first_call, ys[1:20], 1)
    @test first_call.weights ≈ exp.(first_call.logreference) && all(isfinite, first_result.samples)

    # The same seed gives the same run; a member the filter failed on is dropped with its scores.
    again = build_split(small_split())
    again_result = fit_forecast!(again, ys, 1)
    rerun = build_split(small_split())
    @test fit_forecast!(rerun, ys, 1).samples == again_result.samples && rerun.weights == again.weights
    again.members[2].failed = true
    @test_logs (:warn, r"dropping grid values") CE._drop_failed_split!(again)
    @test length(again.members) == 8 && length(again.grid) == 8 && size(again.table.B) == (8, 8)
    @test all(m -> size(first(m)) == (8, 3), again.moments) && sum(again.weights) ≈ 1
end

@testset "a particle-filter engine resamples from its own stream" begin
    ys = bump_data(Xoshiro(9), 40)
    engine() = build_inference(
        PF(n_particles = 50, threads = false), LiuWest(), bump_model(); dt = 1.0, supersample = 1, n_ahead = 5, n_draws = 50,
        rng = Xoshiro(2),
    )
    a, b = engine(), engine()
    Random.seed!(11)
    fit_forecast!(a, ys, 1; emit_forecast = false)
    Random.seed!(12)
    before = copy(Random.default_rng())
    fit_forecast!(b, ys, 1; emit_forecast = false)
    @test LLPF.particles(a.filter) == LLPF.particles(b.filter)   # the task stream does not matter
    @test Random.default_rng() == before                        # and is left as it was
end

@testset "the score table agrees with ScoringRules on the pooled draws" begin
    # The mixture's CRPS from ScoringRules, with each member's draws pooled at weight wᵢ / draws.
    function pooled_crps(draws, w, outcome)
        m = size(first(draws), 2)
        rows = findall(isfinite, outcome)
        return mean(rows) do r
            ScoringRules.crps(reduce(vcat, [d[r, :] for d in draws]), outcome[r]; w = repeat(w ./ m; inner = m))
        end
    end
    weightings = ([1 / 3, 1 / 3, 1 / 3], [0.7, 0.2, 0.1], [0.0, 0.0, 1.0])
    for (m, member_draws, atol) in (
            (8, (rng, centre) -> fill(centre, 4, 8), 1.0e-12),
            # The table pairs distinct draws only, so it differs from the empirical CRPS by O(1 / draws).
            (200, (rng, centre) -> centre .+ randn(rng, 4, 200), 0.02),
        )
        rng = Xoshiro(5)
        origins = [([member_draws(rng, c) for c in (-1.0, 0.0, 2.0)], [0.3, NaN, -0.5, 1.0]) for _ in 1:2]
        table = CE.CRPSTable(3)
        score = MarginalCRPS(horizons = [1, 2, 3, 4], draws = m, pairings = m - 1)
        @test all(CE._add_crps_origin!(table, score, draws, outcome) for (draws, outcome) in origins)
        for w in weightings
            @test CE._table_score(table, w) ≈ sum(pooled_crps(draws, w, outcome) for (draws, outcome) in origins) atol = atol
        end
    end
end

@testset "the weight fit makes a non-convex score estimate convex" begin
    table(A, B) = CE.CRPSTable(A, B, zeros(length(A)), 1)
    # Paired draws [0, 1] and [1, 0] at outcome 0.5 estimate B = I, whose objective has a maximum
    # at the uniform base along (1, -1). The two members are indistinguishable, so the base is right.
    flat = CE.fit_mixture_weights(table([0.5, 0.5], [1.0 0.0; 0.0 1.0]), zeros(2); rate = 10.0)
    @test flat.converged && flat.weights ≈ [0.5, 0.5]
    @test flat.score ≈ 0.25   # scored on the table as given

    # A noisy estimate: the fit is the global minimum of the objective on the convex table.
    rng = Xoshiro(4)
    positions = randn(rng, 6)
    noise = randn(rng, 6, 6)
    noisy = table(abs.(positions), [abs(a - b) for a in positions, b in positions] .+ 0.3 .* (noise .+ noise'))
    tangent = nullspace(ones(1, 6))
    @test maximum(eigvals(Symmetric(tangent' * noisy.B * tangent))) > 0.1
    convex = CE._convex(noisy)
    @test maximum(eigvals(Symmetric(tangent' * convex.B * tangent))) < 1.0e-12
    @test convex.A == noisy.A && ones(6)' * convex.B ≈ ones(6)' * noisy.B
    logbase = log.(rand(rng, 6))
    fit = CE.fit_mixture_weights(noisy, logbase; rate = 20.0)
    @test fit.converged
    lb = logbase .- log(sum(exp, logbase))
    objective(w) = 20.0 * CE._table_score(convex, w) + sum(w .* (log.(w) .- lb))
    @test fit.objective ≈ objective(fit.weights)
    for _ in 1:500
        w = rand(rng, 6) .^ 4
        w ./= sum(w)
        @test objective(w) >= fit.objective - 1.0e-9
    end

    # A small positive mode is removed even beside a much larger negative one.
    d = 2.0^-28
    paired = table(fill(0.5, 4), [d 0 1 1; 0 d 1 1; 1 1 d 0; 1 1 0 d])
    paired_convex = CE._convex(paired)
    four = nullspace(ones(1, 4))
    @test maximum(eigvals(Symmetric(four' * paired.B * four))) > 0
    @test maximum(eigvals(Symmetric(four' * paired_convex.B * four))) < 1.0e-12
    steep = CE.fit_mixture_weights(paired, zeros(4); rate = 2.0^32)
    @test steep.converged && steep.weights ≈ fill(0.25, 4)
    steep_objective(w) = 2.0^32 * CE._table_score(paired_convex, w) + sum(w .* log.(4 .* w))
    @test steep.objective ≈ steep_objective(steep.weights)
    @test steep_objective([0.45, 0.05, 0.25, 0.25]) > steep.objective
end

@testset "a fork reseeds a threaded filter's noise streams" begin
    ys = bump_data(Xoshiro(5), 60)
    e = build_inference(
        PF(n_particles = 40, threads = true), small_split(), bump_model();
        dt = 1.0, supersample = 1, n_ahead = 10, n_draws = 400, rng = Xoshiro(7),
    )
    fit_forecast!(e, ys, 1; emit_forecast = false)
    pools(engine) = [copy.(m.engine.filter.dynamics.noise_rng.rngs) for m in engine.members]
    a, b, a_again = (pools(reseed_split_mixture!(deepcopy(e), s)) for s in (1, 2, 1))
    @test a != pools(e) && a != b && a == a_again
    @test all(==(first(a)), a)   # one seed across the grid keeps the common random numbers
end

@testset "configuration is validated" begin
    @test option_alias(small_split()) == "split_mixture" && small_split() isa HyperMethod
    @test option_alias(LiuWestReference()) == "liu_west"
    for bad in (
            (; parameters = String[]), (; parameters = ["amp", "sigma_level"]), (; grid_points = 1), (; grid_span = 0.0),
            (; score_stride = 0), (; liu_west = LiuWest(discount = 0.1)),
            (; liu_west = LiuWest(forgetting_memory_days = Dict("amp" => 30.0))),
            (; reference = LiuWestReference(inflation = 0.0)), (; reference = LiuWestReference(prior_share = 1.0)),
            (; learning_rate = FixedRate(rate = -1.0)), (; score = MarginalCRPS(horizons = [3, 2])),
        )
        @test_throws ArgumentError build_split(small_split(; bad...))
    end
    @test_throws ArgumentError build_split(small_split(parameters = ["scale"]))               # not learned
    @test_throws ArgumentError build_split(small_split(score = MarginalCRPS(horizons = [11])))   # beyond n_ahead
    @test_throws ArgumentError build_inference(
        PF(n_particles = 10, threads = true), small_split(threads = true), bump_model(); dt = 1.0, n_ahead = 10, rng = Xoshiro(1),
    )

    cfg = validate_inference_config(
        from_dict(
            InferenceConfig, Dict{String, Any}(
                "step_days" => 1.0, "n_ahead" => 10,
                "filter" => Dict("pf" => Dict("n_particles" => 40, "threads" => false)),
                "hyper" => Dict(
                    "split_mixture" => Dict(
                        "parameters" => ["amp"], "grid_points" => 5, "liu_west" => Dict("discount" => 0.97),
                        "score" => Dict("horizons" => [3, 6], "draws" => 8),
                        "learning_rate" => Dict("fixed" => Dict("rate" => 2.0)),
                        "reference" => Dict("liu_west" => Dict("n_particles" => 100, "liu_west" => Dict("discount" => 0.9))),
                    ),
                ),
            ),
        ),
    )
    @test cfg.hyper isa SplitMixture && cfg.hyper.liu_west.discount == 0.97 && cfg.hyper.learning_rate == FixedRate(rate = 2.0)
    @test cfg.hyper.reference isa LiuWestReference && cfg.hyper.reference.liu_west.discount == 0.9
    @test build_inference(cfg, bump_model(); rng = Xoshiro(1)) isa SplitMixtureEngine
end
