using Test, ConfigurableEpi, Random, Dates
import ConfigurableEpi as CE
import LowLevelParticleFilters as LLPF

include("split_mixture_fixtures.jl")

state_crps(; horizons = [3, 6, 9]) = MarginalCRPS(; horizons, draws = 16, pairings = 3)
state_split(; kwargs...) = SplitMixture(;
    parameters = ["amp"], grid_points = 9, grid_span = 2.0, score_stride = 3, score_warmup = 6, score = state_crps(),
    reference = LiuWestReference(n_particles = 200), kwargs...,
)
build_state_engine(hyper = state_split(); seed = 7, n_particles = 40) = build_inference(
    PF(n_particles = n_particles, threads = false), hyper, bump_model();
    dt = 1.0, supersample = 1, n_ahead = 10, n_draws = 400, rng = Xoshiro(seed),
)

same_state(a::NamedTuple, b::NamedTuple) = keys(a) == keys(b) && all(same_state(a[k], b[k]) for k in keys(a))
same_state(a::AbstractDict, b::AbstractDict) = keys(a) == keys(b) && all(same_state(a[k], b[k]) for k in keys(a))
same_state(a::Union{Tuple, AbstractVector}, b::Union{Tuple, AbstractVector}) =
    length(a) == length(b) && all(same_state(x, y) for (x, y) in zip(a, b))
same_state(a, b) = isequal(a, b)

# The test stands in for the random streams a state does not carry.
function copy_state_streams!(to::CE.PFLiuWestEngine, from::CE.PFLiuWestEngine)
    copy!(to.filter.rng, from.filter.rng)
    return to
end
function copy_state_streams!(to::SplitMixtureEngine, from::SplitMixtureEngine)
    foreach((a, b) -> copy_state_streams!(a.engine, b.engine), to.members, from.members)
    copy_state_streams!(to.reference, from.reference)
    copy!(to.rng_forecast, from.rng_forecast)
    to.score_seed = from.score_seed
    return to
end

state_ys = bump_data(Xoshiro(5), 120)

@testset "a split-mixture state survives the disk" begin
    e = build_state_engine()
    fit_forecast!(e, state_ys[1:100], 1; emit_forecast = false)
    state = engine_state(e)
    @test state.slot == 101 && length(state.members) == 9 && size(first(state.members).x, 2) == 40
    @test !isempty(state.pending) && !isempty(state.moments)

    dir = joinpath(mktempdir(), "state")
    metadata = Dict{String, Any}("location" => "NY", "state_date" => Date(2026, 1, 7), "weights" => [0.9, 1.1])
    @test write_engine_state(dir, state; metadata) == dir
    @test !isfile(joinpath(dir, "manifest.toml.partial"))
    from_disk = read_engine_state(dir)
    @test same_state(from_disk.state, state)
    @test from_disk.metadata == metadata
    @test_throws ArgumentError write_engine_state(dir, state)

    open(io -> write(io, 0x00), joinpath(dir, "particles.parquet"), "a")
    @test_throws ArgumentError read_engine_state(dir)

    # Before the first score origin there is nothing pending and nothing scored.
    early = build_state_engine()
    fit_forecast!(early, state_ys[1:4], 1; emit_forecast = false)
    early_state = engine_state(early)
    @test isempty(early_state.pending) && isempty(early_state.moments)
    early_dir = write_engine_state(joinpath(mktempdir(), "early"), early_state)
    @test same_state(read_engine_state(early_dir).state, early_state)
end

@testset "a restored split mixture continues as the original would" begin
    original = build_state_engine()
    fit_forecast!(original, state_ys[1:100], 1; emit_forecast = false)
    dir = write_engine_state(joinpath(mktempdir(), "state"), engine_state(original))
    saved = read_engine_state(dir).state

    restored = restore_engine_state!(build_state_engine(), saved; seed = 3)
    @test same_state(engine_state(restored), engine_state(original))
    @test all(m -> LLPF.index(m.engine.filter) == 101, restored.members) && LLPF.index(restored.reference.filter) == 101

    # Given the original's streams the continuation is the original's, draw for draw: the state
    # leaves nothing out.
    copy_state_streams!(restored, original)
    expected = fit_forecast!(original, state_ys, 2)
    continued = fit_forecast!(restored, state_ys, 2)
    @test continued.samples == expected.samples
    @test restored.weights == original.weights && restored.table.A == original.table.A
    @test restored.truth == original.truth && restored.tabulated == original.tabulated

    # Reseeded, it is a different draw of the same thing, reproducible in the restore seed whatever
    # the seed the engine was built with.
    runs = map(((11, 99), (11, 98), (12, 99))) do (seed, build_seed)
        e = restore_engine_state!(build_state_engine(seed = build_seed), saved; seed)
        result = fit_forecast!(e, state_ys, 2)
        (; samples = result.samples, weights = copy(e.weights))
    end
    @test runs[1] == runs[2] && runs[1].samples != runs[3].samples
    @test all(isfinite, runs[3].samples) && sum(runs[3].weights) ≈ 1
    @test runs[3].samples != expected.samples

    # A restored engine forks like any persistent one.
    persistent = restore_engine_state!(build_state_engine(), saved; seed = 4)
    fork = reseed_split_mixture!(deepcopy(persistent), 21)
    forked = fit_forecast!(fork, state_ys, 1; update_range = 101:120)
    @test all(isfinite, forked.samples) && fork.weights == saved.weights
    @test all(m -> LLPF.index(m.engine.filter) == 101, persistent.members)
end

# Restored through slot 100 and predicted to 101, the engine forecasts 101 onwards without an
# observation: the first target from the predicted clouds, with the saved weights.
@testset "a restored engine forecasts with nothing to assimilate" begin
    origin(e) = fit_forecast!(e, state_ys[1:100], 1)
    expected = origin(build_state_engine()).quantiles
    original = build_state_engine()
    fit_forecast!(original, state_ys[1:100], 1; emit_forecast = false)
    saved = engine_state(original)

    restored = restore_engine_state!(build_state_engine(), saved; seed = 3)
    result = fit_forecast!(restored, state_ys[1:100], 2)
    @test size(result.samples) == (10, 400) && all(isfinite, result.samples)
    @test isempty(result.fitted_means) && size(result.latents.mean, 1) == 0
    @test same_state(engine_state(restored), saved)
    @test isapprox(result.quantiles[:, 4], expected[:, 4]; rtol = 0.1)
    @test_throws ArgumentError fit_forecast!(restored, state_ys[1:100], 2; update_range = 100:99)
    @test_throws ArgumentError fit_forecast!(restored, state_ys[1:100], 2; update_range = 102:101)
    fork = reseed_split_mixture!(deepcopy(restored), 21)
    @test all(isfinite, fit_forecast!(fork, state_ys[1:100], 2; update_range = 101:100).samples)

    lw() = build_inference(
        PF(n_particles = 200, threads = false), LiuWest(), bump_model();
        dt = 1.0, supersample = 1, n_ahead = 10, n_draws = 400, rng = Xoshiro(7),
    )
    expected = origin(lw()).quantiles
    pf = lw()
    fit_forecast!(pf, state_ys[1:100], 1; emit_forecast = false)
    restored = restore_engine_state!(lw(), engine_state(pf); seed = 3)
    result = fit_forecast!(restored, state_ys[1:100], 2)
    @test size(result.samples) == (10, 400) && LLPF.index(restored.filter) == 101
    @test isapprox(result.quantiles[:, 4], expected[:, 4]; rtol = 0.1)
end

@testset "a dropped grid value stays dropped" begin
    e = build_state_engine()
    fit_forecast!(e, state_ys[1:60], 1; emit_forecast = false)
    e.members[2].failed = true
    @test_logs (:warn, r"dropping grid values") CE._drop_failed_split!(e)
    state = engine_state(e)
    @test length(state.grid) == 8 && state.failed_members == 1

    restored = restore_engine_state!(build_state_engine(), state; seed = 1)
    @test length(restored.members) == 8 && [m.value for m in restored.members] == state.values
    @test restored.grid == e.grid && size(restored.table.B) == (8, 8) && restored.failed_members == 1
    @test all(isfinite, fit_forecast!(restored, state_ys, 2).samples)
end

@testset "a state only restores the engine it describes" begin
    e = build_state_engine()
    @test_throws ArgumentError engine_state(e)                                    # not fitted
    fit_forecast!(e, state_ys[1:40], 1; emit_forecast = false)
    state = engine_state(e)
    @test_throws ArgumentError engine_state(reseed_split_mixture!(deepcopy(e), 1))   # a fork
    @test_throws ArgumentError restore_engine_state!(build_state_engine(n_particles = 41), state; seed = 1)
    @test_throws ArgumentError restore_engine_state!(build_state_engine(state_split(grid_points = 7)), state; seed = 1)
    @test_throws ArgumentError restore_engine_state!(build_state_engine(state_split(grid_span = 1.0)), state; seed = 1)
    @test_throws ArgumentError restore_engine_state!(build_state_engine(state_split(score = state_crps(horizons = [3, 6]))), state; seed = 1)
    paired_twice = MarginalCRPS(; horizons = [3, 6, 9], draws = 16, pairings = 2)
    @test_throws ArgumentError restore_engine_state!(build_state_engine(state_split(score = paired_twice)), state; seed = 1)
    @test_throws ArgumentError restore_engine_state!(build_state_engine(state_split(score_stride = 4)), state; seed = 1)
    @test_throws ArgumentError restore_engine_state!(build_state_engine(state_split(reference = PriorReference())), state; seed = 1)
    @test_throws ArgumentError restore_engine_state!(build_state_engine(state_split(reference = LiuWestReference(n_particles = 100))), state; seed = 1)
    @test_throws ArgumentError restore_engine_state!(reseed_split_mixture!(build_state_engine(), 1), state; seed = 1)
    @test_throws ArgumentError restore_engine_state!(e.reference, state; seed = 1)   # the wrong kind
end

@testset "PF + Liu-West" begin
    lw(; seed = 7, n_particles = 60, model = bump_model()) = build_inference(
        PF(n_particles = n_particles, threads = false), LiuWest(), model;
        dt = 1.0, supersample = 1, n_ahead = 10, n_draws = 200, rng = Xoshiro(seed),
    )
    original = lw()
    fit_forecast!(original, state_ys[1:50], 1; emit_forecast = false)
    dir = write_engine_state(joinpath(mktempdir(), "state"), engine_state(original))
    saved = read_engine_state(dir).state
    @test saved.kind == "pf_liu_west" && same_state(saved, engine_state(original))

    restored = restore_engine_state!(lw(), saved; seed = 2)
    @test LLPF.index(restored.filter) == 51
    copy_state_streams!(restored, original)
    @test fit_forecast!(restored, state_ys, 2).samples == fit_forecast!(original, state_ys, 2).samples
    @test_throws ArgumentError restore_engine_state!(lw(n_particles = 61), saved; seed = 2)
    # Same name, other transform: the saved coordinates of `amp` would mean other values.
    unbounded = bump_model(amp_prior = unconstrained_gaussian(:amp, 0.5, 0.4))
    @test_throws ArgumentError restore_engine_state!(lw(model = unbounded), saved; seed = 2)
    @test_throws ArgumentError restore_engine_state!(build_state_engine(), saved; seed = 2)
end

# A state written by an earlier run (fixtures/make_engine_state_bump.jl) still reads, restores and
# forecasts. The saved fields are LowLevelParticleFilters' particle-filter state by name, so a
# release of that package that changes them fails here rather than in a consumer.
@testset "a committed state reads and restores" begin
    dir = joinpath(@__DIR__, "fixtures", "engine_state_bump")
    saved = read_engine_state(dir)
    @test haskey(saved.metadata["packages"], "LowLevelParticleFilters")
    engine = build_inference(
        PF(n_particles = 20, threads = false),
        SplitMixture(;
            parameters = ["amp"], grid_points = 5, grid_span = 2.0, score_stride = 3, score_warmup = 6,
            score = MarginalCRPS(horizons = [3, 6], draws = 8, pairings = 2), reference = LiuWestReference(n_particles = 50),
        ),
        bump_model(); dt = 1.0, supersample = 1, n_ahead = 6, n_draws = 50, rng = Xoshiro(1),
    )
    restored = restore_engine_state!(engine, saved.state; seed = 2)
    @test same_state(engine_state(restored), saved.state)
    @test all(isfinite, fit_forecast!(restored, bump_data(Xoshiro(5), 70), 2).samples)
end
