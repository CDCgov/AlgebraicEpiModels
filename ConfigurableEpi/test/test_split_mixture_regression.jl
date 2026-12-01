using Test, ConfigurableEpi, Random
import TOML

include("split_mixture_fixtures.jl")

# Values from upstream runs (provenance in each fixture), on the fixture's own data so the
# comparison does not depend on the Distributions version that drew it. The engine seeds each
# score origin with `hash`, which Julia 1.13 changed, so there is one fixture per `hash`: the one
# whose probe matches this Julia's. The port matched them exactly on the machine that made them.
# The tolerances allow for BLAS and LAPACK rounding on other platforms; a port or dependency change
# that alters a resampling step shows as a difference far larger than they allow.
const SPLIT_UPSTREAM = let
    fixtures = [
        TOML.parsefile(joinpath(@__DIR__, "fixtures", file))
            for file in readdir(joinpath(@__DIR__, "fixtures")) if startswith(file, "split_mixture_upstream_")
    ]
    only(f for f in fixtures if f["hash_probe"] == string(hash(3, UInt64(12345))))
end

@testset "the split mixture reproduces upstream on the bump case" begin
    ys = Union{Missing, Float64}[SPLIT_UPSTREAM["data"]...]
    hyper = SplitMixture(;
        parameters = ["amp"], grid_points = 9, grid_span = 2.0, score_stride = 3, score_warmup = 6,
        score = MarginalCRPS(horizons = [3, 6, 9], draws = 16, pairings = 3),
        reference = LiuWestReference(n_particles = 200),
    )
    engine = build_inference(
        PF(n_particles = 40, threads = false), hyper, bump_model();
        dt = 1.0, supersample = 1, n_ahead = 10, n_draws = 400, rng = Xoshiro(7),
    )
    fit_forecast!(engine, ys[1:120], 1; emit_forecast = false)
    result = fit_forecast!(engine, ys, 2)
    state = split_mixture_state(engine)
    @test state.values ≈ SPLIT_UPSTREAM["values"] rtol = 1.0e-12
    @test state.scored_origins == SPLIT_UPSTREAM["scored_origins"]
    @test state.reference ≈ SPLIT_UPSTREAM["reference"] atol = 1.0e-8
    @test state.weights ≈ SPLIT_UPSTREAM["weights"] atol = 1.0e-8
    @test state.learning_rate ≈ SPLIT_UPSTREAM["learning_rate"] rtol = 1.0e-8
    @test result.quantiles ≈ permutedims(reduce(hcat, SPLIT_UPSTREAM["quantiles"])) rtol = 1.0e-8
end
