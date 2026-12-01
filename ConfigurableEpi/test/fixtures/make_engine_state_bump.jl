# Writes fixtures/engine_state_bump: the split mixture on the bump case after 60 slots, small
# enough to commit. Regenerate only when the state format changes on purpose:
#   julia --project=test test/fixtures/make_engine_state_bump.jl
using ConfigurableEpi, Random, Pkg
include(joinpath(@__DIR__, "..", "split_mixture_fixtures.jl"))

engine = build_inference(
    PF(n_particles = 20, threads = false),
    SplitMixture(;
        parameters = ["amp"], grid_points = 5, grid_span = 2.0, score_stride = 3, score_warmup = 6,
        score = MarginalCRPS(horizons = [3, 6], draws = 8, pairings = 2), reference = LiuWestReference(n_particles = 50),
    ),
    bump_model(); dt = 1.0, supersample = 1, n_ahead = 6, n_draws = 50, rng = Xoshiro(7),
)
fit_forecast!(engine, bump_data(Xoshiro(5), 60), 1; emit_forecast = false)
versions = Dict(
    info.name => string(info.version) for info in values(Pkg.dependencies())
        if info.name in ("ConfigurableEpi", "LowLevelParticleFilters")
)
write_engine_state(
    joinpath(@__DIR__, "engine_state_bump"), engine_state(engine);
    metadata = Dict{String, Any}("julia" => string(VERSION), "packages" => versions),
)
