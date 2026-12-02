# The filtering state of an online engine as plain data, and its installation into an engine
# rebuilt from the same configuration. No executable component and no random stream is carried:
# the restored engine is reseeded, so a continuation is the same in law, not draw for draw.

const _PF_STATE_FIELDS = (:x, :xprev, :w, :we, :maxw, :j, :bins, :t)

function _pf_state(pf)
    s = state(pf)
    fieldnames(typeof(s)) == _PF_STATE_FIELDS || error("unexpected particle-filter state layout $(fieldnames(typeof(s)))")
    return s
end

function _filter_state(pf)
    s = _pf_state(pf)
    return (;
        x = reduce(hcat, s.x), xprev = reduce(hcat, s.xprev), w = copy(s.w), we = copy(s.we),
        maxw = s.maxw[], j = copy(s.j), bins = copy(s.bins), t = s.t[],
    )
end

# In place: the filter's closures alias these buffers.
function _restore_filter!(pf, saved)
    s = _pf_state(pf)
    size(saved.x) == size(saved.xprev) == (length(first(s.x)), length(s.x)) || throw(
        ArgumentError("saved cloud is $(size(saved.x)); the engine holds $((length(first(s.x)), length(s.x)))")
    )
    particle = eltype(s.x)
    for i in eachindex(s.x)
        s.x[i] = convert(particle, saved.x[:, i])
        s.xprev[i] = convert(particle, saved.xprev[:, i])
    end
    s.w .= saved.w
    s.we .= saved.we
    s.j .= saved.j
    s.bins .= saved.bins
    s.maxw[] = saved.maxw
    s.t[] = saved.t
    return pf
end

# A learned parameter's bounds fix the transform its unconstrained particle coordinate goes through.
_parameter_bounds(prior) = Dict{String, Any}(something(only(get_all_constraints(prior)).bounds, Dict{String, Any}()))

_contract(e::PFLiuWestEngine) = Dict{String, Any}(
    "state_order" => collect(String.(all_names(e.core.model.layout))),
    "parameter_order" => collect(String.(e.learned.names)),
    "parameter_bounds" => Dict{String, Any}(
        String(name) => _parameter_bounds(prior) for (name, prior) in zip(e.learned.names, e.learned.priors)
    ),
    "n_particles" => e.filter_cfg.n_particles,
    "dt" => e.core.settings.dt,
    "supersample" => e.core.settings.supersample,
)

function _contract(e::SplitMixtureEngine)
    score = e.hyper.score
    contract = Dict{String, Any}(
        "parameter" => String(e.parameter),
        "n_obs" => e.n_obs,
        "members" => _contract(first(e.members).engine),
        "score" => Dict{String, Any}(
            "horizons" => collect(Int, score.horizons), "draws" => score.draws, "pairings" => score.pairings,
            "signal" => score.signal, "warmup" => e.hyper.score_warmup, "stride" => e.hyper.score_stride,
        ),
    )
    _add_reference_contract!(contract, e.reference)
    return contract
end
_add_reference_contract!(contract, ::Nothing) = contract
_add_reference_contract!(contract, reference::PFLiuWestEngine) = (contract["reference"] = _contract(reference); contract)

function _require_contract(expected, saved, path = "contract")
    for key in sort!(collect(union(keys(expected), keys(saved))))
        haskey(expected, key) && haskey(saved, key) ||
            throw(ArgumentError("$path.$key is present on only one of the engine and the saved state"))
        a, b = expected[key], saved[key]
        if a isa AbstractDict && b isa AbstractDict
            _require_contract(a, b, "$path.$key")
        else
            a == b || throw(ArgumentError("$path.$key differs: the engine has $a, the saved state $b"))
        end
    end
    return nothing
end

# One value per stream; `pool_seed` reseeds a threaded filter's per-thread propagation streams.
function _reseed!(e::PFLiuWestEngine, filter_seed, resampling_seed, pool_seed)
    Random.seed!(e.filter.rng, filter_seed)
    Random.seed!(e.resampling_rng, resampling_seed)
    _reseed_pool!(e.filter.dynamics.noise_rng, pool_seed)
    return e
end
_reseed!(::Nothing, _rng) = nothing
_reseed!(e::PFLiuWestEngine, rng::Random.AbstractRNG) = _reseed!(e, rand(rng, UInt64), rand(rng, UInt64), rand(rng, UInt64))

_saved_filter(::Nothing) = nothing
_saved_filter(e::PFLiuWestEngine) = _filter_state(e.filter)
_restore_reference!(::Nothing, ::Nothing) = nothing
_restore_reference!(e::PFLiuWestEngine, saved::NamedTuple) = (_restore_filter!(e.filter, saved); nothing)
_restore_reference!(_e, _saved) = throw(ArgumentError("the engine and the saved state disagree on having a reference filter"))

"""
    engine_state(engine) -> NamedTuple

Experimental. The filtering state of a [`PFLiuWestEngine`](@ref) or a fitted
[`SplitMixtureEngine`](@ref) as plain arrays and numbers, with a `contract` describing the layout
they assume. Every filter is predicted to its next slot. Random streams are not part of it:
rebuild the engine from its configuration and install the state with
[`restore_engine_state!`](@ref).
"""
engine_state(e::PFLiuWestEngine) = (; kind = "pf_liu_west", contract = _contract(e), filter = _filter_state(e.filter))

function engine_state(e::SplitMixtureEngine)
    e.fork && throw(ArgumentError("a forecast fork has no state of its own; save the persistent engine"))
    isempty(e.weights) && throw(ArgumentError("the split mixture has not been fitted"))
    all(m -> LLPF.index(m.engine.filter) == e.slot, e.members) || error("split mixture members are not all at slot $(e.slot)")
    t = e.table
    return (;
        kind = "split_mixture", contract = _contract(e), slot = e.slot,
        grid = copy(e.grid), values = [m.value for m in e.members], logprior = copy(e.logprior),
        weights = copy(e.weights), logreference = copy(e.logreference),
        table = (; A = copy(t.A), B = copy(t.B), V = copy(t.V), n = t.n),
        pending = Dict(o => [copy(d) for d in draws] for (o, draws) in e.pending),
        moments = [(copy(mu), copy(m2)) for (mu, m2) in e.moments],
        truth = copy(e.truth), tabulated = e.tabulated,
        rate = e.rate, n_eff = e.n_eff, sigma_bar = e.sigma_bar, last_score = e.last_score,
        solver_iterations = e.solver_iterations, solver_residual = e.solver_residual,
        solver_converged = e.solver_converged, failed_members = e.failed_members,
        members = [_filter_state(m.engine.filter) for m in e.members],
        reference = _saved_filter(e.reference),
    )
end

"""
    restore_engine_state!(engine, state; seed) -> engine

Experimental. Install a state from [`engine_state`](@ref) into an engine built from the same
configuration, after checking the state's contract against it, and reseed the engine's random
streams (and a split mixture's score seed) from `seed`. A split mixture is first cut down to the grid values the state kept; its
members share one seed per stream, as they do when built. Restore the persistent engine, then fork
it.
"""
function restore_engine_state!(e::PFLiuWestEngine, saved; seed::Integer)
    saved.kind == "pf_liu_west" || throw(ArgumentError("a $(saved.kind) state cannot restore a PF + Liu-West engine"))
    _require_contract(_contract(e), saved.contract)
    _restore_filter!(e.filter, saved.filter)
    return _reseed!(e, Random.Xoshiro(seed))
end

function restore_engine_state!(e::SplitMixtureEngine, saved; seed::Integer)
    saved.kind == "split_mixture" || throw(ArgumentError("a $(saved.kind) state cannot restore a split mixture"))
    e.fork && throw(ArgumentError("restore the persistent engine, then fork it"))
    _require_contract(_contract(e), saved.contract)
    keep = [findfirst(u -> isapprox(u, v; rtol = 1.0e-10, atol = 1.0e-12), e.grid) for v in saved.grid]
    all(!isnothing, keep) && issorted(keep; lt = <=) || throw(ArgumentError("the saved grid is not a subset of the engine's grid"))
    isapprox(e.logprior[keep], saved.logprior; rtol = 1.0e-10) ||
        throw(ArgumentError("the prior on $(e.parameter) differs from the saved state's"))
    length(saved.members) == length(keep) || throw(ArgumentError("the saved state has a cloud per grid value"))
    K = length(keep)
    size(saved.table.B) == (K, K) || throw(ArgumentError("the saved score table is not $K × $K"))
    length(saved.weights) == K || throw(ArgumentError("the saved state has $(length(saved.weights)) weights for $K grid values"))
    _restore_reference!(e.reference, saved.reference)
    e.members, e.grid, e.logprior = e.members[keep], e.grid[keep], e.logprior[keep]
    foreach((m, cloud) -> _restore_filter!(m.engine.filter, cloud), e.members, saved.members)

    t = saved.table
    e.table = CRPSTable(collect(Float64, t.A), Matrix{Float64}(t.B), collect(Float64, t.V), t.n)
    e.pending = Dict{Int, Vector{Matrix{Float32}}}(Int(o) => [Matrix{Float32}(d) for d in draws] for (o, draws) in saved.pending)
    e.moments = NTuple{2, Matrix{Float64}}[(Matrix{Float64}(mu), Matrix{Float64}(m2)) for (mu, m2) in saved.moments]
    e.truth = collect(Float64, saved.truth)
    e.weights, e.logreference = collect(Float64, saved.weights), collect(Float64, saved.logreference)
    e.tabulated, e.slot, e.failed_members = saved.tabulated, saved.slot, saved.failed_members
    e.rate, e.n_eff, e.sigma_bar, e.last_score = saved.rate, saved.n_eff, saved.sigma_bar, saved.last_score
    e.solver_iterations, e.solver_residual, e.solver_converged = saved.solver_iterations, saved.solver_residual, saved.solver_converged

    rng = Random.Xoshiro(seed)
    filter_seed, resampling_seed, pool_seed = rand(rng, UInt64), rand(rng, UInt64), rand(rng, UInt64)
    foreach(m -> _reseed!(m.engine, filter_seed, resampling_seed, pool_seed), e.members)
    _reseed!(e.reference, rng)
    Random.seed!(e.rng_forecast, rand(rng, UInt64))
    e.score_seed = rand(rng, UInt64)
    return e
end
