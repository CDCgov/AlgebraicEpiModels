# An engine state on disk: one directory of language-neutral files. Particle clouds and score
# draws are parquet tables (through DuckDB, as the forecast samples are); everything small is in
# `manifest.toml`, which also checksums the tables and is written last.
const ENGINE_STATE_SCHEMA_VERSION = 1

function _write_parquet(path::AbstractString, table::DataFrame)
    con = connect(DB, ":memory:")
    try
        register_data_frame(con, table, "engine_state_table")
        execute(con, "COPY (SELECT * FROM engine_state_table) TO $(_quote_duckdb_string(path)) (FORMAT parquet)")
    finally
        close(con)
    end
    return path
end

function _read_parquet(path::AbstractString, order::AbstractString)
    con = connect(DB, ":memory:")
    try
        return DataFrame(execute(con, "SELECT * FROM read_parquet($(_quote_duckdb_string(path))) ORDER BY $order"))
    finally
        close(con)
    end
end

# The reference filter is filter 0 and member `i` is filter `i`; a lone Liu-West filter is 1.
_state_filters(state) = state.kind == "split_mixture" ?
    [(state.reference === nothing ? () : (0 => state.reference,))..., (i => m for (i, m) in enumerate(state.members))...] :
    [1 => state.filter]

function _cloud_rows(id::Integer, s)
    d, N = size(s.x)
    rows(field, values) = DataFrame(
        filter = fill(Int32(id), d * N), field = fill(field, d * N),
        particle = repeat(Int32.(1:N); inner = d), slot = repeat(Int32.(1:d); outer = N), value = vec(values),
    )
    return vcat(rows("x", s.x), rows("xprev", s.xprev))
end

_weight_rows(id::Integer, s) = DataFrame(
    filter = fill(Int32(id), length(s.w)), particle = Int32.(eachindex(s.w)),
    w = s.w, we = s.we, j = s.j, bins = s.bins,
)

function _score_draw_rows(pending)
    frames = [
        DataFrame(
                origin = fill(Int32(o), length(d)), member = fill(Int32(i), length(d)),
                horizon = repeat(Int32.(axes(d, 1)); outer = size(d, 2)),
                draw = repeat(Int32.(axes(d, 2)); inner = size(d, 1)), value = vec(d),
            ) for o in sort!(collect(keys(pending))) for (i, d) in enumerate(pending[o])
    ]
    empty = DataFrame(origin = Int32[], member = Int32[], horizon = Int32[], draw = Int32[], value = Float32[])
    return reduce(vcat, frames; init = empty)
end

function _score_moment_rows(moments)
    frames = [
        DataFrame(
                origin = fill(Int32(o), length(mu)), member = repeat(Int32.(axes(mu, 1)); outer = size(mu, 2)),
                horizon = repeat(Int32.(axes(mu, 2)); inner = size(mu, 1)), mean = vec(mu), second = vec(m2),
            ) for (o, (mu, m2)) in enumerate(moments)
    ]
    empty = DataFrame(origin = Int32[], member = Int32[], horizon = Int32[], mean = Float64[], second = Float64[])
    return reduce(vcat, frames; init = empty)
end

_split_manifest(state) = Dict{String, Any}(
    "slot" => state.slot, "grid" => state.grid, "values" => state.values, "logprior" => state.logprior,
    "weights" => state.weights, "logreference" => state.logreference, "truth" => state.truth,
    "tabulated" => state.tabulated, "rate" => state.rate, "n_eff" => state.n_eff,
    "sigma_bar" => state.sigma_bar, "last_score" => state.last_score,
    "solver_iterations" => state.solver_iterations, "solver_residual" => state.solver_residual,
    "solver_converged" => state.solver_converged, "failed_members" => state.failed_members,
    "table_A" => state.table.A, "table_B" => [collect(row) for row in eachrow(state.table.B)],
    "table_V" => state.table.V, "table_n" => state.table.n,
    "pending_origins" => sort!(collect(keys(state.pending))), "scored_origins" => length(state.moments),
)

"""
    write_engine_state(dir, state; metadata = Dict()) -> dir

Experimental. Write a state from [`engine_state`](@ref) to the new directory `dir`: parquet tables for the
particle clouds and score draws, and `manifest.toml` holding the contract, the small arrays, a
SHA-256 per table and the caller's `metadata` (anything TOML can hold; this package does not read
it). The manifest is written last, so a directory with one is complete. An existing state is
never overwritten.
"""
function write_engine_state(dir::AbstractString, state; metadata::AbstractDict = Dict{String, Any}())
    isfile(joinpath(dir, "manifest.toml")) && throw(ArgumentError("an engine state already exists at $dir"))
    mkpath(dir)
    filters = _state_filters(state)
    tables = Dict{String, DataFrame}(
        "particles.parquet" => reduce(vcat, [_cloud_rows(id, s) for (id, s) in filters]),
        "particle_weights.parquet" => reduce(vcat, [_weight_rows(id, s) for (id, s) in filters]),
    )
    manifest = Dict{String, Any}(
        "schema_version" => ENGINE_STATE_SCHEMA_VERSION, "kind" => state.kind, "contract" => state.contract,
        "metadata" => metadata,
        "filters" => [
            Dict{String, Any}("id" => id, "n_particles" => size(s.x, 2), "dim" => size(s.x, 1), "maxw" => s.maxw, "t" => s.t)
                for (id, s) in filters
        ],
    )
    if state.kind == "split_mixture"
        manifest["state"] = _split_manifest(state)
        tables["score_draws.parquet"] = _score_draw_rows(state.pending)
        tables["score_moments.parquet"] = _score_moment_rows(state.moments)
    end
    files = Dict{String, String}()
    for (name, table) in tables
        _write_parquet(joinpath(dir, name), table)
        files[name] = bytes2hex(SHA.sha256(read(joinpath(dir, name))))
    end
    manifest["files"] = files
    staged = joinpath(dir, "manifest.toml.partial")
    open(io -> TOML.print(io, manifest; sorted = true), staged, "w")
    mv(staged, joinpath(dir, "manifest.toml"))
    return dir
end

_matrix_from_rows(rows, n) = isempty(rows) ? zeros(n, n) : permutedims(reduce(hcat, [Float64.(row) for row in rows]))

"""
    read_engine_state(dir) -> (; state, metadata)

Experimental. Read a directory written by [`write_engine_state`](@ref), after verifying every table against
its checksum. `state` has the shape [`engine_state`](@ref) returns and goes to
[`restore_engine_state!`](@ref); `metadata` is the caller's, as written.
"""
function read_engine_state(dir::AbstractString)
    manifest = TOML.parsefile(joinpath(dir, "manifest.toml"))
    manifest["schema_version"] == ENGINE_STATE_SCHEMA_VERSION ||
        throw(ArgumentError("engine state schema $(manifest["schema_version"]) is not supported"))
    for (file, digest) in manifest["files"]
        basename(file) == file || throw(ArgumentError("invalid engine state table path: $file"))
        bytes2hex(SHA.sha256(read(joinpath(dir, file)))) == digest ||
            throw(ArgumentError("engine state checksum mismatch: $file"))
    end
    table(name, order) = _read_parquet(joinpath(dir, name), order)

    clouds = Float64.(table("particles.parquet", "filter, field, particle, slot").value)
    weights = table("particle_weights.parquet", "filter, particle")
    filters = Dict{Int, Any}()
    c = w = 0
    for f in sort(manifest["filters"]; by = f -> f["id"])
        N, d = f["n_particles"], f["dim"]
        x = reshape(clouds[(c + 1):(c + d * N)], d, N)
        xprev = reshape(clouds[(c + d * N + 1):(c + 2 * d * N)], d, N)
        rows = (w + 1):(w + N)
        filters[f["id"]] = (;
            x, xprev, w = Float64.(weights.w[rows]), we = Float64.(weights.we[rows]), maxw = Float64(f["maxw"]),
            j = Int.(weights.j[rows]), bins = Float64.(weights.bins[rows]), t = Int(f["t"]),
        )
        c += 2 * d * N
        w += N
    end
    c == length(clouds) && w == nrow(weights) || throw(ArgumentError("engine state tables do not match the manifest"))

    kind, contract, metadata = manifest["kind"], manifest["contract"], manifest["metadata"]
    kind == "split_mixture" || return (; state = (; kind, contract, filter = filters[1]), metadata)

    s = manifest["state"]
    K, H, D = length(s["grid"]), length(contract["score"]["horizons"]), contract["score"]["draws"]
    draws = Float32.(table("score_draws.parquet", "origin, member, draw, horizon").value)
    origins = Int.(s["pending_origins"])
    length(draws) == length(origins) * K * H * D || throw(ArgumentError("score draws do not match the manifest"))
    draws_at(n, size...) = reshape(draws[((n - 1) * H * D + 1):(n * H * D)], size...)
    pending = Dict(o => [draws_at((a - 1) * K + i, H, D) for i in 1:K] for (a, o) in enumerate(origins))
    moment_rows = table("score_moments.parquet", "origin, horizon, member")
    nrow(moment_rows) == s["scored_origins"] * K * H || throw(ArgumentError("score moments do not match the manifest"))
    slice(column, o) = reshape(Float64.(column[((o - 1) * K * H + 1):(o * K * H)]), K, H)
    moments = [(slice(moment_rows.mean, o), slice(moment_rows.second, o)) for o in 1:s["scored_origins"]]
    state = (;
        kind, contract, slot = Int(s["slot"]), grid = Float64.(s["grid"]), values = Float64.(s["values"]),
        logprior = Float64.(s["logprior"]), weights = Float64.(s["weights"]),
        logreference = Float64.(s["logreference"]),
        table = (;
            A = Float64.(s["table_A"]), B = _matrix_from_rows(s["table_B"], K), V = Float64.(s["table_V"]),
            n = Int(s["table_n"]),
        ),
        pending, moments, truth = Float64.(s["truth"]), tabulated = Int(s["tabulated"]),
        rate = Float64(s["rate"]), n_eff = Float64(s["n_eff"]), sigma_bar = Float64(s["sigma_bar"]),
        last_score = Float64(s["last_score"]), solver_iterations = Int(s["solver_iterations"]),
        solver_residual = Float64(s["solver_residual"]), solver_converged = Bool(s["solver_converged"]),
        failed_members = Int(s["failed_members"]),
        members = [filters[i] for i in 1:K], reference = get(filters, 0, nothing),
    )
    return (; state, metadata)
end
