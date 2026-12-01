# The marginal CRPS of a mixture of forecasters, tabulated from their forecast draws, and the
# weights over the forecasters that trade that score against a reference.

# Summed over score origins, the mixture's score is Σ wᵢ Aᵢ - ½ Σ wᵢ wⱼ Bᵢⱼ, with Aᵢ = E|Yᵢ - x| and
# Bᵢⱼ = E|Yᵢ - Yⱼ'| averaged over the scored horizons. `V` holds the Monte Carlo variance of each
# `A` entry, a diagnostic.
mutable struct CRPSTable
    A::Vector{Float64}
    B::Matrix{Float64}
    V::Vector{Float64}
    n::Int
end

CRPSTable(n_members::Integer) = CRPSTable(zeros(n_members), zeros(n_members, n_members), zeros(n_members), 0)

function _keep!(t::CRPSTable, keep)
    t.A, t.B, t.V = t.A[keep], t.B[keep, keep], t.V[keep]
    return t
end

_table_score(t::CRPSTable, w) = dot(w, t.A) - 0.5 * dot(w, t.B, w)
function _table_gradient!(g, t::CRPSTable, w)
    mul!(g, t.B, w)
    @. g = t.A - g
    return g
end
_table_hessian!(H, t::CRPSTable, _w) = (@. H = -t.B; H)

# The expected CRPS of a mixture is convex in its weights, since |x - y| is conditionally negative
# definite; a `B` estimated from paired draws need not be, and then a stationary point of the
# weight objective can be a maximum. Drop the estimate's positive curvature along the simplex.
function _convex(t::CRPSTable)
    n = length(t.A)
    n > 1 || return t
    tangent = nullspace(ones(1, n))   # orthonormal directions that keep the weights summing to one
    curvature = eigen(Symmetric(tangent' * t.B * tangent))
    concave = curvature.values .> 0
    any(concave) || return t
    V = tangent * curvature.vectors[:, concave]
    return CRPSTable(t.A, t.B - V * Diagonal(curvature.values[concave]) * V', t.V, t.n)
end

# Mean absolute difference over `rows` between draw `k` of `X` and draw `k + shift` of `Y`,
# averaged over draws. A nonzero shift pairs distinct draws even when the forecasters share seeds.
function _mean_paired_distance(X, Y, rows, shift::Integer)
    m = size(X, 2)
    total = 0.0
    @inbounds for k in 1:m
        l = mod1(k + shift, m)
        terms = 0.0
        for r in rows
            terms += abs(Float64(X[r, k]) - Float64(Y[r, l]))
        end
        total += terms / length(rows)
    end
    return total / m
end

# The mean distance from each draw to the outcome, and the Monte Carlo variance of that mean.
function _distance_to_outcome(X, outcome, rows)
    m = size(X, 2)
    total, total_sq = 0.0, 0.0
    @inbounds for k in 1:m
        terms = 0.0
        for r in rows
            terms += abs(Float64(X[r, k]) - outcome[r])
        end
        distance = terms / length(rows)
        total += distance
        total_sq += abs2(distance)
    end
    mean_distance = total / m
    return mean_distance, max(total_sq / m - mean_distance^2, 0.0) / m
end

# Add one origin: `draws[i]` is member `i`'s `[horizon, draw]` matrix, `outcome` the observed
# value per horizon (`NaN` where unobserved). False, and nothing added, when no horizon is observed.
function _add_crps_origin!(t::CRPSTable, score::MarginalCRPS, draws::AbstractVector, outcome)
    rows = findall(isfinite, outcome)
    isempty(rows) && return false
    for i in eachindex(draws)
        mean_distance, variance = _distance_to_outcome(draws[i], outcome, rows)
        t.A[i] += mean_distance
        t.V[i] += variance
        for j in 1:i
            value = 0.0
            for shift in 1:score.pairings
                value += _mean_paired_distance(draws[i], draws[j], rows, shift)
            end
            value /= score.pairings
            t.B[i, j] += value
            i == j || (t.B[j, i] += value)
        end
    end
    t.n += 1
    return true
end

function _kl(w, logw, logbase)
    total = 0.0
    for i in eachindex(w)
        w[i] > 0 && (total += w[i] * (logw[i] - logbase[i]))
    end
    return total
end

function _weighted_quantile(values, weights, q)
    order = sortperm(values)
    cumulative = cumsum(weights[order])
    return values[order[min(searchsortedfirst(cumulative, q * cumulative[end]), length(order))]]
end

# For the marginal CRPS of a Gaussian forecast with sd σ the expected score has curvature
# 1 / (σ √π) and its gradient variance 1 / 3; their ratio, times 1 / σ, is the plug-in rate per
# effective origin.
const _CRPS_INFORMATION_RATIO = 3 / sqrt(π)

"""
    fit_mixture_weights(table, logbase; rate, tol = 1e-8, maxiter = 500)
        -> (; weights, objective, score, iterations, residual, converged)

The weights on the simplex minimising `rate × mean score + KL(w ‖ base)`, with
`base ∝ exp(logbase)`; `wᵢ ∝ baseᵢ exp(-rate × ∂ᵢ mean score)` at the minimum. Newton's method in
log-weights on that fixed point, with a damped fixed-point step when Newton does not lower the
objective. `rate = 0` or an empty table returns the base. The table's estimated `B` is first made
convex along the simplex, as the expected score is. `score` is the fitted mixture's mean score on
the table as given and `residual` the L1 distance of the weights from their fixed-point update; a
final residual below `sqrt(tol)` also counts as converged.
"""
function fit_mixture_weights(table::CRPSTable, logbase::AbstractVector; rate::Real, tol::Real = 1.0e-8, maxiter::Integer = 500)
    rate >= 0 || throw(ArgumentError("rate must be nonnegative, got $rate"))
    all(isfinite, logbase) || throw(ArgumentError("base weights must be positive and finite"))
    lb = logbase .- logsumexp(logbase)
    total = Float64(table.n)
    if rate == 0 || total <= 0
        w = exp.(lb)
        score = total > 0 ? _table_score(table, w) / total : NaN
        return (; weights = w, objective = 0.0, score, iterations = 0, residual = 0.0, converged = true)
    end
    scale = rate / total
    given, table = table, _convex(table)
    n = length(lb)
    lw = copy(lb)
    w = exp.(lw)
    g, target, trial_l, trial_w = similar(w), similar(w), similar(w), similar(w)
    H, jacobian = zeros(n, n), zeros(n, n)
    objective_at(weights, logweights) = scale * _table_score(table, weights) + _kl(weights, logweights, lb)
    function try_step!(direction, step, current)
        @. trial_l = lw + step * direction
        trial_l .-= logsumexp(trial_l)
        @. trial_w = exp(trial_l)
        trial = objective_at(trial_w, trial_l)
        (isfinite(trial) && trial <= current) || return nothing
        return trial
    end
    objective = objective_at(w, lw)
    iterations, converged, residual = 0, false, Inf
    direction = similar(w)
    while iterations < maxiter
        iterations += 1
        _table_gradient!(g, table, w)
        @. target = lb - scale * g
        target .-= logsumexp(target)
        residual = sum(i -> abs(w[i] - exp(target[i])), eachindex(w))
        if residual < tol
            converged = true
            break
        end
        accepted = nothing
        # Newton on `log w - target(w) = const`: the Jacobian is I + scale × H × (diag(w) - w wᵀ).
        _table_hessian!(H, table, w)
        Hw = H * w
        @inbounds for j in 1:n, i in 1:n
            jacobian[i, j] = scale * (H[i, j] * w[j] - Hw[i] * w[j]) + (i == j)
        end
        newton = try
            jacobian \ (target .- lw)
        catch
            nothing
        end
        if newton !== nothing && all(isfinite, newton)
            direction .= newton
            step = 1.0
            while accepted === nothing && step > 1.0e-3
                accepted = try_step!(direction, step, objective)
                step /= 2
            end
        end
        if accepted === nothing
            @. direction = target - lw
            step = 1.0
            while accepted === nothing && step > 1.0e-12
                accepted = try_step!(direction, step, objective)
                step /= 2
            end
        end
        accepted === nothing && break
        lw, trial_l = trial_l, lw
        w, trial_w = trial_w, w
        objective = accepted
    end
    _table_gradient!(g, table, w)
    @. target = lb - scale * g
    target .-= logsumexp(target)
    residual = sum(i -> abs(w[i] - exp(target[i])), eachindex(w))
    converged = converged || residual < sqrt(tol)
    return (; weights = w, objective, score = _table_score(given, w) / total, iterations, residual, converged)
end
