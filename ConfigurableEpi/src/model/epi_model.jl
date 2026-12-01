# The full model definition handed to `build_inference`.

"""
    EpiModel(; vectorfield!, layout, stochastic, observation, hyperparams, priors, initial_state,
             initial_latent_variance = (;), initial_learned_variance = (;),
             initial_accumulator_variance = (;), forgetting_memory_days = (;),
             derived_hyperparameters = nothing, initial_covariance = (hyper, x0, P) -> P,
             initial_particle = (rng, hyper, x0) -> x0, likelihood_warmup_days = 0,
             joint_prior = Independent())

Everything [`build_inference`](@ref) needs to fit and forecast one model:

- `vectorfield!`: the Petri vector field from [`build_petri_vf`](@ref).
- `layout`, `stochastic`: the [`StateLayout`](@ref) and [`StochasticUpdate`](@ref).
- `observation`: a tuple of observation specs.
- `hyperparams`: every hyperparameter the rates, drivers and observation read, including the
  starting value of each learned one.
- `priors`: `name => ParameterDistribution` for the hyperparameters to learn (a subset of
  `hyperparams`, at least one).
- `initial_state`: the model-state vector at `t = 0`, or a function `hyperparams -> vector` when
  the seed depends on the parameters (an equilibrium `S(0) = N / R0`, say).
- `initial_*_variance`: by-name overrides of the initial variance of latent coefficient slots,
  learned slots (PF) and reset accumulators (EnKF), in unconstrained space.
- `forgetting_memory_days`: the model's default Liu-West forgetting memories (parameter => days),
  overridden per key by `LiuWest.forgetting_memory_days`.
- `derived_hyperparameters`: optional `hyper -> NamedTuple` summarised alongside the learned
  parameters by the particle filter.
- `initial_covariance(hyper, x0, P)`: the Gaussian filters' initial state covariance, given the
  default `P` built from the variances above.
- `initial_particle(rng, hyper, x)`: a particle's initial model state, given `x`, the initial
  state with the per-slot noise added (to clamp or renormalise it, say).
- `likelihood_warmup_days`: the first days of observations that the filter corrects on but that
  a marginal log-likelihood leaves out, so the transient from an approximate start does not
  inform the hyperparameters.
- `joint_prior`: the [`PriorCoupling`](@ref) of the `priors`, such as an [`RtNBVariancePrior`](@ref).
"""
struct EpiModel{VF, L <: StateLayout, SU <: StochasticUpdate, O <: Tuple, H <: NamedTuple, P <: NamedTuple, X, D, C, Q, J <: PriorCoupling}
    vectorfield!::VF
    layout::L
    stochastic::SU
    observation::O
    hyperparams::H
    priors::P
    build_x0::X
    initial_latent_variance::NamedTuple
    initial_learned_variance::NamedTuple
    initial_accumulator_variance::NamedTuple
    forgetting_memory_days::NamedTuple
    derived_hyperparameters::D
    initial_covariance::C
    initial_particle::Q
    likelihood_warmup_days::Float64
    joint_prior::J
end

function EpiModel(;
        vectorfield!, layout::StateLayout, stochastic::StochasticUpdate,
        observation::Tuple{Vararg{ObservationSpec}}, hyperparams::NamedTuple, priors::NamedTuple,
        initial_state, initial_latent_variance::NamedTuple = (;), initial_learned_variance::NamedTuple = (;),
        initial_accumulator_variance::NamedTuple = (;), forgetting_memory_days::NamedTuple = (;),
        derived_hyperparameters = nothing, initial_covariance = (hyper, x0, P) -> P,
        initial_particle = (rng, hyper, x0) -> x0, likelihood_warmup_days::Real = 0,
        joint_prior::PriorCoupling = Independent(),
    )
    isempty(observation) && throw(ArgumentError("observation must hold at least one spec"))
    isempty(priors) && throw(ArgumentError("priors must name at least one hyperparameter to learn"))
    for (name, prior) in pairs(priors)
        haskey(hyperparams, name) ||
            throw(ArgumentError("learned parameter $name has no starting value in hyperparams"))
        prior_name(prior) == name ||
            throw(ArgumentError("prior for $name is named $(prior_name(prior))"))
    end
    build_x0 = initial_state isa AbstractVector ? Returns(collect(float.(initial_state))) : initial_state
    x0 = build_x0(hyperparams)
    length(x0) == layout.total_dim ||
        throw(DimensionMismatch("initial state has length $(length(x0)); the layout has $(layout.total_dim) slots"))
    ParameterPriorBundle(priors; joint = joint_prior)
    return EpiModel(
        vectorfield!, layout, stochastic, observation, hyperparams, priors, build_x0,
        initial_latent_variance, initial_learned_variance, initial_accumulator_variance,
        forgetting_memory_days, derived_hyperparameters, initial_covariance, initial_particle,
        _warmup_days(likelihood_warmup_days), joint_prior,
    )
end

_warmup_days(days::Real) = days >= 0 ? Float64(days) : throw(ArgumentError("likelihood_warmup_days must not be negative, got $days"))

# `model` with the named fields replaced.
_rebuild(model::EpiModel; replaced...) = EpiModel((get(replaced, f, getfield(model, f)) for f in fieldnames(EpiModel))...)

"""
    with_likelihood_warmup(model::EpiModel, days) -> EpiModel

`model` with its `likelihood_warmup_days` set to `days`.
"""
with_likelihood_warmup(model::EpiModel, days::Real) = _rebuild(model; likelihood_warmup_days = _warmup_days(days))

"""
    with_fixed_hyperparams(model::EpiModel, fixed::NamedTuple) -> EpiModel

`model` with the learned parameters named in `fixed` held at those values: they leave the learned
set and its per-parameter options, and their values replace the starting ones. At least one
learned parameter must remain, and a parameter the joint prior couples cannot be fixed.
"""
function with_fixed_hyperparams(model::EpiModel, fixed::NamedTuple)
    unknown = [name for name in keys(fixed) if !haskey(model.priors, name)]
    isempty(unknown) || throw(
        ArgumentError("cannot fix $unknown: not learned parameters of this model (learned: $(collect(keys(model.priors))))")
    )
    coupled = intersect(keys(fixed), joint_prior_parameters(model.joint_prior))
    isempty(coupled) || throw(ArgumentError("cannot fix $coupled: the joint prior couples them"))
    without(nt::NamedTuple) = (kept = Tuple(n for n in keys(nt) if !haskey(fixed, n)); NamedTuple{kept}(Tuple(nt[n] for n in kept)))
    priors = without(model.priors)
    isempty(priors) && throw(ArgumentError("fixing $(collect(keys(fixed))) leaves no learned parameter"))
    return _rebuild(
        model; hyperparams = merge(model.hyperparams, map(Float64, fixed)), priors,
        initial_learned_variance = without(model.initial_learned_variance),
        forgetting_memory_days = without(model.forgetting_memory_days),
    )
end

"""
    initial_state(model::EpiModel, hyperparams = model.hyperparams) -> Vector

The model-state vector at `t = 0` under `hyperparams`.
"""
initial_state(model::EpiModel, hyperparams = model.hyperparams) = model.build_x0(hyperparams)

ParameterPriorBundle(model::EpiModel) = ParameterPriorBundle(model.priors; joint = model.joint_prior)

"""
    with_joint_prior(model::EpiModel, joint_prior::PriorCoupling) -> EpiModel

`model` with its priors coupled by `joint_prior`; `Independent()` uncouples them.
"""
function with_joint_prior(model::EpiModel, joint_prior::PriorCoupling)
    ParameterPriorBundle(model.priors; joint = joint_prior)
    return _rebuild(model; joint_prior)
end

"The names of the learned hyperparameters."
learned_names(model::EpiModel) = keys(model.priors)
