# ConfigurableEpi

ConfigurableEpi does configurable inference and forecasting for compartmental models over data streams.
For ConfigurableEpi, a model is a vectorfield for some dynamical model combined with a set of stochastic latent drivers and a link between observable components and data.
The inference "engine" is defined as a combination of two choices:

- A filtering approach.
  This defines how the distribution over the latent state of the model updates conditional on the new data arriving in the stream and the current static hyperparameter estimate.
- A static hyperparameter estimation approach.
  This defines how a filtering pass, or filtering passes, are used to infer hyperparameters.

## Connection to AlgebraicEpiMech

At the moment, ConfigurableEpi is designed to work with AlgebraicEpiMech insofar as a petri net representation of the dynamics is the entry point to constructing a valid model.
In principle, other petri net or vectorfield functions could be used as an entry point, however, AlgebraicEpiMech comes with an enforced low level naming convention for rate parameters which simplifies model construction.

## Engines

Four engines are currently supported, one of them experimental:

  | Filter             | Hyperparameters     | Engine                                                                                                                        |
  | ------------------ | ------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
  | `UKF()`            | `Optimise()`        | Unscented Kalman filter; hyperparameters by maximising the differentiable marginal log-posterior.                             |
  | `PF(n_particles)`  | `LiuWest()`         | Bootstrap particle filter; hyperparameters learned online in the particle cloud by the Liu-West kernel.                       |
  | `EnKF(n_ensemble)` | `EKP(...)`          | Augmented ensemble Kalman filter; hyperparameters by outer ensemble Kalman inversion.                                         |
  | `PF(n_particles)`  | `SplitMixture(...)` | Experimental. A grid of PF + Liu-West filters over one slow static, weighted by forecast score (see [below](#split-mixture)). |

Other pairings are currently rejected.
Only the particle filter handles jump drivers such as `ArrivalProcess`.

Every engine forecasts by simulation.
The particle filter and the EnKF roll their own members forward; the UKF draws `n_draws` states jointly from its filtered Gaussian at the forecast origin.
Each draw is then simulated through the model's process noise and its exact observation distribution, so the forecast carries the latent's uncertainty and its covariance with the compartments.
The UKF's `obs_jitter` only keeps the filter's covariance full-rank, so the forecast leaves it out.
Two repairs keep every UKF draw valid without changing its distribution:

- negative eigenvalues of the origin covariance, usually rounding error, are set to zero, which adds no variance;
- a compartment drawn below zero is raised to `STATE_FLOOR`, the floor the dynamics applies before every step anyway.

Rejecting or truncating draws instead would change the distribution, and could stall a forecast at a trough where many draws fall below zero.
The summary reports `origin_cov_min_eigenvalue`, `origin_cov_clamped_dims` and `origin_draws_floored_frac` under `ukf`.

### Split mixture

`SplitMixture` is experimental: its interface and results may change between releases.

It treats two kinds of static parameter differently.
A slow static is one the data inform only in rare episodes, such as a level that only shows at epidemic peaks.
An online learner with a finite memory keeps overwriting what earlier episodes taught it about such a parameter.
A fast static, such as an innovation scale or a dispersion, is informed a little by every observation.

The slow static, named in `parameters`, gets a fixed grid of `grid_points` values spanning `grid_span` prior standard deviations either side of its prior mean, in its unconstrained coordinate.
Each grid value is a member: a PF + Liu-West engine with the slow static fixed there, learning every other static by `liu_west`.
Members filter every slot once and are never refiltered.
They start from one seed, so their differences are not sampling noise.

At every `score_stride`-th slot from `score_warmup`, each member forecasts `score.draws` paths over `score.horizons`.
Once those targets are observed the origin joins a table of the mixture's marginal CRPS on the `log(y + 1)` scale.
The weights over the grid minimise `rate × mean score + KL(w ‖ reference)`.
The reference is either the slow static's prior or the cloud of a separate Liu-West filter over every static.
The `plugin` learning rate matches the score's own sampling information; a `fixed` rate sets it.
The forecast draws members by weight, and each member's cloud by particle weight.

The score tilt assumes the slow static really is static, so that past forecasts say which values forecast well.
For a parameter that drifts it pulls towards an old regime, and such a parameter belongs in the filtered state.

`fit_forecast!` appends slots, as for PF + Liu-West.
`reseed_split_mixture!(deepcopy(engine), seed)` makes a forecast fork, which filters and forecasts without scoring or refitting, for data the persistent engine should not keep, such as provisional days.
`split_mixture_state` returns the grid, its weights and the reference.

### Saving and restoring an engine

Saved engine state is experimental, and its format may change between releases.

A fitted PF + Liu-West or split-mixture engine can be saved and later restored, so that a long fit on settled data is done once and a later run only assimilates the new days and forecasts.
`engine_state(engine)` returns the engine's filtering state as plain arrays and numbers, with a contract describing the layout they assume (state and parameter order, particle counts, `dt`, `supersample`, and for a split mixture its grid parameter and score settings).
`write_engine_state(dir, state; metadata)` writes it as parquet tables and a `manifest.toml` that holds the small arrays, the contract, your `metadata` and a SHA-256 per table.
The manifest is written last, so a directory that has one is complete, and an existing state is never overwritten.

To continue, rebuild the engine from the same configuration and install the state with `restore_engine_state!(engine, read_engine_state(dir).state; seed)`.
The contract is checked first, and a mismatch is an error naming the entry.
Random streams are not saved: the restored engine is reseeded from `seed`, so it continues the original in distribution, not draw for draw.
Save the persistent engine, not a forecast fork; restore it, then fork it.

## The model contract

An `EpiModel` bundles everything an engine needs:

```julia
using ConfigurableEpi, AlgebraicEpiMech, Catlab

pn = attach_observation(dom(create_model(OnePopulationTyping(), SEIR())), AtEvent(:transmission); n_stages = 2)
rates(latent, hyper, t) = (transmission_S_I = hyper.gamma * hyper.R0 * latent.Rt / hyper.N,)
vf! = build_petri_vf(pn, rates; defaults = (E_to_I = 1 / 2, I_to_R = 1 / 1.5, O_transmission_1_to_O_transmission_2 = 1 / 6.6))

drivers = (AR1ParamSpec(:Rt; init = positive_gaussian(:Rt, 1.0, 0.05), mu = 1.0, tau = 30.0, sigma = 0.05),)
layout = StateLayout(pn, drivers; signal_names = (:reports,))
stochastic = build_stochastic_update(layout, drivers)

N = 1.0e7
seed = (S = N - 200.0, E = 100.0, I = 100.0, R = 0.0, O_transmission_1 = 0.0, O_transmission_2 = 0.0)
x0 = vcat([seed[n] for n in ode_names(layout)], collect(stochastic.to_unconstrained((Rt = 1.0,))))

model = EpiModel(;
    vectorfield! = vf!, layout, stochastic,
    observation = (SignalObservationSpec(1, NegBinomialNoise(phi = (l, h, t) -> h.phi); mean_modifier = 0.005),),
    hyperparams = (gamma = 1 / 1.5, R0 = 2.0, N = N, phi = 140.0),
    priors = (R0 = positive_gaussian(:R0, 2.0, 0.75),),
    initial_state = x0,  # a vector, or hyperparams -> vector
)

engine = build_inference(UKF(), Optimise(), model; dt = 7.0, n_ahead = 4)
result = fit_forecast!(engine, weekly_counts, 1)
result.quantiles     # [horizon, quantile] at DEFAULT_QS
result.samples       # [horizon, draw], the predictive draws behind the quantiles
result.fitted_means  # fitted observation means over the series
result.summary       # (parameter, statistic, value) estimates and diagnostics
result.latents       # filtered latent (mean, sd) per slot; latent_path_rows makes them rows
```

- **Rates.** `build_petri_vf(pn, rates; defaults)` gives the vector field.
  `rates(latent, hyperparams, t)` returns the time-varying transition rates by name; `defaults` fixes the rest.
- **Drivers.** `AR1ParamSpec`, `RWParamSpec` and `IntegratedParamSpec` are continuous latents, and `ArrivalProcess` is a marked jump process.
  `StateLayout` places compartments, observation accumulators and latents in one state vector, and `build_stochastic_update` builds their noise update.
- **Observation.** `SignalObservationSpec` reads a signal's accumulator, scales it by `mean_modifier` and adds noise (`NegBinomialNoise`, `PoissonNoise` and others).
  Ascertainment trends, day-of-week effects and seasonal forcing plug in here.
  `WeightedStateSpec` reads a weighted sum of states, `ShareSignalSpec` a share of incidence and `LatentObservationSpec` a latent alone; `SlotSeries` and `LinearScale` modify a mean.
  A nowcast scales the expected count by a `ReportingFractionModifier` rather than adjusting the data.
  With several observations each slot is a vector, and a `missing` component (a signal absent that slot) is skipped by every filter.
- **Hyperparameters.** `hyperparams` holds every fixed value and the starting value of each learned one; `priors` names the learned subset.
  `likelihood_warmup_days` leaves the first days out of the marginal log-likelihood, so the transient from an approximate start does not inform them.
  The priors are independent unless `joint_prior` couples some of them: `RtNBVariancePrior` puts a joint prior on the Rt scale and the negative-binomial dispersion through the relative variance they add and the share of it from transmission.
  `prior_moments` and `sample_prior` give a coupled prior's moments and draws; the particle filter starts its learned slots from the prior and its Liu-West kernel uses those moments, and EKP refuses a coupled prior.

[Inference engines](../examples/inference_engines.md) runs all three engines on simulated data, and [Low-level filtering](../examples/low_level_filtering.md) wires the same building blocks into LowLevelParticleFilters directly.

## Initialisation

A model builds its state at `t = 0` from an `InitialisationStrategy`.
The strategy is typically an `initialisation` field of the run's config, parsed from `[initialisation.<name>]` and checked by `validate_initialisation`:

- `peak_at_start` assumes the fit starts at a prevalence peak, `S/N = 1 / (R0 χ(0))`.
- `peak_from_history` finds an observed peak in the history and carries its susceptible fraction back to the start, falling back to `1 / R0` without one.
- `slow_mode` reconstructs the susceptible fraction from the incidence observed before the fit starts, with uncertainty from an unknown starting immunity and historical ascertainment.

`initial_seed(strategy, SeedContext(; durations, population, bin_days, ascertainment, ...))` returns the susceptible fraction and the `E`, `I` and reporting-stage occupancies.
The peak strategies fill the stages from the first count at a constant incidence; `slow_mode` fills them from the incidence growth rate over the last three bins of its history.
`chain_stage_seed` fills any further chain, such as a wastewater shedding chain, from the same infection stream.

### Replay and warm start

A multi-strain or age-structured model has more immune classes than one observed count can place.
`replay_state` integrates the model's own net over an incidence history with its infection transitions switched off and infections entering each cell at the prescribed rate, so waning, progression and the observation chains run as the model has them.
A `ReplayModel(pn, layout, rates; cells, cell, weight)` holds what it needs: the vector field, the same field with infection off (`build_replay_vf`), the layout, and the `InfectionRoutes` read off the net by `infection_routes`.
`replay_scale_moments` turns an uncertain historical ascertainment into a mean and rank-one covariance for the replayed state.
`deterministic_spinup` integrates the same model with infection on, along a given latent path.
All three take an `integrator` keyword (below).

The replay sets who is immune; the recent infections come from the signal itself.
`signal_incidence` turns the counts reported just before the start into infections at the model's observation level, `splice_incidence` puts them at the end of a longer history, and `history_closure` checks that the history reproduces the signal.
`closed_loop_start` stops the replay a window before the start and lets the model run those days, choosing the transmission multiplier that continues the observed growth (`closing_incidence`) and scaling the infected compartments to the observed rate.

Every integration, from the filter step (`build_full_dynamics`) to the spin-up, takes `supersample` substeps of a SeeToDee explicit integrator, any `integrator::Type{<:SeeToDee.AbstractIntegrator}` built as `integrator(f, dt; supersample)` and `Rk4` by default.
The substep must resolve the fastest rate the model can reach: `assert_integration_stable(IntegrationBounds(durations; n_E, n_I, R_eff_max, extra_rates), dt, supersample; integrator)` errors past the integrator's `stability_limit` and warns within `STABILITY_HEADROOM` of it.
An integrator without a known limit needs `limit` passed.

## Contact structure

Contact between groups comes from tables the caller owns; the package ships no data.

- `load_radiation_matrix(locations; path)` reads an `origin,destination,flow` table into a row-normalised matrix of contact between locations, and `contact_matrix(M, a_com)` mixes it with within-location contact.
- An `AgeMixing` holds a population on `AgeBand`s, given in months so the first year of life can be banded finely, with a matrix of mean daily contacts per setting, such as `(; school, other)`.
  `contact_spectral_radius` is the spectral radius of all settings together.
- `load_age_mixing(location, bands; distribution_path, contact_path)` regroups an age distribution and contact tables from a base grid onto any bands that partition it, keeping the total contacts between two bands symmetric when the base tables are.
  A `contact_path` NamedTuple reads one table per setting.
- `load_setting_contacts(location, bands; matrix_path, population_path)` reads layered contact matrices and populations on the tables' own age groups.

A `SchoolCalendar` (`load_school_calendar`) gives the daily fraction of school contact active, and an `AnchoredCalendar` reads it on model time.

## Inference configuration

The engine pairing and its cadence can be read from TOML: `build_inference(validate_inference_config(from_toml(InferenceConfig, "inference.toml")), model)`.

```toml
n_ahead = 4
step_days = 7
learn_params = ["R0_baseline"]

[filter.pf]
n_particles = 2000

[hyper.liu_west]
discount = 0.97

[priors.phi]
mean = 50.0
std = 10.0
```

The `[filter.<name>]` and `[hyper.<name>]` tables select the engine (`ukf`, `pf`, `enkf`; `optimise`, `liu_west`, `ekp`, `split_mixture`) and set its options, and `[priors]` overrides a model's default priors by name.
`integrator` names a SeeToDee integrator (`"Rk4"`, the default, `"Rk3"`, `"Heun"`, `"ForwardEuler"`), and `build_inference` and `EngineSettings` take the type itself.

`InferenceConfig` holds only what the package reads.
Run settings such as data paths, the observation scale, burn-in and the forecast schedule belong to the run script, which embeds the config as one field of its own `@option` type:

```julia
@option struct MyRun
    data::String
    burnin_observations::Int
    inference::InferenceConfig   # an [inference] table in the run's TOML
end
```

## Conventions

- Latent coefficients live in the state vector in the **unconstrained** chart of their `init` prior and are read back constrained through `stochastic.extract`; every observation spec sees them constrained.
- Model time `t` is days since the first observation.
  Seasonality and ascertainment are anchored to the calendar once, at build time.
- Observations are given on the regular `step_days` grid, with `missing` where there is no observation.
  The filter predicts through a missing slot without correcting, so a reporting gap does not compress time.
- A rate function receives `(latent, hyperparams, t)`; a noise or mean parameter is a `Real` or a function of the same three arguments.

## Source layout

```
src/
  ConfigurableEpi.jl      module, imports, exports
  model/                  everything that defines a model: TOML-backed options and InferenceConfig,
                          priors, state layout, latent processes,
                          dynamics, observation, seasonality, ascertainment, day-of-week effects,
                          initialisation, contact structure, and EpiModel itself
  inference/              the shared engine machinery (build_inference / fit_forecast!) and the
                          UKF, particle filter, ensemble and split-mixture engines
  output/                 forecast rolls and quantiles, backtest tables, sample output, data linkage
```

The full list of exports is in the [API reference](../api/configurableepi.md).
