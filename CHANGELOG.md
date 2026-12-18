# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## v0.3.4

All three packages move to 0.3.4.
AlgebraicEpiMech has no changes.

### Added

- ConfigurableEpi: the online engines (PF + Liu-West and, experimentally, the split mixture) forecast with nothing to assimilate from the empty `update_range = (T + 1):T`, the default once the engine is past the origin `T` (after `restore_engine_state!`, or when every new observation is withheld).
  The first target is drawn from the cloud already predicted to `T + 1`, a split mixture keeps its weights, and the later targets roll on from the same draws.
  `forecast_ensemble` takes `predicted = true` for states already at the first target.

### Changed

- ConfigurableEpi: requires LowLevelParticleFilters 3.41, which resamples from the filter's own `rng`.
  `PFLiuWestEngine` no longer has a `resampling_rng` field or lends a stream to the task-local RNG around each predict; the filter's `rng` drives resampling as well as the dynamics, measurement and Liu-West draws.
  A `deepcopy` of an engine built with an explicit independent `rng` is still an isolated fork.
  Seeded PF + Liu-West and split-mixture results differ from 0.3.3, and `restore_engine_state!` and `reseed_split_mixture!` draw one fewer seed.

## v0.3.3

All three packages move to 0.3.3.
AlgebraicEpiMech has no changes.

### Fixed

- ConfigurableEpi (experimental): the saved engine state's contract now includes each learned parameter's bounds and the score's `pairings`.
  A state is no longer restored into an engine that would read its particle coordinates through another transform, or score with another number of pairings.
  States saved by 0.3.1 do not restore.
- ConfigurableEpi (experimental): `restore_engine_state!` also resets a split mixture's score seed from the restore seed, so a continuation depends on the restore seed alone and not on the seed the engine was built with.

## v0.3.1

All three packages move to 0.3.1.
AlgebraicEpiMech has no changes.

### Added

- ConfigurableEpi (experimental): the split-mixture engine, `PF` + `SplitMixture`.
  A grid of PF + Liu-West members over one slow static, each learning the other statics, weighted by the marginal CRPS of the mixture's forecasts and shrunk towards a reference.
  Options `SplitMixture`, `MarginalCRPS`, `SpreadMatchedRate`, `FixedRate`, `LiuWestReference` and `PriorReference` under `[hyper.split_mixture]`; `SplitMixtureEngine`, `reseed_split_mixture!` for forecast forks, and `split_mixture_state`.
  It reproduces the upstream engine on a stored regression case.
  Its score forecasts are seeded through `hash`, which Julia 1.13 changed, so one seed gives different results on Julia 1.11 and 1.12 than on 1.13.
  New dependency `LogExpFunctions`.
- ConfigurableEpi: `with_fixed_hyperparams` holds some learned parameters at given values; parameters a joint prior couples cannot be fixed.
- ConfigurableEpi (experimental): saved engine state.
  `engine_state` and `restore_engine_state!` take a fitted `PFLiuWestEngine` or `SplitMixtureEngine` to plain data and back into an engine rebuilt from the same configuration, checking a contract and reseeding the random streams.
  `write_engine_state` and `read_engine_state` keep it in a directory of parquet tables and a checksummed `manifest.toml`.
  New dependency `SHA`.
- ConfigurableEpi: `ForecastResult` gains `ess_fraction` and `forecast_members`, filled by the split-mixture engine and `nothing` otherwise.

### Changed

- ConfigurableEpi: a `PFLiuWestEngine` owns its resampling stream (`resampling_rng`) and lends it to LowLevelParticleFilters for each predict.
  With an explicit independent `rng`, such as `Xoshiro(seed)`, a `deepcopy` of the engine is an isolated fork; engines built with the default `rng` still share the task-local stream for other draws.
  Seeded PF + Liu-West results differ from 0.3.0 because resampling now uses the engine's own stream.
- The wrapper's `[sources]` are pinned to the release tag, and the getting-started page says how a project outside this repository pins both packages.
  A CI job resolves and loads such a project at the commit under test.
- ConfigurableEpi: a committed engine state, written by this version, is read and restored by the tests, so a LowLevelParticleFilters release that changes its particle-filter state shows up as a failure.

## v0.3.0

All three packages move to 0.3.0.

### Added

- AlgebraicEpiMech: `include_reflexives` takes `true`/`false`, a transition type name such as `:waning`, or a collection of names, and `default_reflexives` lists a model's defaults.
  The `ImmuneHistory` builder now honours the keyword.
- AlgebraicEpiMech: stratum movement.
  `ContactStratification(...; transitions = [:child => :adult])`, forwarded by `AgeStratification` and `GeographicStratification`, adds movement boxes, and `add_strata_transition!` adds one.
  `compose_stratifications` multiplies movement graphs, and `include_reflexives = :strata` makes a factor passive for movement.
- AlgebraicEpiMech: births and deaths.
  `Demography(; births, deaths, importation)` is a field of every compartmental model and of `ContactStratification`, which forward the keywords (`SIR(births = [:S])`).
  `add_birth!` and `add_death!` add the boxes; `include_reflexives = :death` adds passive deaths.
- AlgebraicEpiMech: importation, a per-capita uninfected-to-infected transition with no infector, declared by `Demography(importation = true)` and kept through a stratification factor by `include_reflexives = :importation`; `add_importation!` adds one.
- AlgebraicEpiMech: `ImmuneHistory(...; waning = true)` adds per-strain waning edges `wane_<strain>_<class>`.
- AlgebraicEpiMech: `AtEvent((:transmission, :importation); source = :infection, group = f)` records several transitions into one set of chains, merged across strata by `group`.
- AlgebraicEpiMech: `kinetic_structure` analyses a Petri net into sparse zero-order, first-order and factored catalysed terms by rate class, and `vectorfield_factored` evaluates it.
- ConfigurableEpi: `build_petri_vf` runs on `vectorfield_factored` and takes `rate_class` and the other `kinetic_structure` keywords.
- ConfigurableEpi: `build_stochastic_update(...; state_params)` passes values computed from the pre-step state to a latent's process, and `StateLayout(pn, specs; observation_prefixes)` reads several observation chains on one event.
- ConfigurableEpi: `EpiModel` gains `initial_covariance`, `initial_particle` and `likelihood_warmup_days`, with `with_likelihood_warmup`.
  `marginal_loglik(...; warmup)` corrects on the warm-up without scoring it.
- ConfigurableEpi: every `fit_forecast!` returns a `ForecastResult`, whose `latents` holds the filtered latents over `update_range`; `latent_path_rows` turns them into rows.
  `forecast_ensemble(...; observe_state)` sees every draw from the origin on.
- ConfigurableEpi: observation kinds.
  `WeightedStateSpec` observes a weighted sum of states, `ShareSignalSpec` a share of incidence and `LatentObservationSpec` a mean that reads no compartment; `SlotSeries` and `LinearScale` modify a mean.
  The nowcast adjusts the expected count: `ReportingFractionModifier`, `FullReporting`, `set_reporting_fractions!`, `build_reporting_observation` and the `ReportingMode`s `CorrectedObservations` and `ThinnedObservations`.
- ConfigurableEpi: `STATE_FLOOR`.
- ConfigurableEpi: initialisation strategies `SlowModeInitialisation`, `PeakAtStartInitialisation` and `PeakFromHistoryInitialisation` (subtypes of `InitialisationStrategy`; `InitialisationConfig` is the `Union` for `@option` fields), checked by `validate_initialisation`.
  `initial_seed(strategy, ::SeedContext)` returns each strategy's susceptible fraction and stage fills, and `chain_stage_seed` fills any further Erlang chain from the same infection stream.
- ConfigurableEpi: replay initialisation.
  `replay_state` integrates a `ReplayModel` (the vector field, the same field with infection off from `build_replay_vf`, the layout and the `InfectionRoutes` from `infection_routes`) over a `BinnedIncidence` history, and `replay_scale_moments` gives its moments under an uncertain incidence level.
  `deterministic_spinup` integrates a model along a given latent path.
- ConfigurableEpi: warm start from the signal before the fit.
  `signal_incidence`, `splice_incidence`, `closing_incidence`, `history_closure` and `log_growth_rate` build and check the recent incidence; `total_infection_rate`, `matched_transmission_multiplier` and `closed_loop_start` set the transmission multiplier and infected compartments that continue it.
- ConfigurableEpi: age structure.
  `AgeMixing` holds a population on `AgeBand`s (checked by `validate_age_bands`) and its contact matrices by setting; `load_age_mixing` regroups base-grid tables onto a model's bands and `load_setting_contacts` reads layered contact matrices, and `contact_spectral_radius` is the radius over all settings.
  `SchoolCalendar`, `load_school_calendar`, `AnchoredCalendar` and `assert_calendar_covers` switch a school layer on model time.
- ConfigurableEpi: joint priors.
  A `PriorCoupling` (`Independent()` by default) sets how a `ParameterPriorBundle` combines its scalar priors, and `RtNBVariancePrior` couples the Rt scale and the negative-binomial dispersion.
  `EpiModel(; joint_prior)` and `with_joint_prior` attach one; `prior_moments` and `sample_prior` give the bundle's moments and draws.
  PF + Liu-West starts its learned slots from the prior and its kernel from `prior_moments`; EKP refuses a coupled prior.
- ConfigurableEpi: `normalise_config_dict` gives an option table built in Julia string keys for `from_dict`.

### Changed

- AlgebraicEpiMech: `type_system(typing, extras...)` builds the codomain from transition kinds, and a typing needs only `get_uninfected_type` and `get_infected_type`.
- AlgebraicEpiMech: `ImmuneHistory` waning reflexives are added in immune-class order, so their transition order is deterministic.
- AlgebraicEpiMech: the transition and demography keywords are typed, so a `Dict`, strings or an untyped `[]` raise `TypeError` (use `Symbol[]`).
- AlgebraicEpiMech: new dependency `SparseArrays`.
- ConfigurableEpi: each engine holds a `core::EngineCore` (model, assembly, settings, prior bundle), so `engine.settings` becomes `engine.core.settings`.
- ConfigurableEpi: `positive_cholesky!` factors in correlation coordinates, so its repair no longer overwrites small latent variances beside large compartment variances.
  This changes UKF results where the old repair did that.
- ConfigurableEpi: one `ObservationSpec{R <: RawMean}` with kinds `Signal`, `SignalSum`, `AllSignals`, `WeightedStates`, `SignalShare` and `LatentOnly` replaces the separate spec structs; the constructor names are kept.
  `resolve_observation(spec, layout)` replaces `resolve_signal_indices(spec, n_signals)`, and `spec.signal_idx`/`spec.signal_indices` become `spec.raw.index`/`spec.raw.indices`.
- ConfigurableEpi: `NegBinomialNoise.sigma_mult` is sampled in simulated draws as a mean-one log-normal perturbation, and the particle-filter log-density refuses a non-zero value.
- ConfigurableEpi: `InferenceConfig` replaces `RunConfig`.
  It holds only the settings the package reads (`filter`, `hyper`, `step_days`, `supersample`, `n_ahead`, `n_draws`, `learn_params`, `priors`), and a run script embeds it in its own config.
  `build_inference`, `resolve_priors` and `resolve_prior_specs` take an `InferenceConfig`.
- ConfigurableEpi: `StateFilter` and `HyperMethod` are abstract supertypes of the option structs; `StateFilterConfig` and `HyperMethodConfig` are the `Union`s for `@option` fields.
- ConfigurableEpi: `config.jl` moved to `src/model/config.jl`.
- ConfigurableEpi: `radiation_mixing.jl` became `src/model/mixing.jl`, which also holds the age loaders, and `load_radiation_matrix` reads its table with the same reader.
- ConfigurableEpi: `forecast_ensemble` always returns `samples[horizon, draw, observation]`, keeping the observation axis for one observation.
  `ForecastResult` still drops it for a one-observation model.
- ConfigurableEpi: UKF + Optimise forecasts by drawing `n_draws` states jointly from the filtered origin Gaussian and simulating each through the model's own process and observation noise, as the PF and EnKF engines do.
  `samples` is no longer `nothing` for the UKF, the quantiles are those of the draws, and any observation kind can be forecast.
  The `rng` keyword now seeds these draws.
- ConfigurableEpi: the integrator is a choice, `Rk4` by default.
  `build_full_dynamics`, `EngineSettings`, `build_inference`, `deterministic_spinup`, `replay_state` and `closed_loop_start` take an `integrator::Type{<:SeeToDee.AbstractIntegrator}`, built as `integrator(f, dt; supersample)`.
  `InferenceConfig` names one with `integrator = "Heun"`, say, resolved by `integrator_type`.
- ConfigurableEpi: `assert_integration_stable` and `required_supersample` take an `integrator` and check it against its `stability_limit`, or a `limit` passed for an integrator without a known one.
  `stability_limit(Rk4)` and `STABILITY_HEADROOM` replace `RK4_STABILITY_LIMIT` and `RK4_WARN_LAMBDA_H`, so RK4's warning starts at `2.785 / 1.4 ≈ 1.99` rather than 2.
- ConfigurableEpi: the EnKF engine runs LowLevelParticleFilters' augmented `EnsembleKalmanFilter{true, true}`, which needs LowLevelParticleFilters 3.32.
  A slot with absent components still corrects on the observed ones only.
- ConfigurableEpi: `max_transition_rate`, `required_supersample` and `assert_integration_stable` take an `IntegrationBounds` (durations, stage counts, `R_eff_max` and any `extra_rates` outside the durations) in place of `(dur, n_E, n_I; R_eff_max)`.

### Removed

- AlgebraicEpiMech: the `population_transitions` keyword of `create_model`; the built-in movement, birth and death kinds cover it, and `type_system(typing, extras...)` stays for Petri-level experiments.
- ConfigurableEpi: `AggregatedSignalSpec`'s positional inner constructor.
- ConfigurableEpi: `observation_gaussian_moments` and `forecast_states`, the analytic UKF forecast.
- ConfigurableEpi: `AugmentedEnsembleKalmanFilter`; use LowLevelParticleFilters' `EnsembleKalmanFilter{true, true}`.
- ConfigurableEpi: `RunConfig`, `RunIO`, `InputConfig`, `CountInput`, `PercentInput`, `validate_run_config` and `submodel_name`.
  Use `validate_inference_config` for the inference settings; run settings (data paths, input scale, burn-in, origin mode, schedule) belong to the run script.

## v0.2.0

### Added

- ConfigurableEpi: `reindex_to_grid` builds a regular date grid with `missing` slots for absent reports.

### Changed

- ConfigurableEpi: day-of-week estimation accepts a complete daily grid with missing counts, and rebuilds the grid from a sparse plug-in history.

## v0.1.0

### Added

- AlgebraicEpiMech: compartmental, multistrain, immune-history and stratified epidemic models composed as typed Petri nets, observation chains, and a flat mass-action vector field.
- ConfigurableEpi: state filters (UKF, particle filter, EnKF) and hyperparameter learners (optimisation, Liu-West, EKP) for fitting and forecasting those models.
- AlgebraicEpiModels: a wrapper package that re-exports both.
- AlgebraicEpiMech: `create_model(...; population_transitions)` extends the type system so separately created models can share it.
