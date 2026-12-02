
# ConfigurableEpi API {#ConfigurableEpi-API}

Reference for the exported API of `ConfigurableEpi`, generated from docstrings and grouped by layer.

<a id='ConfigurableEpi.ConfigurableEpi'></a>
<a id='ConfigurableEpi.ConfigurableEpi-1'></a>
**`ConfigurableEpi.ConfigurableEpi`** &mdash; *Module*.

```julia
ConfigurableEpi
```

Configurable compartmental forecasting on AlgebraicEpiMech Petri nets. Three layers:

- `model/`: everything that defines a model — the TOML-backed options and [`InferenceConfig`](configurableepi.md#ConfigurableEpi.InferenceConfig), priors, latent processes, the state layout, vector fields, the observation model, seasonality, ascertainment, weekday effects, initialisation — grouped into an [`EpiModel`](configurableepi.md#ConfigurableEpi.EpiModel).
- `inference/`: the engines built by [`build_inference`](configurableepi.md#ConfigurableEpi.build_inference-Tuple{StateFilter, HyperMethod, EpiModel}) and driven by [`fit_forecast!`](configurableepi.md#ConfigurableEpi.fit_forecast!): UKF + Optimise, PF + Liu-West, EnKF + EKP, and the experimental PF + split mixture.
- `output/`: forecast rolls, quantiles, backtest tables, routine sample output and data linkage.


## Configuration {#Configuration}

<a id='ConfigurableEpi.DEFAULT_JITTER_FLOOR_FRACTION'></a>
<a id='ConfigurableEpi.DEFAULT_JITTER_FLOOR_FRACTION-1'></a>
**`ConfigurableEpi.DEFAULT_JITTER_FLOOR_FRACTION`** &mdash; *Constant*.

```julia
DEFAULT_JITTER_FLOOR_FRACTION
```

Minimum Liu-West jitter variance per parameter as a fraction of the prior's unconstrained variance, so a collapsed cloud can re-expand rather than freeze.

<a id='ConfigurableEpi.HyperMethodConfig'></a>
<a id='ConfigurableEpi.HyperMethodConfig-1'></a>
**`ConfigurableEpi.HyperMethodConfig`** &mdash; *Type*.

The concrete hyperparameter options, for `@option` fields.

<a id='ConfigurableEpi.InitialisationConfig'></a>
<a id='ConfigurableEpi.InitialisationConfig-1'></a>
**`ConfigurableEpi.InitialisationConfig`** &mdash; *Type*.

The concrete initialisation strategies, for `@option` fields.

<a id='ConfigurableEpi.ReportingModeConfig'></a>
<a id='ConfigurableEpi.ReportingModeConfig-1'></a>
**`ConfigurableEpi.ReportingModeConfig`** &mdash; *Type*.

The concrete reporting modes, for `@option` fields.

<a id='ConfigurableEpi.SplitRate'></a>
<a id='ConfigurableEpi.SplitRate-1'></a>
**`ConfigurableEpi.SplitRate`** &mdash; *Type*.

The learning rates a [`SplitMixture`](configurableepi.md#ConfigurableEpi.SplitMixture) accepts.

<a id='ConfigurableEpi.SplitReference'></a>
<a id='ConfigurableEpi.SplitReference-1'></a>
**`ConfigurableEpi.SplitReference`** &mdash; *Type*.

The references a [`SplitMixture`](configurableepi.md#ConfigurableEpi.SplitMixture) accepts.

<a id='ConfigurableEpi.StateFilterConfig'></a>
<a id='ConfigurableEpi.StateFilterConfig-1'></a>
**`ConfigurableEpi.StateFilterConfig`** &mdash; *Type*.

The concrete filter options, for `@option` fields: Configurations.jl parses an aliased block into a `Union`.

<a id='ConfigurableEpi.CorrectedObservations'></a>
<a id='ConfigurableEpi.CorrectedObservations-1'></a>
**`ConfigurableEpi.CorrectedObservations`** &mdash; *Type*.

```julia
CorrectedObservations()                               # [observation.corrected]
ThinnedObservations()                                 # [observation.thinned]
```

`corrected` fits a nowcast-adjusted count against the model's expected count; `thinned` fits the raw count against the expected count times that day's reporting fraction.

<a id='ConfigurableEpi.Durations'></a>
<a id='ConfigurableEpi.Durations-1'></a>
**`ConfigurableEpi.Durations`** &mdash; *Type*.

```julia
Durations(; latent = 2.0, infectious = 1.5, immunity = 180.0, obs_progression = 6.6)
```

Mean durations in days. Erlang stage rates are `n_stages / mean`. Because observation is attached to the infection event, the reporting delay is the observation chain alone: `(n_obs_stages - 1) * obs_progression` (the terminal stage is the reset accumulator).

<a id='ConfigurableEpi.EKP'></a>
<a id='ConfigurableEpi.EKP-1'></a>
**`ConfigurableEpi.EKP`** &mdash; *Type*.

```julia
EKP(; n_ensemble, iterations, burnin_iterations, reopt_interval = 1, inflation = 0.0,
    window_length = nothing, warm_start = true, threads = false)   # [hyper.ekp]
```

Outer ensemble Kalman inversion of the static parameters, each candidate scored by a complete inner filter replay. `burnin_iterations` at the first origin, `iterations` when warm-starting from the previous ensemble. `threads` parallelises candidate replays (not together with `filter.enkf.threads`).

<a id='ConfigurableEpi.EnKF'></a>
<a id='ConfigurableEpi.EnKF-1'></a>
**`ConfigurableEpi.EnKF`** &mdash; *Type*.

```julia
EnKF(; n_ensemble, inflation = 1.0, threads = false)  # [filter.enkf]
```

Augmented ensemble Kalman filter. `inflation >= 1` multiplies the ensemble spread after each propagation; `threads` parallelises member propagation.

<a id='ConfigurableEpi.HyperMethod'></a>
<a id='ConfigurableEpi.HyperMethod-1'></a>
**`ConfigurableEpi.HyperMethod`** &mdash; *Type*.

Supertype of the hyperparameter-inference options, the `[hyper.<name>]` axis.

<a id='ConfigurableEpi.InferenceConfig'></a>
<a id='ConfigurableEpi.InferenceConfig-1'></a>
**`ConfigurableEpi.InferenceConfig`** &mdash; *Type*.

```julia
InferenceConfig(; filter, hyper, step_days, supersample = 2, integrator = "Rk4", n_ahead, n_draws = 2000,
                learn_params = String[], priors = Dict())
```

The settings of one inference run: the `[filter.<name>]` and `[hyper.<name>]` axes, the observation step, the integration substeps and SeeToDee integrator ([`integrator_type`](configurableepi.md#ConfigurableEpi.integrator_type-Tuple{AbstractString})), the forecast horizon and draw count, the parameters to learn and `[priors]` overriding a model's defaults per key. A run script embeds it as one field of its own run config.

<a id='ConfigurableEpi.InitialisationStrategy'></a>
<a id='ConfigurableEpi.InitialisationStrategy-1'></a>
**`ConfigurableEpi.InitialisationStrategy`** &mdash; *Type*.

Supertype of how the state at `t = 0` is seeded (see [`initial_seed`](configurableepi.md#ConfigurableEpi.initial_seed)).

<a id='ConfigurableEpi.LiuWest'></a>
<a id='ConfigurableEpi.LiuWest-1'></a>
**`ConfigurableEpi.LiuWest`** &mdash; *Type*.

```julia
LiuWest(; discount = 0.95, jitter_floor_fraction = DEFAULT_JITTER_FLOOR_FRACTION,
        forgetting_memory_days = Dict(), replay_on_revision = true)   # [hyper.liu_west]
```

Learn static hyperparameters online in the particle cloud by the Liu-West shrink-jitter kernel. `forgetting_memory_days` (parameter => days) adds Kulhavý forgetting toward the prior, merged over the model's own defaults. `replay_on_revision` marks whether revised, already-assimilated data should trigger a full replay; the package does not read it.

<a id='ConfigurableEpi.LiuWestReference'></a>
<a id='ConfigurableEpi.LiuWestReference-1'></a>
**`ConfigurableEpi.LiuWestReference`** &mdash; *Type*.

```julia
LiuWestReference(; n_particles = 3000, liu_west = LiuWest(), threads = false, inflation = 1.0,
                 prior_share = 1e-6)        # [hyper.split_mixture.reference.liu_west]
PriorReference()                            # [hyper.split_mixture.reference.prior]
```

What a [`SplitMixture`](configurableepi.md#ConfigurableEpi.SplitMixture)'s weights are shrunk towards. `liu_west` runs one particle filter of `n_particles` learning every static by `liu_west`, and uses its cloud on the slow static: a kernel density on the grid, stretched about its mean by `inflation`, with `prior_share` of the prior mixed in. `prior` is the slow static's prior.

<a id='ConfigurableEpi.MarginalCRPS'></a>
<a id='ConfigurableEpi.MarginalCRPS-1'></a>
**`ConfigurableEpi.MarginalCRPS`** &mdash; *Type*.

```julia
MarginalCRPS(; horizons = [7, 14, 21, 28], draws = 32, pairings = 4, signal = 1)
                                            # [hyper.split_mixture.score]
```

The forecast score of a [`SplitMixture`](configurableepi.md#ConfigurableEpi.SplitMixture): the mean over `horizons` (steps after a score origin) of each horizon's CRPS for observation `signal` on the `log(y + 1)` scale, from `draws` forecast paths per member and origin. The spread term pairs draw `k` with draw `k + s` for `s = 1:pairings`.

<a id='ConfigurableEpi.NoDayOfWeekConfig'></a>
<a id='ConfigurableEpi.NoDayOfWeekConfig-1'></a>
**`ConfigurableEpi.NoDayOfWeekConfig`** &mdash; *Type*.

```julia
NoDayOfWeekConfig()                                   # [day_of_week.none]
PluginDayOfWeekConfig(; window_days = 182, exclude_recent_days = 14, fit_policy = "per_origin")
LearnedDayOfWeekConfig()                              # [day_of_week.learned]
```

Weekday observation effect for daily counts: none, multipliers and per-weekday extra dispersion estimated from history (`fit_policy` is `per_origin` or `first_vintage`), or six zero-sum Helmert coordinates learned by Liu-West.

<a id='ConfigurableEpi.Optimise'></a>
<a id='ConfigurableEpi.Optimise-1'></a>
**`ConfigurableEpi.Optimise`** &mdash; *Type*.

```julia
Optimise(; reopt_interval = 1, maxiters = 50, maxiters_burnin = 300, window_length = nothing,
         warm_start = true)                          # [hyper.optimise]
```

Maximise the filter's marginal log-posterior over data replays every `reopt_interval` origins. `maxiters_burnin` caps every optimiser stage on the first (and any cold-started) optimisation, `maxiters` on warm-started ones. `window_length` scores only the most recent observations from a rolling filter checkpoint. `warm_start = false` restarts from the configured values each time.

<a id='ConfigurableEpi.PF'></a>
<a id='ConfigurableEpi.PF-1'></a>
**`ConfigurableEpi.PF`** &mdash; *Type*.

```julia
PF(; n_particles, threads = true)                    # [filter.pf]
```

Bootstrap particle filter. `threads` parallelises particle propagation; a seeded run reproduces exactly for a fixed thread count.

<a id='ConfigurableEpi.PeakAtStartInitialisation'></a>
<a id='ConfigurableEpi.PeakAtStartInitialisation-1'></a>
**`ConfigurableEpi.PeakAtStartInitialisation`** &mdash; *Type*.

```julia
PeakAtStartInitialisation()                           # [initialisation.peak_at_start]
PeakFromHistoryInitialisation()                       # [initialisation.peak_from_history]
```

`peak_at_start` assumes the fit starts at a prevalence peak, `S/N = 1 / (R0 χ(0))`. `peak_from_history` finds an observed peak in the history and carries its susceptible fraction to the start ([`peak_anchored_susceptible_fraction`](configurableepi.md#ConfigurableEpi.peak_anchored_susceptible_fraction-Tuple{Any, Durations, Integer, Any, Real, Real, Any, Real})), falling back to `1 / R0` without one.

<a id='ConfigurableEpi.PriorSpec'></a>
<a id='ConfigurableEpi.PriorSpec-1'></a>
**`ConfigurableEpi.PriorSpec`** &mdash; *Type*.

```julia
PriorSpec(; mean, std, constraint = "positive")
```

One parameter's prior as written in TOML; `constraint` is `positive`, `unit_interval` or `unconstrained`. [`build_prior`](configurableepi.md#ConfigurableEpi.build_prior-Tuple{Any, PriorSpec}) turns it into an EKP `ParameterDistribution`.

<a id='ConfigurableEpi.ReportingMode'></a>
<a id='ConfigurableEpi.ReportingMode-1'></a>
**`ConfigurableEpi.ReportingMode`** &mdash; *Type*.

Supertype of how a partially reported count enters the likelihood (see [`build_reporting_observation`](configurableepi.md#ConfigurableEpi.build_reporting_observation-Tuple{CorrectedObservations, Any, Any})).

<a id='ConfigurableEpi.SeasonalityConfig'></a>
<a id='ConfigurableEpi.SeasonalityConfig-1'></a>
**`ConfigurableEpi.SeasonalityConfig`** &mdash; *Type*.

```julia
SeasonalityConfig(; mode = "indoor_activity", kappa = 0.8, fallback = "us")
```

Transmission seasonality: `mode` is `indoor_activity` (empirical location curve scaled by `kappa ∈ [0, 1]`, the seasonally forced share of transmission), `cosine` (learned annual harmonic) or `none`. `fallback` (`us`, `none`, `error`) covers a location the climatology lacks.

<a id='ConfigurableEpi.SlowModeInitialisation'></a>
<a id='ConfigurableEpi.SlowModeInitialisation-1'></a>
**`ConfigurableEpi.SlowModeInitialisation`** &mdash; *Type*.

```julia
SlowModeInitialisation(; boundary_low = 0.3, boundary_high = 0.7,
                       historical_multiplier_logsd = log(2) / 1.645)  # [initialisation.slow_mode]
```

Reconstruct the susceptible fraction from the incidence observed before the fit starts. The susceptible fraction when that history begins is uniform on `[boundary_low, boundary_high]`, and the historical ascertainment is the initial one times a log-normal multiplier with log-sd `historical_multiplier_logsd` (by default within a factor of 2 with 90% probability).

<a id='ConfigurableEpi.SplitMixture'></a>
<a id='ConfigurableEpi.SplitMixture-1'></a>
**`ConfigurableEpi.SplitMixture`** &mdash; *Type*.

```julia
SplitMixture(; parameters, grid_points = 41, grid_span = 2.5, liu_west = LiuWest(),
             score_stride = 7, score_warmup = 28, threads = false, score = MarginalCRPS(),
             learning_rate = SpreadMatchedRate(), reference = LiuWestReference())
                                            # [hyper.split_mixture]
```

Experimental. A grid over one slow static, each grid value a particle filter learning the other statics by Liu-West, weighted by the mixture's forecast score; see the ConfigurableEpi docs page.

- `parameters`: the slow static, one name.
- `grid_points`, `grid_span`: grid size and half-width in prior standard deviations, in the unconstrained coordinate.
- `liu_west`: every member's learner for the other statics.
- `score_stride`, `score_warmup`: a score origin every `score_stride` slots from `score_warmup`.
- `threads`: members in parallel (not together with `filter.pf.threads`).
- `score`, `learning_rate`, `reference`: see [`MarginalCRPS`](configurableepi.md#ConfigurableEpi.MarginalCRPS), [`SplitRate`](configurableepi.md#ConfigurableEpi.SplitRate) and [`SplitReference`](configurableepi.md#ConfigurableEpi.SplitReference).

<a id='ConfigurableEpi.SpreadMatchedRate'></a>
<a id='ConfigurableEpi.SpreadMatchedRate-1'></a>
**`ConfigurableEpi.SpreadMatchedRate`** &mdash; *Type*.

```julia
SpreadMatchedRate(; multiplier = 1.0)       # [hyper.split_mixture.learning_rate.plugin]
FixedRate(; rate)                           # [hyper.split_mixture.learning_rate.fixed]
```

The learning rate of a [`SplitMixture`](configurableepi.md#ConfigurableEpi.SplitMixture), the multiplier on the mean score in the weight objective (zero returns the reference). `plugin` matches the rate to the score's own sampling information, times `multiplier`; `fixed` sets it.

<a id='ConfigurableEpi.StateFilter'></a>
<a id='ConfigurableEpi.StateFilter-1'></a>
**`ConfigurableEpi.StateFilter`** &mdash; *Type*.

Supertype of the state-filter options, the `[filter.<name>]` axis.

<a id='ConfigurableEpi.UKF'></a>
<a id='ConfigurableEpi.UKF-1'></a>
**`ConfigurableEpi.UKF`** &mdash; *Type*.

```julia
UKF(; obs_jitter = 1.0)                               # [filter.ukf]
```

Unscented Kalman filter. `obs_jitter` scales the accumulator process-noise whisker that keeps the smoother covariance full-rank.

<a id='ConfigurableEpi.build_prior-Tuple{Any, PriorSpec}'></a>
<a id='ConfigurableEpi.build_prior-Tuple{Any, PriorSpec}-1'></a>
**`ConfigurableEpi.build_prior`** &mdash; *Method*.

```julia
build_prior(name, spec::PriorSpec) -> ParameterDistribution
```

Build one scalar EKP prior from its TOML-backed specification.

<a id='ConfigurableEpi.build_priors-Tuple{Any}'></a>
<a id='ConfigurableEpi.build_priors-Tuple{Any}-1'></a>
**`ConfigurableEpi.build_priors`** &mdash; *Method*.

```julia
build_priors(specs) -> NamedTuple
```

`name => PriorSpec` pairs to a `name => ParameterDistribution` NamedTuple.

<a id='ConfigurableEpi.integrator_type-Tuple{AbstractString}'></a>
<a id='ConfigurableEpi.integrator_type-Tuple{AbstractString}-1'></a>
**`ConfigurableEpi.integrator_type`** &mdash; *Method*.

```julia
integrator_type(name) -> Type{<:AbstractIntegrator}
```

The SeeToDee integrator called `name`, such as `"Rk4"` or `"Heun"`.

<a id='ConfigurableEpi.load_prior_specs-Tuple{Any}'></a>
<a id='ConfigurableEpi.load_prior_specs-Tuple{Any}-1'></a>
**`ConfigurableEpi.load_prior_specs`** &mdash; *Method*.

```julia
load_prior_specs(path) -> Dict{String, PriorSpec}
load_priors(path) -> NamedTuple
```

Read a flat priors TOML (one `[name]` table per parameter).

<a id='ConfigurableEpi.normalise_config_dict-Tuple{AbstractDict}'></a>
<a id='ConfigurableEpi.normalise_config_dict-Tuple{AbstractDict}-1'></a>
**`ConfigurableEpi.normalise_config_dict`** &mdash; *Method*.

```julia
normalise_config_dict(dict) -> Dict{String, Any}
```

`dict` with string keys at every level, so an option table built in Julia (symbol keys, possibly empty) parses with `from_dict`.

<a id='ConfigurableEpi.option_alias-Tuple{Any}'></a>
<a id='ConfigurableEpi.option_alias-Tuple{Any}-1'></a>
**`ConfigurableEpi.option_alias`** &mdash; *Method*.

```julia
option_alias(x) -> String
```

The TOML alias of an `@option` value, e.g. `option_alias(UKF()) == "ukf"`.

<a id='ConfigurableEpi.prior_R_eff_bound-Tuple{AbstractDict{String, PriorSpec}}'></a>
<a id='ConfigurableEpi.prior_R_eff_bound-Tuple{AbstractDict{String, PriorSpec}}-1'></a>
**`ConfigurableEpi.prior_R_eff_bound`** &mdash; *Method*.

```julia
prior_R_eff_bound(priors; chi_max = 1.55, probability = 0.95) -> Float64
```

Conservative bound on `R_eff = R0_baseline * Rt * chi * S/N` from marginal prior quantiles (`S/N <= 1`; a missing prior contributes 1). Pass `chi_max = seasonal_forcing_upper_bound(...)`.

<a id='ConfigurableEpi.prior_upper-Tuple{PriorSpec}'></a>
<a id='ConfigurableEpi.prior_upper-Tuple{PriorSpec}-1'></a>
**`ConfigurableEpi.prior_upper`** &mdash; *Method*.

```julia
prior_upper(spec::PriorSpec; probability = 0.99) -> Float64
```

Upper quantile of a prior on its constrained scale (moment-matched lognormal for `positive`).

<a id='ConfigurableEpi.resolve_prior_specs-Tuple{InferenceConfig, Any}'></a>
<a id='ConfigurableEpi.resolve_prior_specs-Tuple{InferenceConfig, Any}-1'></a>
**`ConfigurableEpi.resolve_prior_specs`** &mdash; *Method*.

```julia
resolve_prior_specs(cfg::InferenceConfig, default_priors) -> Dict{String, PriorSpec}
resolve_priors(cfg::InferenceConfig, default_priors) -> NamedTuple
```

A model's `default_priors()` with the config's `[priors]` merged over them per key, as specs or as built distributions.

<a id='ConfigurableEpi.validate_inference_config-Tuple{InferenceConfig}'></a>
<a id='ConfigurableEpi.validate_inference_config-Tuple{InferenceConfig}-1'></a>
**`ConfigurableEpi.validate_inference_config`** &mdash; *Method*.

```julia
validate_inference_config(cfg::InferenceConfig) -> cfg
```

Check what the schema cannot: a positive whole number of `step_days`, positive counts and the options of both axes.

<a id='ConfigurableEpi.validate_initialisation-Tuple{SlowModeInitialisation}'></a>
<a id='ConfigurableEpi.validate_initialisation-Tuple{SlowModeInitialisation}-1'></a>
**`ConfigurableEpi.validate_initialisation`** &mdash; *Method*.

```julia
validate_initialisation(strategy) -> strategy
```

Check what the schema cannot: a slow-mode boundary interval inside `[0, 1]` and a finite, non-negative multiplier log-sd.


## Model {#Model}

<a id='ConfigurableEpi.ParameterPriorBundle'></a>
<a id='ConfigurableEpi.ParameterPriorBundle-1'></a>
**`ConfigurableEpi.ParameterPriorBundle`** &mdash; *Type*.

```julia
ParameterPriorBundle(priors::NamedTuple; joint = Independent())
ParameterPriorBundle(priors::ParameterDistribution...)
```

Ordered scalar priors combined into one EKP distribution, coupled by `joint` ([`PriorCoupling`](configurableepi.md#ConfigurableEpi.PriorCoupling)). [`constrained_values`](configurableepi.md#ConfigurableEpi.constrained_values-Tuple{ParameterPriorBundle, AbstractVector}), [`unconstrained_values`](configurableepi.md#ConfigurableEpi.unconstrained_values-Tuple{ParameterPriorBundle, NamedTuple}) and [`prior_logpdf`](configurableepi.md#ConfigurableEpi.prior_logpdf-Tuple{ParameterPriorBundle, AbstractVector}) map between the optimiser's unconstrained vector and constrained `NamedTuple`s. NamedTuple keys must equal the prior names.

<a id='ConfigurableEpi.PriorCoupling'></a>
<a id='ConfigurableEpi.PriorCoupling-1'></a>
**`ConfigurableEpi.PriorCoupling`** &mdash; *Type*.

```julia
PriorCoupling
Independent()
```

How a [`ParameterPriorBundle`](configurableepi.md#ConfigurableEpi.ParameterPriorBundle) combines its scalar priors. `Independent()` takes their product; a coupling such as [`RtNBVariancePrior`](configurableepi.md#ConfigurableEpi.RtNBVariancePrior) replaces the scalar densities of the parameters it names with a joint one.

<a id='ConfigurableEpi.constrained_values-Tuple{ParameterPriorBundle, AbstractVector}'></a>
<a id='ConfigurableEpi.constrained_values-Tuple{ParameterPriorBundle, AbstractVector}-1'></a>
**`ConfigurableEpi.constrained_values`** &mdash; *Method*.

```julia
constrained_values(bundle, unconstrained) -> NamedTuple
```

Transform an unconstrained optimiser vector to named values on their model scales.

<a id='ConfigurableEpi.prior_logpdf-Tuple{ParameterPriorBundle, AbstractVector}'></a>
<a id='ConfigurableEpi.prior_logpdf-Tuple{ParameterPriorBundle, AbstractVector}-1'></a>
**`ConfigurableEpi.prior_logpdf`** &mdash; *Method*.

```julia
prior_logpdf(bundle, unconstrained) -> Real
```

Evaluate the combined prior density in the optimiser's unconstrained coordinates.

<a id='ConfigurableEpi.prior_moments-Tuple{ParameterPriorBundle}'></a>
<a id='ConfigurableEpi.prior_moments-Tuple{ParameterPriorBundle}-1'></a>
**`ConfigurableEpi.prior_moments`** &mdash; *Method*.

```julia
prior_moments(bundle) -> (mean, covariance)
```

Mean and covariance of the bundle's prior in the optimiser's unconstrained coordinates.

<a id='ConfigurableEpi.prior_name-Tuple{ParameterDistribution}'></a>
<a id='ConfigurableEpi.prior_name-Tuple{ParameterDistribution}-1'></a>
**`ConfigurableEpi.prior_name`** &mdash; *Method*.

```julia
prior_name(prior::ParameterDistribution) -> Symbol
```

Name of a scalar EKP prior. Errors on a combined (multi-name) distribution.

<a id='ConfigurableEpi.prior_unconstrained_mean-Tuple{Any}'></a>
<a id='ConfigurableEpi.prior_unconstrained_mean-Tuple{Any}-1'></a>
**`ConfigurableEpi.prior_unconstrained_mean`** &mdash; *Method*.

```julia
prior_unconstrained_mean(prior) -> Float64
prior_unconstrained_variance(prior) -> Float64
```

Mean and variance of a scalar prior in its unconstrained coordinate, the chart that learned hyperparameters and latent coefficients are stored in.

<a id='ConfigurableEpi.sample_prior-Tuple{Random.AbstractRNG, ParameterPriorBundle}'></a>
<a id='ConfigurableEpi.sample_prior-Tuple{Random.AbstractRNG, ParameterPriorBundle}-1'></a>
**`ConfigurableEpi.sample_prior`** &mdash; *Method*.

```julia
sample_prior(rng, bundle) -> Vector
```

A draw from the bundle's prior in the optimiser's unconstrained coordinates.

<a id='ConfigurableEpi.unconstrained_gaussian-Tuple{Any, Real, Real}'></a>
<a id='ConfigurableEpi.unconstrained_gaussian-Tuple{Any, Real, Real}-1'></a>
**`ConfigurableEpi.unconstrained_gaussian`** &mdash; *Method*.

```julia
unconstrained_gaussian(name, mean, sd)
positive_gaussian(name, mean, sd)
unit_interval_gaussian(name, mean, sd)
```

Scalar EKP `constrained_gaussian` priors on `(-Inf, Inf)`, `(0, Inf)` and `(0, 1)`.

<a id='ConfigurableEpi.unconstrained_values-Tuple{ParameterPriorBundle, NamedTuple}'></a>
<a id='ConfigurableEpi.unconstrained_values-Tuple{ParameterPriorBundle, NamedTuple}-1'></a>
**`ConfigurableEpi.unconstrained_values`** &mdash; *Method*.

```julia
unconstrained_values(bundle, constrained) -> Vector
```

Transform named model-scale parameter values to the optimiser's unconstrained coordinates.

<a id='ConfigurableEpi.RtNBVariancePrior'></a>
<a id='ConfigurableEpi.RtNBVariancePrior-1'></a>
**`ConfigurableEpi.RtNBVariancePrior`** &mdash; *Type*.

```julia
RtNBVariancePrior(; transmission_weight, window_days = 30, log_sd_mean = log(0.2),
                  log_sd_std = log(2) / 1.6448536269514722, logit_rt_mean = log(9),
                  logit_rt_std = 1, rt_scale = :Rt_sigma_stat, dispersion = :phi)
```

A [`PriorCoupling`](configurableepi.md#ConfigurableEpi.PriorCoupling) with independent normal priors on `log(sqrt(T))` and `logit(f)`, where `T = transmission_weight * rt_scale^2 + 1/dispersion` is a local relative variance and `f = transmission_weight * rt_scale^2 / T` the share of it from transmission. `rt_scale` and `dispersion` name the learned Rt scale and negative-binomial dispersion, whose scalar priors it replaces; their constraints must be logs.

`transmission_weight` is the conditional response variance at the horizon of interest per unit squared Rt scale, and the dispersion adds the relative variance of the negative binomial's gamma multiplier. `T` is a proxy: it leaves out Poisson variation and ascertainment drift.

<a id='ConfigurableEpi.StateLayout'></a>
<a id='ConfigurableEpi.StateLayout-1'></a>
**`ConfigurableEpi.StateLayout`** &mdash; *Type*.

```julia
StateLayout{N, M, L, S}
```

Layout of the state vector `[core compartments (N); observation states (M); latent coefficients (L)]` observed through `S` signals. `accumulator_indices` are the absolute slots of the reset accumulators, one per signal.

```julia
StateLayout(core_names, obs_names, latent_names; signal_names = (:y,), accumulator_indices = nothing)
StateLayout(petri_net, driver_specs; signal_names = nothing, observation_prefixes = (:O,))
```

Without `accumulator_indices` the observation states are split evenly over the signals and each signal's last state is its accumulator. The second form reads the observation chains of a net built with `AlgebraicEpiMech.attach_observation`, one chain namespace per entry of `observation_prefixes`: a net can carry several chains on one event under distinct prefixes (an incidence chain and a shedding chain, say), listed prefix by prefix. Only drivers with [`carries_state`](configurableepi.md#ConfigurableEpi.carries_state-Tuple{ParamSpec}) claim latent slots.

<a id='ConfigurableEpi.extract_latent-Union{Tuple{L}, Tuple{M}, Tuple{N}, Tuple{AbstractVector, StateLayout{N, M, L}}} where {N, M, L}'></a>
<a id='ConfigurableEpi.extract_latent-Union{Tuple{L}, Tuple{M}, Tuple{N}, Tuple{AbstractVector, StateLayout{N, M, L}}} where {N, M, L}-1'></a>
**`ConfigurableEpi.extract_latent`** &mdash; *Method*.

```julia
extract_latent(state, layout) -> NamedTuple
```

The latent slots of `state` as a NamedTuple of unconstrained values.

<a id='ConfigurableEpi.AR1ParamSpec'></a>
<a id='ConfigurableEpi.AR1ParamSpec-1'></a>
**`ConfigurableEpi.AR1ParamSpec`** &mdash; *Type*.

```julia
AR1ParamSpec(name; init, mu, tau, sigma)
```

Mean-reverting Ornstein–Uhlenbeck latent in the unconstrained chart of `init` (its initial prior, which also fixes the constraint): `u' | u ~ Normal(m + rho (u - m), sigma^2 (1 - rho^2))` with `rho = exp(-dt / tau)`. `mu` is the constrained stationary mean, `tau` the correlation time in days and `sigma` the stationary sd; each may be a `Real`, a `ParameterDistribution` (learned under its own name) or a `ParamSpec`.

<a id='ConfigurableEpi.ArrivalProcess'></a>
<a id='ConfigurableEpi.ArrivalProcess-1'></a>
**`ConfigurableEpi.ArrivalProcess`** &mdash; *Type*.

```julia
ArrivalProcess(name; rate, mark, transition!)
```

A marked point process on the compartments (particle filter only). On each stochastic step it fires with probability `1 - exp(-rate * dt)`, where `rate` is a constant or `(x_model, latent, hyper, t) -> λ`; on firing it draws `mark(hyper, rng) -> NamedTuple` and applies `transition!(x_model, mark, hyper)` in place. It carries no state: the compartments record that it fired, so a single-shot arrival is a rate that reads the compartment its own jump seeds.

<a id='ConfigurableEpi.FixedParam'></a>
<a id='ConfigurableEpi.FixedParam-1'></a>
**`ConfigurableEpi.FixedParam`** &mdash; *Type*.

```julia
FixedParam(name, value)
HyperParam(prior)
DerivedParam(name, formula)
```

How a process parameter is resolved from the merged `(hyperparams, constrained latents)` NamedTuple: a constant, a lookup under the prior's name, or `formula(params)`.

<a id='ConfigurableEpi.IntegratedParamSpec'></a>
<a id='ConfigurableEpi.IntegratedParamSpec-1'></a>
**`ConfigurableEpi.IntegratedParamSpec`** &mdash; *Type*.

```julia
IntegratedParamSpec(name; init, rate, per_days = 1.0)
```

Noise-free latent whose unconstrained coordinate advances by `rate_value * dt / per_days`, where `rate_value` is the constrained value of the latent or hyperparameter named `rate` at the start of the step (explicit Euler). With a random-walk `rate` the pair is an integrated Brownian motion. A negative `per_days` integrates with the opposite sign.

<a id='ConfigurableEpi.RWParamSpec'></a>
<a id='ConfigurableEpi.RWParamSpec-1'></a>
**`ConfigurableEpi.RWParamSpec`** &mdash; *Type*.

```julia
RWParamSpec(name; init, sigma_rate)
```

Driftless random walk in the unconstrained chart; a step of `dt` days has sd `sigma_rate * sqrt(dt)`.

<a id='ConfigurableEpi.StochasticUpdate'></a>
<a id='ConfigurableEpi.StochasticUpdate-1'></a>
**`ConfigurableEpi.StochasticUpdate`** &mdash; *Type*.

```julia
StochasticUpdate{L}
```

The model's per-step stochastic driver over `L` coefficient latents, from [`build_stochastic_update`](configurableepi.md#ConfigurableEpi.build_stochastic_update-Union{Tuple{SP}, Tuple{L}, Tuple{M}, Tuple{N}, Tuple{StateLayout{N, M, L}, Tuple}} where {N, M, L, SP}):

- `advance(x, hyper, w, rng, t, dt)`: the pre-flow state after advancing each coefficient from unit noise `w[1:L]` and firing each jump driver on `rng` (`rng === nothing` skips jumps).
- `extract(x)`: the coefficients' constrained values as a NamedTuple.
- `extract_params(x, hyper)`: `merge(hyper, extract(x))`.
- `to_unconstrained(constrained::NamedTuple)`: the coefficients as an unconstrained `SVector{L}`.
- `coefficients`: the `L` state-carrying driver specs in layout order.

<a id='ConfigurableEpi.advance_arrival!-Tuple{ArrivalProcess, Vararg{Any, 6}}'></a>
<a id='ConfigurableEpi.advance_arrival!-Tuple{ArrivalProcess, Vararg{Any, 6}}-1'></a>
**`ConfigurableEpi.advance_arrival!`** &mdash; *Method*.

```julia
advance_arrival!(process, x_model, latent, hyper, dt, t, rng) -> x_model
```

Fire one jump driver in place with probability `step_arrival_probability(rate, dt)`.

<a id='ConfigurableEpi.assert_gaussian_filter_compatible-Tuple{ParamSpec}'></a>
<a id='ConfigurableEpi.assert_gaussian_filter_compatible-Tuple{ParamSpec}-1'></a>
**`ConfigurableEpi.assert_gaussian_filter_compatible`** &mdash; *Method*.

```julia
assert_gaussian_filter_compatible(specs)
```

Throw if any driver is particle-only.

<a id='ConfigurableEpi.beta_mark-Tuple{}'></a>
<a id='ConfigurableEpi.beta_mark-Tuple{}-1'></a>
**`ConfigurableEpi.beta_mark`** &mdash; *Method*.

```julia
beta_mark(; mean_key = :mark_mean, concentration = 1.0, out_key = :mark)
```

Mark sampler `(hyper, rng) -> (; out_key => Beta(μν, (1 - μ)ν))` with mean `μ = hyper[mean_key]`.

<a id='ConfigurableEpi.build_stochastic_update-Union{Tuple{SP}, Tuple{L}, Tuple{M}, Tuple{N}, Tuple{StateLayout{N, M, L}, Tuple}} where {N, M, L, SP}'></a>
<a id='ConfigurableEpi.build_stochastic_update-Union{Tuple{SP}, Tuple{L}, Tuple{M}, Tuple{N}, Tuple{StateLayout{N, M, L}, Tuple}} where {N, M, L, SP}-1'></a>
**`ConfigurableEpi.build_stochastic_update`** &mdash; *Method*.

```julia
build_stochastic_update(layout, driver_specs; state_params = Returns((;))) -> StochasticUpdate
```

Split `driver_specs` into state-carrying coefficient drivers (which must match `layout.latent_names` in order) and stateless jump drivers, and build the step driver. Jumps read the pre-step coefficients; the flow then runs on the advanced ones.

`state_params(x, hyper, t) -> NamedTuple` adds values computed from the pre-step state to the parameters each coefficient's process reads, so a `DerivedParam` noise scale, mean or correlation time can depend on the compartments.

<a id='ConfigurableEpi.carries_state-Tuple{ParamSpec}'></a>
<a id='ConfigurableEpi.carries_state-Tuple{ParamSpec}-1'></a>
**`ConfigurableEpi.carries_state`** &mdash; *Method*.

```julia
carries_state(spec) -> Bool
supports_gaussian_filter(spec) -> Bool
```

Whether a driver claims latent slots in the [`StateLayout`](configurableepi.md#ConfigurableEpi.StateLayout), and whether a Gaussian (UKF) filter can propagate it. Both hold for the coefficient processes and fail for [`ArrivalProcess`](configurableepi.md#ConfigurableEpi.ArrivalProcess), whose fired/not-fired mixture no single Gaussian represents.

<a id='ConfigurableEpi.ou_step-Tuple{Real, Real}'></a>
<a id='ConfigurableEpi.ou_step-Tuple{Real, Real}-1'></a>
**`ConfigurableEpi.ou_step`** &mdash; *Method*.

```julia
ou_step(tau, dt) -> (rho, innovation_factor)
```

Exact one-step OU transition, `rho = exp(-dt / tau)` and `sqrt(1 - rho^2)`, via `expm1` so a very long `tau` does not cancel to zero.

<a id='ConfigurableEpi.pool_redistribute!-NTuple{4, Any}'></a>
<a id='ConfigurableEpi.pool_redistribute!-NTuple{4, Any}-1'></a>
**`ConfigurableEpi.pool_redistribute!`** &mdash; *Method*.

```julia
pool_redistribute!(x_model, sources, targets, weights) -> x_model
```

Pool the mass in `sources`, empty them, then add `weights[k] * pool` to `targets[k]` (weights should sum to 1). Sources and targets may overlap; the pool is read before anything is written.

<a id='ConfigurableEpi.pro_rata_move!-NTuple{4, Any}'></a>
<a id='ConfigurableEpi.pro_rata_move!-NTuple{4, Any}-1'></a>
**`ConfigurableEpi.pro_rata_move!`** &mdash; *Method*.

```julia
pro_rata_move!(x_model, sources, targets, amount) -> x_model
```

Move up to `amount` individuals out of `sources[k]` into `targets[k]`, split pro rata by each source's occupancy and capped at what is available. `sources` and `targets` must be disjoint.

<a id='ConfigurableEpi.seed_transition-Tuple{Any, Symbol, Symbol}'></a>
<a id='ConfigurableEpi.seed_transition-Tuple{Any, Symbol, Symbol}-1'></a>
**`ConfigurableEpi.seed_transition`** &mdash; *Method*.

```julia
seed_transition(model_names, from, into; size_key) -> transition!
```

Move `mark[size_key]` individuals from compartment `from` into `into`, capped at what `from` holds.

<a id='ConfigurableEpi.step_arrival_probability-Tuple{Real, Real}'></a>
<a id='ConfigurableEpi.step_arrival_probability-Tuple{Real, Real}-1'></a>
**`ConfigurableEpi.step_arrival_probability`** &mdash; *Method*.

```julia
step_arrival_probability(rate, dt) -> Float64
```

`1 - exp(-rate * dt)` for a constant hazard `rate >= 0` over a step `dt > 0`.

<a id='ConfigurableEpi.update_single'></a>
<a id='ConfigurableEpi.update_single-1'></a>
**`ConfigurableEpi.update_single`** &mdash; *Function*.

```julia
update_single(spec, old_unc, w, params, dt[, constraint])
```

Advance one latent's unconstrained coordinate over `dt` days given unit noise `w`. `params` merges the hyperparameters with every latent's constrained value at the start of the step; `constraint` is `spec.init`'s pre-resolved `ScalarConstraint`.

<a id='ConfigurableEpi.STATE_FLOOR'></a>
<a id='ConfigurableEpi.STATE_FLOOR-1'></a>
**`ConfigurableEpi.STATE_FLOOR`** &mdash; *Constant*.

The floor every ODE state is held at before and after a step of [`build_full_dynamics`](configurableepi.md#ConfigurableEpi.build_full_dynamics-Union{Tuple{S}, Tuple{L}, Tuple{M}, Tuple{N}, Tuple{Any, StochasticUpdate{L}, StateLayout{N, M, L, S}}} where {N, M, L, S}).

<a id='ConfigurableEpi.build_R1-Tuple{StateLayout}'></a>
<a id='ConfigurableEpi.build_R1-Tuple{StateLayout}-1'></a>
**`ConfigurableEpi.build_R1`** &mdash; *Method*.

```julia
build_R1(layout) -> Diagonal
```

Identity process-noise covariance sized `n_latent + n_accumulators`; every noise magnitude is applied inside [`build_full_dynamics`](configurableepi.md#ConfigurableEpi.build_full_dynamics-Union{Tuple{S}, Tuple{L}, Tuple{M}, Tuple{N}, Tuple{Any, StochasticUpdate{L}, StateLayout{N, M, L, S}}} where {N, M, L, S}).

<a id='ConfigurableEpi.build_full_dynamics-Union{Tuple{S}, Tuple{L}, Tuple{M}, Tuple{N}, Tuple{Any, StochasticUpdate{L}, StateLayout{N, M, L, S}}} where {N, M, L, S}'></a>
<a id='ConfigurableEpi.build_full_dynamics-Union{Tuple{S}, Tuple{L}, Tuple{M}, Tuple{N}, Tuple{Any, StochasticUpdate{L}, StateLayout{N, M, L, S}}} where {N, M, L, S}-1'></a>
**`ConfigurableEpi.build_full_dynamics`** &mdash; *Method*.

```julia
build_full_dynamics(petri_vf!, stochastic, layout; dt = 1.0, supersample = 2, integrator = Rk4,
                    obs_jitter = 1.0) -> dynamics(x, u, p, t, w[, rng])
```

One filter step of the augmented state: apply the stochastic driver (coefficient noise from `w[1:L]`, jumps on `rng`), zero the reset accumulators, integrate the flow over `dt` with `integrator(f, dt; supersample)`, a SeeToDee explicit integrator, then add the accumulator whisker `obs_jitter * w[L+1:end]`. `w` has `size(build_R1(layout), 1)` entries.

<a id='ConfigurableEpi.build_petri_vf-Tuple{Any, Any}'></a>
<a id='ConfigurableEpi.build_petri_vf-Tuple{Any, Any}-1'></a>
**`ConfigurableEpi.build_petri_vf`** &mdash; *Method*.

```julia
build_petri_vf(pn, rates; defaults = (;), rate_class) -> petri_vf!(du, u, (hyperparams, latent), t)
```

In-place mass-action vector field of `pn` whose rates are `merge(defaults, rates(latent, hyperparams, t))`: `defaults` holds the fixed rates and the rate function returns only the dynamic ones. Rates are keyed by the rate keys of `rate_class`, by default the flattened transition names; further keywords go to `AlgebraicEpiMech.kinetic_structure`.

<a id='ConfigurableEpi.build_unified_vf-Union{Tuple{M}, Tuple{N}, Tuple{Any, StateLayout{N, M}}} where {N, M}'></a>
<a id='ConfigurableEpi.build_unified_vf-Union{Tuple{M}, Tuple{N}, Tuple{Any, StateLayout{N, M}}} where {N, M}-1'></a>
**`ConfigurableEpi.build_unified_vf`** &mdash; *Method*.

```julia
build_unified_vf(petri_vf!, layout) -> (x, u, p, t) -> dx
```

Out-of-place form of the Petri vector field for a SeeToDee integrator, naming the ODE slots of `x`.

<a id='ConfigurableEpi.make_lvector_constructor-Union{Tuple{NTuple{N, Symbol}}, Tuple{N}} where N'></a>
<a id='ConfigurableEpi.make_lvector_constructor-Union{Tuple{NTuple{N, Symbol}}, Tuple{N}} where N-1'></a>
**`ConfigurableEpi.make_lvector_constructor`** &mdash; *Method*.

```julia
make_lvector_constructor(names) -> x -> LArray{names}(collect(x))
```

<a id='ConfigurableEpi.LinearScale'></a>
<a id='ConfigurableEpi.LinearScale-1'></a>
**`ConfigurableEpi.LinearScale`** &mdash; *Type*.

```julia
LinearScale(latent::Symbol, inner; link = identity)
```

Mean modifier `link(latent[name]) * inner(latent, hyper, t)`: linear in the linked, constrained value of the named latent. `inner` is a `Real` or a `(latent, hyper, t)` function that must not read `latent[name]`.

<a id='ConfigurableEpi.LogNormalNoise'></a>
<a id='ConfigurableEpi.LogNormalNoise-1'></a>
**`ConfigurableEpi.LogNormalNoise`** &mdash; *Type*.

```julia
LogNormalNoise(sigma)
```

Multiplicative noise `y = μ exp(σ v)`.

<a id='ConfigurableEpi.NegBinomialNoise'></a>
<a id='ConfigurableEpi.NegBinomialNoise-1'></a>
**`ConfigurableEpi.NegBinomialNoise`** &mdash; *Type*.

```julia
NegBinomialNoise(; phi, sigma_mult = 0.0)
```

Count noise with `Var(y) = μ + μ²/φ + (σμ)²`. The UKF uses the Gaussian approximation with one unit-normal term. A simulated draw is `NegativeBinomial(φ, φ/(φ+μ'))` about the mean perturbed by a mean-one log-normal, `μ' = μ exp(sz − s²/2)`, with `s² = log(1 + σ²φ/(φ+1))` so that the draw has exactly that variance. The mixture has no closed-form density, so the particle filter refuses `σ ≠ 0`. Each parameter is a `Real` or a function `(latent, hyper, t) -> Real`.

<a id='ConfigurableEpi.ObservationSpec'></a>
<a id='ConfigurableEpi.ObservationSpec-1'></a>
**`ConfigurableEpi.ObservationSpec`** &mdash; *Type*.

```julia
ObservationSpec{R <: RawMean}
```

One observation: its mean is `raw * mean_modifier + baseline`, where `raw` is read from the state as the [`RawMean`](configurableepi.md#ConfigurableEpi.RawMean) kind says, and `mean_modifier` and `baseline` are each `nothing`, a `Real` or a function `(latent, hyper, t) -> Real` (an [`AscertainmentPath`](configurableepi.md#ConfigurableEpi.AscertainmentPath), say). Built by [`SignalObservationSpec`](configurableepi.md#ConfigurableEpi.SignalObservationSpec-Tuple{Integer, ObservationNoiseSpec}), [`AggregatedSignalSpec`](configurableepi.md#ConfigurableEpi.AggregatedSignalSpec-Tuple{AbstractVector, ObservationNoiseSpec}), [`WeightedStateSpec`](configurableepi.md#ConfigurableEpi.WeightedStateSpec-Tuple{Any, Any, ObservationNoiseSpec}), [`ShareSignalSpec`](configurableepi.md#ConfigurableEpi.ShareSignalSpec-Tuple{AbstractVector, AbstractVector, ObservationNoiseSpec}) or [`LatentObservationSpec`](configurableepi.md#ConfigurableEpi.LatentObservationSpec-Tuple{Any, ObservationNoiseSpec}).

<a id='ConfigurableEpi.PoissonNoise'></a>
<a id='ConfigurableEpi.PoissonNoise-1'></a>
**`ConfigurableEpi.PoissonNoise`** &mdash; *Type*.

```julia
PoissonNoise(sigma_mult = nothing)
```

Poisson count noise `y ≈ μ + sqrt(μ) v`; with `sigma_mult` the mean is first perturbed by `exp(σ v₁)`. A simulated draw is that mixture, `Poisson(μ exp(σz))`; it has no closed-form density, so the particle filter refuses it.

<a id='ConfigurableEpi.RawMean'></a>
<a id='ConfigurableEpi.RawMean-1'></a>
**`ConfigurableEpi.RawMean`** &mdash; *Type*.

```julia
RawMean
```

What an observation's mean is read from, before its modifier and baseline. `raw_mean(r, x, accumulators)` gives it for a resolved kind; [`resolve_observation`](configurableepi.md#ConfigurableEpi.resolve_observation-Tuple{ObservationSpec, StateLayout}) resolves a kind against the layout.

<a id='ConfigurableEpi.ReportingFractionModifier'></a>
<a id='ConfigurableEpi.ReportingFractionModifier-1'></a>
**`ConfigurableEpi.ReportingFractionModifier`** &mdash; *Type*.

```julia
ReportingFractionModifier(inner, fractions)
FullReporting(inner)
```

Mean modifiers for a partially reported daily count. `ReportingFractionModifier` multiplies `inner` by the reporting fraction of each fitted day from `t = 0` (`missing` counts as one); later days, the forecast horizons, are fully reported. `FullReporting` is `inner` unchanged. [`set_reporting_fractions!`](configurableepi.md#ConfigurableEpi.set_reporting_fractions!-Tuple{ReportingFractionModifier, AbstractVector}) gives either a new report vintage in place.

<a id='ConfigurableEpi.SlotSeries'></a>
<a id='ConfigurableEpi.SlotSeries-1'></a>
**`ConfigurableEpi.SlotSeries`** &mdash; *Type*.

```julia
SlotSeries(values; step = 1.0)
```

Mean modifier returning `values[k]` at the grid slot `t = (k - 1) * step`, and the last value beyond the series (forecast horizons). A time between slots is an error.

<a id='ConfigurableEpi.AggregatedSignalSpec-Tuple{AbstractVector, ObservationNoiseSpec}'></a>
<a id='ConfigurableEpi.AggregatedSignalSpec-Tuple{AbstractVector, ObservationNoiseSpec}-1'></a>
**`ConfigurableEpi.AggregatedSignalSpec`** &mdash; *Method*.

```julia
AggregatedSignalSpec(signal_indices, noise; mean_modifier = nothing, baseline = nothing, name)
AggregatedSignalSpec(noise; ...)   # the sum of every signal
```

An observation of the sum of several signals' reset accumulators.

<a id='ConfigurableEpi.LatentObservationSpec-Tuple{Any, ObservationNoiseSpec}'></a>
<a id='ConfigurableEpi.LatentObservationSpec-Tuple{Any, ObservationNoiseSpec}-1'></a>
**`ConfigurableEpi.LatentObservationSpec`** &mdash; *Method*.

```julia
LatentObservationSpec(mean, noise; name)
```

An observation that reads no compartment: its mean is `mean(latent, hyper, t)`.

<a id='ConfigurableEpi.ShareSignalSpec-Tuple{AbstractVector, AbstractVector, ObservationNoiseSpec}'></a>
<a id='ConfigurableEpi.ShareSignalSpec-Tuple{AbstractVector, AbstractVector, ObservationNoiseSpec}-1'></a>
**`ConfigurableEpi.ShareSignalSpec`** &mdash; *Method*.

```julia
ShareSignalSpec(numerator, denominator, noise; mean_modifier = nothing, baseline = nothing, name = :obs_share)
```

An observation of a share of incidence, `Σ_numerator acc / Σ_denominator acc` (the H3 fraction of infections, say), usually scaled to counts by a known per-slot total ([`SlotSeries`](configurableepi.md#ConfigurableEpi.SlotSeries)). The numerator signals must be a subset of the denominator's.

<a id='ConfigurableEpi.SignalObservationSpec-Tuple{Integer, ObservationNoiseSpec}'></a>
<a id='ConfigurableEpi.SignalObservationSpec-Tuple{Integer, ObservationNoiseSpec}-1'></a>
**`ConfigurableEpi.SignalObservationSpec`** &mdash; *Method*.

```julia
SignalObservationSpec(signal_idx, noise; mean_modifier = nothing, baseline = nothing, name)
```

An observation of one signal's reset accumulator.

<a id='ConfigurableEpi.WeightedStateSpec-Tuple{Any, Any, ObservationNoiseSpec}'></a>
<a id='ConfigurableEpi.WeightedStateSpec-Tuple{Any, Any, ObservationNoiseSpec}-1'></a>
**`ConfigurableEpi.WeightedStateSpec`** &mdash; *Method*.

```julia
WeightedStateSpec(state_names, weights, noise; mean_modifier = nothing, baseline = nothing, name = :obs_weighted)
```

An observation of `Σ_i weights[i] * max(x[state_names[i]], 0)` over named ODE states: the stages of a shedding chain, say, or several signals' accumulators each with its own ascertainment.

<a id='ConfigurableEpi.apply_noise-Tuple{NegBinomialNoise, Vararg{Any, 5}}'></a>
<a id='ConfigurableEpi.apply_noise-Tuple{NegBinomialNoise, Vararg{Any, 5}}-1'></a>
**`ConfigurableEpi.apply_noise`** &mdash; *Method*.

```julia
apply_noise(noise, mean, v, latent, hyper, t)
```

Gaussian-approximation observation given unit noise `v` (the UKF measurement).

<a id='ConfigurableEpi.build_measurement_logpdf-Tuple{StateLayout, Tuple{Vararg{ObservationSpec}}, StochasticUpdate}'></a>
<a id='ConfigurableEpi.build_measurement_logpdf-Tuple{StateLayout, Tuple{Vararg{ObservationSpec}}, StochasticUpdate}-1'></a>
**`ConfigurableEpi.build_measurement_logpdf`** &mdash; *Method*.

```julia
build_measurement_logpdf(layout, obs_specs, stochastic; learned = nothing) -> g(x, u, y, p, t)
```

Particle weighting: the summed exact `observation_logpdf` of `y` over the observation specs, skipping a `NaN` (absent) component. `learned` (a `LearnedHyperparams`) lets each particle's own hyperparameters override `p`.

<a id='ConfigurableEpi.build_measurement_model-Tuple{StateLayout, Tuple{Vararg{ObservationSpec}}, StochasticUpdate}'></a>
<a id='ConfigurableEpi.build_measurement_model-Tuple{StateLayout, Tuple{Vararg{ObservationSpec}}, StochasticUpdate}-1'></a>
**`ConfigurableEpi.build_measurement_model`** &mdash; *Method*.

```julia
build_measurement_model(layout, obs_specs, stochastic) -> (; measure, n_obs, n_noise)
build_measurement_model(layout, noise::ObservationNoiseSpec, stochastic)
```

The UKF measurement `measure(x, u, p, t, v) -> SVector{n_obs}` with unit noise `v` of length `n_noise` (so `R2 = I`). The second form observes the single signal of a one-signal layout.

<a id='ConfigurableEpi.build_reporting_observation-Tuple{CorrectedObservations, Any, Any}'></a>
<a id='ConfigurableEpi.build_reporting_observation-Tuple{CorrectedObservations, Any, Any}-1'></a>
**`ConfigurableEpi.build_reporting_observation`** &mdash; *Method*.

```julia
build_reporting_observation(mode::ReportingMode, inner, fractions)
```

The mean modifier for a reporting mode: `FullReporting` for [`CorrectedObservations`](configurableepi.md#ConfigurableEpi.CorrectedObservations), or a [`ReportingFractionModifier`](configurableepi.md#ConfigurableEpi.ReportingFractionModifier) for `ThinnedObservations`, which needs the fractions.

<a id='ConfigurableEpi.observation_logpdf'></a>
<a id='ConfigurableEpi.observation_logpdf-1'></a>
**`ConfigurableEpi.observation_logpdf`** &mdash; *Function*.

```julia
observation_logpdf(noise, y, mean, latent, hyper, t)
```

Exact log-density of observation `y` under `noise` (particle weighting).

<a id='ConfigurableEpi.observation_mean-NTuple{5, Any}'></a>
<a id='ConfigurableEpi.observation_mean-NTuple{5, Any}-1'></a>
**`ConfigurableEpi.observation_mean`** &mdash; *Method*.

```julia
observation_mean(spec, raw, latent, hyper, t)      # raw * modifier + baseline
observation_scale(spec, latent, hyper, t)          # the modifier at `t`
observation_baseline(spec, latent, hyper, t)       # the baseline at `t`
```

Reporting code must map accumulators to counts through these, never through a hyperparameter read directly, so a time-varying or latent-driven ascertainment is honoured.

<a id='ConfigurableEpi.resolve_observation-Tuple{ObservationSpec, StateLayout}'></a>
<a id='ConfigurableEpi.resolve_observation-Tuple{ObservationSpec, StateLayout}-1'></a>
**`ConfigurableEpi.resolve_observation`** &mdash; *Method*.

```julia
resolve_observation(spec, layout) -> spec
```

`spec` checked against `layout`: signal indices in range, an all-signals sum expanded and state names turned into slots. The measurement builders resolve every spec.

<a id='ConfigurableEpi.sample_observation'></a>
<a id='ConfigurableEpi.sample_observation-1'></a>
**`ConfigurableEpi.sample_observation`** &mdash; *Function*.

```julia
sample_observation(noise, mean, latent, hyper, t, rng)
```

A draw from the exact observation distribution (simulation).

<a id='ConfigurableEpi.set_reporting_fractions!-Tuple{ReportingFractionModifier, AbstractVector}'></a>
<a id='ConfigurableEpi.set_reporting_fractions!-Tuple{ReportingFractionModifier, AbstractVector}-1'></a>
**`ConfigurableEpi.set_reporting_fractions!`** &mdash; *Method*.

```julia
set_reporting_fractions!(modifier, fractions) -> modifier
```

Replace a [`ReportingFractionModifier`](configurableepi.md#ConfigurableEpi.ReportingFractionModifier)'s fractions in place, so a persistent engine sees a new report vintage; the identity for `FullReporting`.

<a id='ConfigurableEpi.N_SEASON_KNOTS'></a>
<a id='ConfigurableEpi.N_SEASON_KNOTS-1'></a>
**`ConfigurableEpi.N_SEASON_KNOTS`** &mdash; *Constant*.

Knots per `indoor_activity` climatology curve: one per week of the year.

<a id='ConfigurableEpi.UnitForcing'></a>
<a id='ConfigurableEpi.UnitForcing-1'></a>
**`ConfigurableEpi.UnitForcing`** &mdash; *Type*.

```julia
UnitForcing()
CosineForcing(day0)
IndoorActivityForcing(curve, u0)
```

The three forcings: flat `1.0`; the annual harmonic `1 + hyper.seasonal_amp * cos(2π (t + day0 - hyper.seasonal_phase) / 365.25)` with `day0` the day-of-year of `t = 0`; and `1 + hyper.seasonal_kappa * (σ(t) - 1)` with `σ` a unit-mean periodic spline through a location's climatology and `u0` the year fraction of `t = 0`.

<a id='ConfigurableEpi.assert_seasonal_learnable'></a>
<a id='ConfigurableEpi.assert_seasonal_learnable-1'></a>
**`ConfigurableEpi.assert_seasonal_learnable`** &mdash; *Function*.

```julia
assert_seasonal_learnable(cfg::SeasonalityConfig, learn_params, prior_specs = nothing)
```

Reject learning a seasonality parameter the active mode never reads (an unidentified dimension), and require a `unit_interval` prior when `seasonal_kappa` is learned.

<a id='ConfigurableEpi.build_periodic_curve-Tuple{AbstractVector{Float64}}'></a>
<a id='ConfigurableEpi.build_periodic_curve-Tuple{AbstractVector{Float64}}-1'></a>
**`ConfigurableEpi.build_periodic_curve`** &mdash; *Method*.

```julia
build_periodic_curve(knots) -> CubicSpline
```

Unit-mean periodic cubic spline through `knots`, knot `k` at `u = (k - 0.5) / N` within the year, made periodic by tiling five years and normalised by its analytic annual integral.

<a id='ConfigurableEpi.build_seasonal_forcing-Tuple{SeasonalityConfig, Any, Dates.Date}'></a>
<a id='ConfigurableEpi.build_seasonal_forcing-Tuple{SeasonalityConfig, Any, Dates.Date}-1'></a>
**`ConfigurableEpi.build_seasonal_forcing`** &mdash; *Method*.

```julia
build_seasonal_forcing(cfg::SeasonalityConfig, location, start_date::Date; climatology = nothing)
build_seasonal_forcings(cfg, locations, start_date; climatology = nothing) -> Vector
```

The forcing selected by `cfg`, anchored so model time `t = 0` is `start_date`. `climatology` (`Dict(location => 52 knots)`) is required by `indoor_activity`. The result type depends on the mode, so specialise the vector field on it through a `where {F}` function barrier.

<a id='ConfigurableEpi.default_seasonal_learned-Tuple{SeasonalityConfig}'></a>
<a id='ConfigurableEpi.default_seasonal_learned-Tuple{SeasonalityConfig}-1'></a>
**`ConfigurableEpi.default_seasonal_learned`** &mdash; *Method*.

```julia
default_seasonal_learned(cfg::SeasonalityConfig) -> Vector{Symbol}
```

Seasonality parameters learned by default: the cosine's amplitude and phase, nothing otherwise (`kappa` scales an externally estimated curve, so it is opt-in via `learn_params`).

<a id='ConfigurableEpi.load_indoor_activity_climatology-Tuple{AbstractString}'></a>
<a id='ConfigurableEpi.load_indoor_activity_climatology-Tuple{AbstractString}-1'></a>
**`ConfigurableEpi.load_indoor_activity_climatology`** &mdash; *Method*.

```julia
load_indoor_activity_climatology(path) -> Dict{String, Vector{Float64}}
```

Read a `location,knot,value` table of 52-knot, unit-mean curves (lowercase location keys, `us` included). The package ships no data; the caller owns this file.

<a id='ConfigurableEpi.seasonal_forcing_upper_bound'></a>
<a id='ConfigurableEpi.seasonal_forcing_upper_bound-1'></a>
**`ConfigurableEpi.seasonal_forcing_upper_bound`** &mdash; *Function*.

```julia
seasonal_forcing_upper_bound(cfg, fixed_amp, prior_specs, learn_params = ();
                             probability = 0.95, climatology = nothing) -> Float64
```

Mode-aware upper bound on the seasonal multiplier for the integration stability guard: 1 for `none`, `1 + |amplitude|` for `cosine` (from the prior when learned), and the largest curve value in `climatology` scaled by the fixed or learned `kappa` for `indoor_activity`. An empty `learn_params` means the mode's default learned set.

<a id='ConfigurableEpi.validate_indoor_activity_climatology-Tuple{AbstractDict}'></a>
<a id='ConfigurableEpi.validate_indoor_activity_climatology-Tuple{AbstractDict}-1'></a>
**`ConfigurableEpi.validate_indoor_activity_climatology`** &mdash; *Method*.

```julia
validate_indoor_activity_climatology(climatology; source = "supplied climatology")
```

Check that every (lowercase) location carries `N_SEASON_KNOTS` finite, positive knots with mean 1.

<a id='ConfigurableEpi.validate_seasonality-Tuple{SeasonalityConfig}'></a>
<a id='ConfigurableEpi.validate_seasonality-Tuple{SeasonalityConfig}-1'></a>
**`ConfigurableEpi.validate_seasonality`** &mdash; *Method*.

```julia
validate_seasonality(cfg::SeasonalityConfig) -> cfg
```

Check the mode, the fallback and `kappa ∈ [0, 1]` (the seasonally forced share of transmission).

<a id='ConfigurableEpi.year_fraction-Tuple{Dates.Date}'></a>
<a id='ConfigurableEpi.year_fraction-Tuple{Dates.Date}-1'></a>
**`ConfigurableEpi.year_fraction`** &mdash; *Method*.

Position of `d` within its year in `[0, 1)`, leap-aware.

<a id='ConfigurableEpi.ASCERTAINMENT_TREND_LEVEL'></a>
<a id='ConfigurableEpi.ASCERTAINMENT_TREND_LEVEL-1'></a>
**`ConfigurableEpi.ASCERTAINMENT_TREND_LEVEL`** &mdash; *Constant*.

Latent name of the ascertainment level (observations per infection now); positive, stored as `log alpha`.

<a id='ConfigurableEpi.ASCERTAINMENT_TREND_LEVEL_LOG_SD'></a>
<a id='ConfigurableEpi.ASCERTAINMENT_TREND_LEVEL_LOG_SD-1'></a>
**`ConfigurableEpi.ASCERTAINMENT_TREND_LEVEL_LOG_SD`** &mdash; *Constant*.

Initial spread of the level in log units (pinned: the level is not identifiable alongside transmission).

<a id='ConfigurableEpi.ASCERTAINMENT_TREND_RATE'></a>
<a id='ConfigurableEpi.ASCERTAINMENT_TREND_RATE-1'></a>
**`ConfigurableEpi.ASCERTAINMENT_TREND_RATE`** &mdash; *Constant*.

Latent name of the decline rate per year; the same name (and prior) as the declining path's hyperparameter.

<a id='ConfigurableEpi.ASCERTAINMENT_TREND_WANDER'></a>
<a id='ConfigurableEpi.ASCERTAINMENT_TREND_WANDER-1'></a>
**`ConfigurableEpi.ASCERTAINMENT_TREND_WANDER`** &mdash; *Constant*.

Hyperparameter name of the trend's bend scale; see [`DEFAULT_ASCERTAINMENT_TREND_WANDER`](configurableepi.md#ConfigurableEpi.DEFAULT_ASCERTAINMENT_TREND_WANDER).

<a id='ConfigurableEpi.DEFAULT_ASCERTAINMENT_TREND_WANDER'></a>
<a id='ConfigurableEpi.DEFAULT_ASCERTAINMENT_TREND_WANDER-1'></a>
**`ConfigurableEpi.DEFAULT_ASCERTAINMENT_TREND_WANDER`** &mdash; *Constant*.

The 1-sd departure of log-ascertainment from a straight line after one year, in log units: too stiff to mimic a wave, loose enough for the rate to re-diversify over a season.

<a id='ConfigurableEpi.DEFAULT_ASCERTAINMENT_TREND_WANDER_MEMORY_DAYS'></a>
<a id='ConfigurableEpi.DEFAULT_ASCERTAINMENT_TREND_WANDER_MEMORY_DAYS-1'></a>
**`ConfigurableEpi.DEFAULT_ASCERTAINMENT_TREND_WANDER_MEMORY_DAYS`** &mdash; *Constant*.

Memory (days) of the Kulhavý forgetting applied to a learned wander: a season and a half.

<a id='ConfigurableEpi.AscertainmentPath'></a>
<a id='ConfigurableEpi.AscertainmentPath-1'></a>
**`ConfigurableEpi.AscertainmentPath`** &mdash; *Type*.

```julia
AscertainmentPath(floor_fraction, t_ref_days, rate_bound = Inf)
AscertainmentPath(; floor_fraction, reference_date::Date, start_date::Date, rate_bound = Inf)
```

Callable `(hyper, t)` and `(latent, hyper, t)` giving observations per infection at model time `t`,

```julia
alpha(t) = level * (1 + (1 - floor_fraction) * expm1(-rate * (t - t_ref_days) / 365.25))
```

with `level = hyper.ascertainment` and `rate = clamp(hyper.ascertainment_decline_rate, ±rate_bound)` read on every call, so a learned rate reaches each particle or optimiser candidate. A zero rate returns `level` bit-for-bit. Use it as an observation spec's `mean_modifier` and as `t -> path(hyper, t)` in the initial-state inversion.

<a id='ConfigurableEpi.TrendAscertainment'></a>
<a id='ConfigurableEpi.TrendAscertainment-1'></a>
**`ConfigurableEpi.TrendAscertainment`** &mdash; *Type*.

```julia
TrendAscertainment()
```

The trend model's observation `mean_modifier`: `(latent, hyper, t) -> latent.ascertainment_level`.

<a id='ConfigurableEpi.TrendAscertainmentSeed'></a>
<a id='ConfigurableEpi.TrendAscertainmentSeed-1'></a>
**`ConfigurableEpi.TrendAscertainmentSeed`** &mdash; *Type*.

```julia
TrendAscertainmentSeed(level0, decline_rate)
```

`t -> level0 * exp(-decline_rate * t / 365.25)` for the initial-state inversion, which evaluates ascertainment at and before `t = 0`.

<a id='ConfigurableEpi.ascertainment_at-NTuple{4, Any}'></a>
<a id='ConfigurableEpi.ascertainment_at-NTuple{4, Any}-1'></a>
**`ConfigurableEpi.ascertainment_at`** &mdash; *Method*.

```julia
ascertainment_at(level, floor_fraction, rate, days_since_ref)
```

The path's kernel, `level * (1 + (1 - floor_fraction) * expm1(-rate * days_since_ref / 365.25))`.

<a id='ConfigurableEpi.ascertainment_trend_sigma_rate-Tuple{Real}'></a>
<a id='ConfigurableEpi.ascertainment_trend_sigma_rate-Tuple{Real}-1'></a>
**`ConfigurableEpi.ascertainment_trend_sigma_rate`** &mdash; *Method*.

```julia
ascertainment_trend_sigma_rate(wander) -> Float64
```

The rate's random-walk diffusion per sqrt-day that makes the level's one-year departure from a straight line equal `wander`: `wander * sqrt(3 / 365.25)`.

<a id='ConfigurableEpi.ascertainment_trend_specs-Tuple{}'></a>
<a id='ConfigurableEpi.ascertainment_trend_specs-Tuple{}-1'></a>
**`ConfigurableEpi.ascertainment_trend_specs`** &mdash; *Method*.

```julia
ascertainment_trend_specs(; rate_prior, level0) -> (rate_spec, level_spec)
```

The trend model's two drivers: the decline rate as a random walk whose diffusion derives from the `ascertainment_trend_wander` hyperparameter, and the level as the noise-free integral of `-rate` per year. `rate_prior` must be named `ascertainment_decline_rate`.

<a id='ConfigurableEpi.assert_ascertainment_learnable-Tuple{Any, Any}'></a>
<a id='ConfigurableEpi.assert_ascertainment_learnable-Tuple{Any, Any}-1'></a>
**`ConfigurableEpi.assert_ascertainment_learnable`** &mdash; *Method*.

```julia
assert_ascertainment_learnable(fixed, learn_params)
```

Refuse to learn the decline rate when `ascertainment_floor_fraction == 1`, where the path never reads it.

<a id='ConfigurableEpi.build_ascertainment_path-Tuple{Any, Dates.Date}'></a>
<a id='ConfigurableEpi.build_ascertainment_path-Tuple{Any, Dates.Date}-1'></a>
**`ConfigurableEpi.build_ascertainment_path`** &mdash; *Method*.

```julia
build_ascertainment_path(fixed, start_date::Date) -> AscertainmentPath
```

Anchor a submodel's ascertainment block so model time `t = 0` is `start_date`.

<a id='ConfigurableEpi.parse_ascertainment_reference_date-Tuple{Any}'></a>
<a id='ConfigurableEpi.parse_ascertainment_reference_date-Tuple{Any}-1'></a>
**`ConfigurableEpi.parse_ascertainment_reference_date`** &mdash; *Method*.

```julia
parse_ascertainment_reference_date(value) -> Date
```

Parse the ISO `YYYY-MM-DD` reference date carried as a string in the epi config.

<a id='ConfigurableEpi.validate_ascertainment-Tuple{Any}'></a>
<a id='ConfigurableEpi.validate_ascertainment-Tuple{Any}-1'></a>
**`ConfigurableEpi.validate_ascertainment`** &mdash; *Method*.

```julia
validate_ascertainment(fixed)
```

Check the `ascertainment`, `ascertainment_decline_rate`, `ascertainment_floor_fraction`, `ascertainment_rate_bound` and `ascertainment_reference_date` fields of a submodel's fixed config.

<a id='ConfigurableEpi.DayOfWeekModifier'></a>
<a id='ConfigurableEpi.DayOfWeekModifier-1'></a>
**`ConfigurableEpi.DayOfWeekModifier`** &mdash; *Type*.

```julia
DayOfWeekModifier(inner, dow0, weights)
```

An observation `mean_modifier` equal to `inner(hyper, t) * w_{d(t)}`, callable as `(hyper, t)` and `(latent, hyper, t)`. `weights::NTuple{7}` is the plugin effect; `weights = nothing` reads the learned multipliers from `hyper.dow_z1 … dow_z6`.

<a id='ConfigurableEpi.HyperPhi'></a>
<a id='ConfigurableEpi.HyperPhi-1'></a>
**`ConfigurableEpi.HyperPhi`** &mdash; *Type*.

```julia
HyperPhi()                            # (latent, hyper, t) -> hyper.phi
DayOfWeekDispersion(dow0, extra_var)  # (latent, hyper, t) -> 1 / (1/hyper.phi + extra_var[d(t)])
```

The negative-binomial dispersion without and with the plugin's per-weekday widening.

<a id='ConfigurableEpi.assert_day_of_week_learnable-Tuple{DayOfWeekConfig, Any}'></a>
<a id='ConfigurableEpi.assert_day_of_week_learnable-Tuple{DayOfWeekConfig, Any}-1'></a>
**`ConfigurableEpi.assert_day_of_week_learnable`** &mdash; *Method*.

```julia
assert_day_of_week_learnable(cfg::DayOfWeekConfig, learn_params)
```

The weekday coordinates in an explicit learned set must be exactly `day_of_week_learned_names(cfg)`.

<a id='ConfigurableEpi.build_day_of_week_observation-Tuple{NoDayOfWeekConfig, Any, Dates.Date, Any}'></a>
<a id='ConfigurableEpi.build_day_of_week_observation-Tuple{NoDayOfWeekConfig, Any, Dates.Date, Any}-1'></a>
**`ConfigurableEpi.build_day_of_week_observation`** &mdash; *Method*.

```julia
build_day_of_week_observation(cfg, inner, start_date, history; phi, precomputed = nothing)
    -> (; modifier, dispersion, effects, derived_hyperparameters)
```

The observation pieces for weekday effect `cfg`: the `mean_modifier` (`inner` itself under `NoDayOfWeekConfig`), the NB dispersion function, the plugin's history estimates to report, and the learned multipliers to summarise. `history` is `(; times, counts)` on the model clock; `precomputed` reuses a first-vintage plugin estimate.

<a id='ConfigurableEpi.day_of_week_learned_names-Tuple{DayOfWeekConfig}'></a>
<a id='ConfigurableEpi.day_of_week_learned_names-Tuple{DayOfWeekConfig}-1'></a>
**`ConfigurableEpi.day_of_week_learned_names`** &mdash; *Method*.

The θ names this effect adds to the learned set: the six Helmert coordinates under `learned`.

<a id='ConfigurableEpi.day_of_week_multipliers-Tuple{Any}'></a>
<a id='ConfigurableEpi.day_of_week_multipliers-Tuple{Any}-1'></a>
**`ConfigurableEpi.day_of_week_multipliers`** &mdash; *Method*.

```julia
day_of_week_multipliers(hyper) -> NTuple{7}
```

The learned weekday multipliers Monday … Sunday, `7 * softmax(H z)` (shifted by the maximum so a large coordinate cannot overflow).

<a id='ConfigurableEpi.day_of_week_report_rows-Tuple{Nothing}'></a>
<a id='ConfigurableEpi.day_of_week_report_rows-Tuple{Nothing}-1'></a>
**`ConfigurableEpi.day_of_week_report_rows`** &mdash; *Method*.

```julia
day_of_week_report_rows(effects) -> Tuple of (parameter, statistic, value)
```

Summary rows for the plugin's estimates: `dow_multiplier_<day>` and `dow_extra_var_<day>`.

<a id='ConfigurableEpi.day_of_week_weight-Tuple{Any, Any, Any}'></a>
<a id='ConfigurableEpi.day_of_week_weight-Tuple{Any, Any, Any}-1'></a>
**`ConfigurableEpi.day_of_week_weight`** &mdash; *Method*.

```julia
day_of_week_weight(modifier, hyper, t)
```

The weekday factor alone at observation time `t`; `true` for a modifier without one.

<a id='ConfigurableEpi.dow_helmert_prior_sd-Tuple{Real}'></a>
<a id='ConfigurableEpi.dow_helmert_prior_sd-Tuple{Real}-1'></a>
**`ConfigurableEpi.dow_helmert_prior_sd`** &mdash; *Method*.

Prior sd of each Helmert coordinate that gives every centred weekday log-effect marginal sd `sd`.

<a id='ConfigurableEpi.estimate_day_of_week_effects-Tuple{AbstractVector{Dates.Date}, AbstractVector{<:Union{Missing, Real}}}'></a>
<a id='ConfigurableEpi.estimate_day_of_week_effects-Tuple{AbstractVector{Dates.Date}, AbstractVector{<:Union{Missing, Real}}}-1'></a>
**`ConfigurableEpi.estimate_day_of_week_effects`** &mdash; *Method*.

```julia
estimate_day_of_week_effects(dates, counts; phi, window_days = 182, exclude_recent_days = 14,
                             min_weeks = 4) -> (; weights, extra_var, fallback, n_used)
```

Multiplicative weekday decomposition of a daily series against a leave-one-out centred weekly baseline: weights `w_d = 7 q_d / (6 + q_d)` from the ratio of sums `q_d = Σy / Σb`, normalised to mean 1, and per-weekday extra variance `s_d²` after removing the Poisson/NB sampling variance of the counts and of the baseline. `dates` is the complete daily grid; a day with no report is a `missing` count, and only centres whose whole leave-one-out week is observed are used. Falls back to no effect (with a warning) when any weekday has fewer than `min_weeks` usable days.

<a id='ConfigurableEpi.prepare_day_of_week_history-Tuple{AbstractVector{Dates.Date}, AbstractVector{<:Union{Missing, Real}}, Dates.Date}'></a>
<a id='ConfigurableEpi.prepare_day_of_week_history-Tuple{AbstractVector{Dates.Date}, AbstractVector{<:Union{Missing, Real}}, Dates.Date}-1'></a>
**`ConfigurableEpi.prepare_day_of_week_history`** &mdash; *Method*.

```julia
prepare_day_of_week_history(dates, counts, report_date) -> (; dates, counts)
```

Check one daily as-of series ends on `report_date - 1` and is a gap-free daily grid (a day with no report is a `missing` count), and drop its final slot (the model's history contract).

<a id='ConfigurableEpi.remove_day_of_week_effect-Tuple{Any, Any, Any}'></a>
<a id='ConfigurableEpi.remove_day_of_week_effect-Tuple{Any, Any, Any}-1'></a>
**`ConfigurableEpi.remove_day_of_week_effect`** &mdash; *Method*.

```julia
remove_day_of_week_effect(history, modifier, hyper) -> history
```

Divide each historical count by the weekday weight of its own observation date so the initial-state reconstruction inverts with ascertainment alone.

<a id='ConfigurableEpi.validate_day_of_week-Tuple{Union{LearnedDayOfWeekConfig, NoDayOfWeekConfig}}'></a>
<a id='ConfigurableEpi.validate_day_of_week-Tuple{Union{LearnedDayOfWeekConfig, NoDayOfWeekConfig}}-1'></a>
**`ConfigurableEpi.validate_day_of_week`** &mdash; *Method*.

```julia
validate_day_of_week(cfg::DayOfWeekConfig) -> cfg
```

The plugin window must hold at least five weeks; other modes have nothing to check.

<a id='ConfigurableEpi.STABILITY_HEADROOM'></a>
<a id='ConfigurableEpi.STABILITY_HEADROOM-1'></a>
**`ConfigurableEpi.STABILITY_HEADROOM`** &mdash; *Constant*.

How far below its stability limit a substep is warned about.

<a id='ConfigurableEpi.IntegrationBounds'></a>
<a id='ConfigurableEpi.IntegrationBounds-1'></a>
**`ConfigurableEpi.IntegrationBounds`** &mdash; *Type*.

```julia
IntegrationBounds(durations; n_E = 1, n_I = 1, R_eff_max = 1.0, extra_rates = ())
```

The rates an ODE substep must integrate: the Erlang stages of `durations`, transmission at up to `R_eff_max` (size it from the priors' upper tail with [`prior_R_eff_bound`](configurableepi.md#ConfigurableEpi.prior_R_eff_bound-Tuple{AbstractDict{String, PriorSpec}}), not the endemic seed), and `extra_rates` a model adds outside the shared durations, such as a second observation chain's stage rate.

<a id='ConfigurableEpi.SeedContext'></a>
<a id='ConfigurableEpi.SeedContext-1'></a>
**`ConfigurableEpi.SeedContext`** &mdash; *Type*.

```julia
SeedContext(; durations, population, bin_days, ascertainment, history = nothing, first_count = nothing,
            R0 = nothing, chi_at = Returns(1.0), n_E = 1, n_I = 1, n_obs = 1)
```

What [`initial_seed`](configurableepi.md#ConfigurableEpi.initial_seed) reads. `history = (; times, counts)` is on the model clock with each count labelled by the end of its `bin_days` bin; `first_count` is the first fitted count. `ascertainment` is a constant or `t -> observations per infection`, `chi_at(t)` the seasonal forcing, and `n_obs` counts the observation stages including the reset accumulator.

<a id='ConfigurableEpi.anchor_is_exact-Tuple{Integer, Integer}'></a>
<a id='ConfigurableEpi.anchor_is_exact-Tuple{Integer, Integer}-1'></a>
**`ConfigurableEpi.anchor_is_exact`** &mdash; *Method*.

Whether `R_eff = 1` holds exactly at the peak of `E + I`: only for a single `I` stage.

<a id='ConfigurableEpi.assert_integration_stable-Tuple{IntegrationBounds, Real, Integer}'></a>
<a id='ConfigurableEpi.assert_integration_stable-Tuple{IntegrationBounds, Real, Integer}-1'></a>
**`ConfigurableEpi.assert_integration_stable`** &mdash; *Method*.

```julia
assert_integration_stable(bounds::IntegrationBounds, dt, supersample; integrator = Rk4,
                          limit = stability_limit(integrator)) -> lambda_h
```

Error at the integrator's [`stability_limit`](configurableepi.md#ConfigurableEpi.stability_limit) and warn within [`STABILITY_HEADROOM`](configurableepi.md#ConfigurableEpi.STABILITY_HEADROOM) of it. An integrator without a known limit needs `limit`.

<a id='ConfigurableEpi.carry_susceptible-Tuple{Real, Real, Real, AbstractVector{<:Real}, AbstractVector{<:Real}, Real}'></a>
<a id='ConfigurableEpi.carry_susceptible-Tuple{Real, Real, Real, AbstractVector{<:Real}, AbstractVector{<:Real}, Real}-1'></a>
**`ConfigurableEpi.carry_susceptible`** &mdash; *Method*.

```julia
carry_susceptible(s_anchor, t_anchor, t_target, times, daily_incidence, omega) -> Float64
```

Integrate `ds/dt = omega (1 - s) - i(t)` from the anchor to the target time (midpoint RK2, steps of at most one day), holding the per-capita incidence flat outside its range.

<a id='ConfigurableEpi.chain_stage_seed-Tuple{Real, Real, Real, Integer}'></a>
<a id='ConfigurableEpi.chain_stage_seed-Tuple{Real, Real, Real, Integer}-1'></a>
**`ConfigurableEpi.chain_stage_seed`** &mdash; *Method*.

```julia
chain_stage_seed(inflow, growth_rate, rate, n_stages) -> Vector{Float64}
```

Occupancy of an `n_stages` Erlang chain progressing at `rate` and fed by `inflow · exp(g t)` for all `t ≤ 0`: stage `k` holds `inflow / (rate + g) · (rate / (rate + g))^(k − 1)`, which at `g = 0` is the quasi-steady fill `inflow / rate`. An empty chain constrains nothing.

<a id='ConfigurableEpi.deterministic_spinup-Tuple{Any, StateLayout, AbstractVector, Any, Any, Real, Real}'></a>
<a id='ConfigurableEpi.deterministic_spinup-Tuple{Any, StateLayout, AbstractVector, Any, Any, Real, Real}-1'></a>
**`ConfigurableEpi.deterministic_spinup`** &mdash; *Method*.

```julia
deterministic_spinup(petri_vf!, layout, x_ode, hyper, latent_at, t_from, t_to;
                     dt = 1.0, supersample = 2, integrator = Rk4, keep_accumulators = false) -> Vector
```

Integrate the ODE state from `t_from` to `t_to` in `supersample` substeps per `dt` of a SeeToDee explicit `integrator`, the latents held on the path `latent_at(t)` rather than filtered. Reset accumulators are zeroed each `dt` step, as in a filter step, and at the end unless `keep_accumulators`, which leaves them holding the last step's flow. States are floored at zero, not `STATE_FLOOR`, so an empty compartment stays empty.

<a id='ConfigurableEpi.find_observed_peak-Tuple{AbstractVector{<:Real}}'></a>
<a id='ConfigurableEpi.find_observed_peak-Tuple{AbstractVector{<:Real}}-1'></a>
**`ConfigurableEpi.find_observed_peak`** &mdash; *Method*.

```julia
find_observed_peak(counts; window = 5, min_prominence = 1.1) -> Union{Int, Nothing}
```

Index of the observed wave peak: an interior, strict maximum of the log-smoothed series at least `min_prominence` above the higher flank. `nothing` when the history contains no identified peak.

<a id='ConfigurableEpi.initial_infection_state-Tuple{Any, Durations, Any, Any}'></a>
<a id='ConfigurableEpi.initial_infection_state-Tuple{Any, Durations, Any, Any}-1'></a>
**`ConfigurableEpi.initial_infection_state`** &mdash; *Method*.

```julia
initial_infection_state(y0, dur::Durations, ascertainment, accumulation_window_days)
    -> (; daily_incidence, exposed, infectious, obs_stage)
```

Invert one partially ascertained count into quasi-steady compartment occupancies: `daily_incidence = y0 / (ascertainment * accumulation_window_days)` and each upstream compartment holds `daily_incidence * mean_duration`.

<a id='ConfigurableEpi.initial_seed'></a>
<a id='ConfigurableEpi.initial_seed-1'></a>
**`ConfigurableEpi.initial_seed`** &mdash; *Function*.

```julia
initial_seed(strategy::InitialisationStrategy, ctx::SeedContext) -> NamedTuple
```

The state at `t = 0` as fractions and stage fills: `susceptible_fraction`, the stage occupancies `exposed`, `infectious` and `observation` (the in-transit reporting stages), `first_observation_accumulator`, and the infection stream `infection_rate · exp(growth_rate t)` they were filled from, which seeds any further chain through [`chain_stage_seed`](configurableepi.md#ConfigurableEpi.chain_stage_seed-Tuple{Real, Real, Real, Integer}).

The peak strategies invert `first_count` into a flat stream and prime the accumulator with that count's infections. `SlowModeInitialisation` fits the stream to the last three bins of a history that ends before `t = 0`, primes the accumulator with the extrapolated bin before it, and also returns `susceptible_variance` and the terms of its susceptible fraction, `boundary_survival` and `kernel`. `PeakFromHistoryInitialisation` also returns its `anchor`.

<a id='ConfigurableEpi.max_transition_rate-Tuple{IntegrationBounds}'></a>
<a id='ConfigurableEpi.max_transition_rate-Tuple{IntegrationBounds}-1'></a>
**`ConfigurableEpi.max_transition_rate`** &mdash; *Method*.

```julia
max_transition_rate(bounds::IntegrationBounds) -> Float64
```

The fastest rate in 1/day: the Erlang stage rates, observation progression, waning, the faster eigenvalue of the linearised `(E, I)` block at `R_eff_max`, and the extra rates.

<a id='ConfigurableEpi.peak_anchored_susceptible_fraction-Tuple{Any, Durations, Integer, Any, Real, Real, Any, Real}'></a>
<a id='ConfigurableEpi.peak_anchored_susceptible_fraction-Tuple{Any, Durations, Integer, Any, Real, Real, Any, Real}-1'></a>
**`ConfigurableEpi.peak_anchored_susceptible_fraction`** &mdash; *Method*.

```julia
peak_anchored_susceptible_fraction(history, dur, n_obs_stages, ascertainment, pop, dt, chi_at, R0;
                                   n_E = 1, n_I = 1) -> Union{NamedTuple, Nothing}
```

Find the observed peak in `history = (; times, counts)` (model clock, bin-end labels), shift it back by half a bin and the reporting delay and forward by the prevalence lag, evaluate `S/N = 1 / (R0 * chi_at(t_anchor))` there (`R_eff = 1` at the prevalence peak, `Rt = 1` by construction), and carry `S/N` back to `t = 0` against the reconstructed incidence. `ascertainment` is a constant or `t -> observations per infection`. Returns `nothing` when no peak is identified or the anchor is inexact (`n_I > 1`).

<a id='ConfigurableEpi.prevalence_peak_lag_days'></a>
<a id='ConfigurableEpi.prevalence_peak_lag_days-1'></a>
**`ConfigurableEpi.prevalence_peak_lag_days`** &mdash; *Function*.

```julia
prevalence_peak_lag_days(dur::Durations, n_E = 1, n_I = 1) -> Float64
```

How long after the incidence peak total infected prevalence peaks: the normalised mean `E[T²] / (2 E[T])` of the Erlang residence kernel.

<a id='ConfigurableEpi.reporting_delay_days-Tuple{Durations, Integer}'></a>
<a id='ConfigurableEpi.reporting_delay_days-Tuple{Durations, Integer}-1'></a>
**`ConfigurableEpi.reporting_delay_days`** &mdash; *Method*.

```julia
reporting_delay_days(dur::Durations, n_obs_stages) -> Float64
```

Mean infection-to-report delay, `(n_obs_stages - 1) * obs_progression`.

<a id='ConfigurableEpi.required_supersample-Tuple{IntegrationBounds, Real}'></a>
<a id='ConfigurableEpi.required_supersample-Tuple{IntegrationBounds, Real}-1'></a>
**`ConfigurableEpi.required_supersample`** &mdash; *Method*.

```julia
required_supersample(bounds::IntegrationBounds, dt; integrator = Rk4, limit = stability_limit(integrator),
                     target = limit / STABILITY_HEADROOM) -> Int
```

The smallest `supersample` whose substep keeps `|lambda * h| <= target`.

<a id='ConfigurableEpi.stability_limit'></a>
<a id='ConfigurableEpi.stability_limit-1'></a>
**`ConfigurableEpi.stability_limit`** &mdash; *Function*.

```julia
stability_limit(integrator::Type{<:AbstractIntegrator}) -> Union{Float64, Nothing}
```

The largest `|lambda * h|` on the negative real axis at which a SeeToDee integrator is stable: 2 for `ForwardEuler` and `Heun`, 2.513 for `Rk3` and 2.785 for `Rk4`; `nothing` for any other.

<a id='ConfigurableEpi.BinnedIncidence'></a>
<a id='ConfigurableEpi.BinnedIncidence-1'></a>
**`ConfigurableEpi.BinnedIncidence`** &mdash; *Type*.

```julia
BinnedIncidence(edges, rates)
```

Infections per day into each cell, piecewise constant: `rates[c, b]` holds over `[edges[b], edges[b + 1])` and the rate is zero outside the bins.

<a id='ConfigurableEpi.InfectionRoutes'></a>
<a id='ConfigurableEpi.InfectionRoutes-1'></a>
**`ConfigurableEpi.InfectionRoutes`** &mdash; *Type*.

```julia
InfectionRoutes(cells, source, targets, cell, weight)
```

The distinct ways a host enters infection: for route `k` its `source` compartment, the compartments it feeds (`targets[k]`, the first infected stage and any observation chain), the index `cell[k]` into `cells` of the incidence that drives it, and its relative susceptibility `weight[k]`. Read off a net by [`infection_routes`](configurableepi.md#ConfigurableEpi.infection_routes-Tuple{Any, StateLayout}).

<a id='ConfigurableEpi.ReplayModel'></a>
<a id='ConfigurableEpi.ReplayModel-1'></a>
**`ConfigurableEpi.ReplayModel`** &mdash; *Type*.

```julia
ReplayModel(vf!, replay_vf!, layout, routes)
ReplayModel(pn, layout, rates; cells, cell, weight = Returns(1.0), is_infection = is_infection_transition,
            defaults = (;), structure_kwargs...)
```

A model's vector field, the same field with its infection transitions off, its layout and its [`InfectionRoutes`](configurableepi.md#ConfigurableEpi.InfectionRoutes). The second form builds them from the net with [`build_petri_vf`](configurableepi.md#ConfigurableEpi.build_petri_vf-Tuple{Any, Any}), [`build_replay_vf`](configurableepi.md#ConfigurableEpi.build_replay_vf-Tuple{Any, Any}) and [`infection_routes`](configurableepi.md#ConfigurableEpi.infection_routes-Tuple{Any, StateLayout}).

<a id='ConfigurableEpi.build_replay_vf-Tuple{Any, Any}'></a>
<a id='ConfigurableEpi.build_replay_vf-Tuple{Any, Any}-1'></a>
**`ConfigurableEpi.build_replay_vf`** &mdash; *Method*.

```julia
build_replay_vf(pn, rates; is_infection = is_infection_transition, defaults = (;), structure_kwargs...)
    -> petri_vf!
```

[`build_petri_vf`](configurableepi.md#ConfigurableEpi.build_petri_vf-Tuple{Any, Any}) with the rate keys of every infection transition set to zero. A key that also serves another transition, or is fixed, cannot be switched off and is an error.

<a id='ConfigurableEpi.infection_routes-Tuple{Any, StateLayout}'></a>
<a id='ConfigurableEpi.infection_routes-Tuple{Any, StateLayout}-1'></a>
**`ConfigurableEpi.infection_routes`** &mdash; *Method*.

```julia
infection_routes(pn, layout; cells, cell, weight = Returns(1.0), is_infection = is_infection_transition)
    -> InfectionRoutes
```

Each infection transition (by default a `transmission…` or `importation…` one) moves one host from a source compartment into its net products, outputs less inputs counted with multiplicity, so an infector on both sides drops out; transitions sharing a source and products are one route. `cell(name)`, one of `cells`, and `weight(name)` must agree across a route.

<a id='ConfigurableEpi.replay_scale_moments-Tuple{Any, Real}'></a>
<a id='ConfigurableEpi.replay_scale_moments-Tuple{Any, Real}-1'></a>
**`ConfigurableEpi.replay_scale_moments`** &mdash; *Method*.

```julia
replay_scale_moments(replay_at, logsd; relative_step = 1.0e-3) -> (; mean, sensitivity, covariance)
```

Moments of a replayed state when the history is `1 / m` times the central one, `m` log-normal with median 1 and log-sd `logsd` (the `historical_multiplier_logsd` of [`SlowModeInitialisation`](configurableepi.md#ConfigurableEpi.SlowModeInitialisation)). `replay_at(scale)` is the state at one scale; linear about its mean, the state has a rank-one covariance along `sensitivity`, its central-difference derivative in the scale.

<a id='ConfigurableEpi.replay_state-Tuple{ReplayModel, BinnedIncidence, AbstractVector, Any, Any, Real, Real}'></a>
<a id='ConfigurableEpi.replay_state-Tuple{ReplayModel, BinnedIncidence, AbstractVector, Any, Any, Real, Real}-1'></a>
**`ConfigurableEpi.replay_state`** &mdash; *Method*.

```julia
replay_state(model::ReplayModel, incidence, x_start, hyper, latent_at, t_from, t_to;
             scale = 1.0, dt = 1.0, supersample = 2, integrator = Rk4, keep_accumulators = false) -> Vector
```

The ODE state at `t_to` from `x_start` at `t_from`, integrated as [`deterministic_spinup`](configurableepi.md#ConfigurableEpi.deterministic_spinup-Tuple{Any, StateLayout, AbstractVector, Any, Any, Real, Real}) does but with `model.replay_vf!`: infections enter cell `c` at `scale × incidence`, averaged over each substep, and leave its susceptible classes in proportion to `weight × occupancy`. An incidence that would draw a compartment below zero in a substep is an error. The state inherits no transmission parameter; the influence of `x_start` decays at the slowest waning rate.

<a id='ConfigurableEpi.closed_loop_start-Tuple{ReplayModel, AbstractVector, Any, Any, Any}'></a>
<a id='ConfigurableEpi.closed_loop_start-Tuple{ReplayModel, AbstractVector, Any, Any, Any}-1'></a>
**`ConfigurableEpi.closed_loop_start`** &mdash; *Method*.

```julia
closed_loop_start(model::ReplayModel, x_from, hyper, latent_of, closing; window, accumulate_days, fast,
                  conserve = identity, per_infection = nothing, supersample = 2, integrator = Rk4,
                  first_guess = 1.0, refinements = 2, lower = 0.1, upper = 10.0) -> (; state, multiplier, scale, growth)
```

Run the model itself over the last `window` days from `x_from`, with the latents held at `latent_of(m)`, and set two things against `closing` ([`closing_incidence`](configurableepi.md#ConfigurableEpi.closing_incidence-Tuple{BinnedIncidence})):

- the transmission multiplier `m`, so the infection rate grows at `closing.growth` over the last `accumulate_days`, by `refinements` secant steps;
- the `fast` compartments, scaled together by `scale` so the infection rate at the start is `closing.rate`; `conserve(state)` returns the difference to the slow compartments.

The reset accumulators hold the flow over the last `accumulate_days`.

<a id='ConfigurableEpi.closing_incidence-Tuple{BinnedIncidence}'></a>
<a id='ConfigurableEpi.closing_incidence-Tuple{BinnedIncidence}-1'></a>
**`ConfigurableEpi.closing_incidence`** &mdash; *Method*.

```julia
closing_incidence(incidence; per_infection = nothing) -> (; rate, growth)
```

Infections per day over all cells at the history's last edge, and their growth per day: the growth between the last two bins, continued from the last bin's midpoint. With `per_infection` by cell the rate is in the signal's units, which the signal fixes whatever the split over cells.

<a id='ConfigurableEpi.history_closure-Tuple{BinnedIncidence, AbstractVector{<:Real}, AbstractVector{<:Real}, AbstractVector{<:Real}}'></a>
<a id='ConfigurableEpi.history_closure-Tuple{BinnedIncidence, AbstractVector{<:Real}, AbstractVector{<:Real}, AbstractVector{<:Real}}-1'></a>
**`ConfigurableEpi.history_closure`** &mdash; *Method*.

```julia
history_closure(incidence, per_infection, ends, counts; delay, interval = 7.0) -> (; reported, implied, ratio)
```

A reconstructed history pushed back through the observation level: `implied[k]` is `Σ_c per_infection[c] ×` its infections over the interval ending at `ends[k] - delay`, and `ratio` is `sum(counts) / sum(implied)`. A ratio far from 1 says the history's level and the observation level disagree, which a fit would resolve silently by infecting a different number of people.

<a id='ConfigurableEpi.log_growth_rate-Tuple{AbstractVector}'></a>
<a id='ConfigurableEpi.log_growth_rate-Tuple{AbstractVector}-1'></a>
**`ConfigurableEpi.log_growth_rate`** &mdash; *Method*.

```julia
log_growth_rate(counts; interval = 1.0) -> Float64
```

Least-squares slope of `log(counts)` per unit time over counts `interval` apart; zero with fewer than two counts or any not positive.

<a id='ConfigurableEpi.matched_transmission_multiplier-Tuple{Any, Real}'></a>
<a id='ConfigurableEpi.matched_transmission_multiplier-Tuple{Any, Real}-1'></a>
**`ConfigurableEpi.matched_transmission_multiplier`** &mdash; *Method*.

```julia
matched_transmission_multiplier(rate_at, target; lower = 0.1, upper = 10.0) -> Real
```

The multiplier `m` at which `rate_at(m)`, affine in `m`, equals `target`, clamped to `[lower, upper]`; 1 when transmission contributes nothing.

<a id='ConfigurableEpi.signal_incidence-Tuple{AbstractVector{<:Real}, AbstractVector{<:Real}, AbstractVector{<:Real}, AbstractVecOrMat{<:Real}}'></a>
<a id='ConfigurableEpi.signal_incidence-Tuple{AbstractVector{<:Real}, AbstractVector{<:Real}, AbstractVector{<:Real}, AbstractVecOrMat{<:Real}}-1'></a>
**`ConfigurableEpi.signal_incidence`** &mdash; *Method*.

```julia
signal_incidence(ends, counts, per_infection, split; delay, interval = 7.0, growth_points = 4,
                 until = 0.0) -> BinnedIncidence
```

The infections a signal implies at the model's observation level: `counts[k]`, reported over the `interval` ending at `ends[k]` and observed `delay` after infection, is `Σ_c per_infection[c] split[c, k]` per infection over the interval ending at `ends[k] - delay`, shared over cells as `split[:, k]` (a vector serves every count). Unobserved infections continue to `until` at the [`log_growth_rate`](configurableepi.md#ConfigurableEpi.log_growth_rate-Tuple{AbstractVector}) of the last `growth_points` counts; fewer than two hold the last rate.

<a id='ConfigurableEpi.splice_incidence-Tuple{BinnedIncidence, BinnedIncidence}'></a>
<a id='ConfigurableEpi.splice_incidence-Tuple{BinnedIncidence, BinnedIncidence}-1'></a>
**`ConfigurableEpi.splice_incidence`** &mdash; *Method*.

```julia
splice_incidence(history, recent) -> BinnedIncidence
```

`history` up to the first edge of `recent`, then `recent`; a gap between them has no infections.

<a id='ConfigurableEpi.total_infection_rate-Tuple{ReplayModel, Vararg{Any, 4}}'></a>
<a id='ConfigurableEpi.total_infection_rate-Tuple{ReplayModel, Vararg{Any, 4}}-1'></a>
**`ConfigurableEpi.total_infection_rate`** &mdash; *Method*.

```julia
total_infection_rate(model::ReplayModel, x, hyper, latent, t; per_infection = nothing) -> Real
```

Hosts entering infection per day at ODE state `x`: what `model.vf!` takes from the routes' source compartments beyond what `model.replay_vf!` does. With `per_infection` by cell the rate is in the signal's units, so a source compartment must feed cells of one level.

<a id='ConfigurableEpi.AgeBand'></a>
<a id='ConfigurableEpi.AgeBand-1'></a>
**`ConfigurableEpi.AgeBand`** &mdash; *Type*.

```julia
AgeBand(name, lower_months, upper_months)
```

One age class, `[lower_months, upper_months)` in months of age, so the first year of life can be banded finely. The oldest band of a model is open-ended (`upper_months = Inf`).

<a id='ConfigurableEpi.AgeMixing'></a>
<a id='ConfigurableEpi.AgeMixing-1'></a>
**`ConfigurableEpi.AgeMixing`** &mdash; *Type*.

```julia
AgeMixing(bands, populations, contacts)
```

A population on age `bands` ([`AgeBand`](configurableepi.md#ConfigurableEpi.AgeBand)s partitioning `[0, Inf)`): `populations[g]`, absolute or as shares, and `contacts`, a NamedTuple of matrices by setting such as `(; school, other)`, where `contacts.school[g, h]` is the mean daily number of school contacts one person in band `g` has with people in band `h`. The settings are disjoint parts of contact; a single matrix is the one setting `all`.

<a id='ConfigurableEpi.contact_matrix-Tuple{AbstractMatrix, Real}'></a>
<a id='ConfigurableEpi.contact_matrix-Tuple{AbstractMatrix, Real}-1'></a>
**`ConfigurableEpi.contact_matrix`** &mdash; *Method*.

```julia
contact_matrix(M, a_com) -> Matrix{Float64}
```

`(1 - a_com) I + a_com M`: within-location contact at `a_com = 0`, the radiation matrix at 1.

<a id='ConfigurableEpi.contact_spectral_radius-Tuple{AgeMixing}'></a>
<a id='ConfigurableEpi.contact_spectral_radius-Tuple{AgeMixing}-1'></a>
**`ConfigurableEpi.contact_spectral_radius`** &mdash; *Method*.

Spectral radius of the contacts over all settings together.

<a id='ConfigurableEpi.load_age_mixing-Tuple{Any, Any}'></a>
<a id='ConfigurableEpi.load_age_mixing-Tuple{Any, Any}-1'></a>
**`ConfigurableEpi.load_age_mixing`** &mdash; *Method*.

```julia
load_age_mixing(location, bands; distribution_path, contact_path, population = 1.0) -> AgeMixing
```

The [`AgeMixing`](configurableepi.md#ConfigurableEpi.AgeMixing) of `location` on the model's `bands`, regrouped from two tables on a common base grid: `location,age_band,lower_months,upper_months,share` and `location,contactor,contactee,contacts_per_day`. `contact_path` is one table, the setting `all`, or a NamedTuple of tables by setting. The populations are the shares times `population`.

A model band is any union of base bands or any part of a finite one. Within a finite base band ages are taken as evenly spread and every member is given the band's per-capita contact rates, so a divided band's contacts with a part are in proportion to the part. The regrouping keeps the total contacts between two bands symmetric whenever the base tables are.

Errors when the location is absent, a base band is missing, or the bands do not partition `[0, Inf)` on the base grid.

<a id='ConfigurableEpi.load_radiation_matrix-Tuple{Any}'></a>
<a id='ConfigurableEpi.load_radiation_matrix-Tuple{Any}-1'></a>
**`ConfigurableEpi.load_radiation_matrix`** &mdash; *Method*.

```julia
load_radiation_matrix(locations; path) -> Matrix{Float64}
```

Row-normalised contact matrix for `locations` (in order) from an `origin,destination,flow` table: `M[x, y]` is the share of location `x`'s out-of-location contact that is with `y`, re-normalised over the selected locations. Errors when a location is absent, has a self-flow, or retains no flow to the others.

<a id='ConfigurableEpi.load_setting_contacts-Tuple{Any, Any}'></a>
<a id='ConfigurableEpi.load_setting_contacts-Tuple{Any, Any}-1'></a>
**`ConfigurableEpi.load_setting_contacts`** &mdash; *Method*.

```julia
load_setting_contacts(location, bands; matrix_path, population_path, settings = (:school, :other)) -> AgeMixing
```

The [`AgeMixing`](configurableepi.md#ConfigurableEpi.AgeMixing) of `location` read on the tables' own age groups, named by `bands`: the contact layers `settings` from `location,layer,row_age,col_age,value` and the populations from `location,age_group,population`. Every age pair must be present in every layer.

<a id='ConfigurableEpi.validate_age_bands-Tuple{Any}'></a>
<a id='ConfigurableEpi.validate_age_bands-Tuple{Any}-1'></a>
**`ConfigurableEpi.validate_age_bands`** &mdash; *Method*.

```julia
validate_age_bands(bands) -> bands
```

Check that `bands` partition `[0, Inf)` in order: the first starts at 0, each starts where the last ended, the last is open-ended, and the names are distinct.

<a id='ConfigurableEpi.AnchoredCalendar'></a>
<a id='ConfigurableEpi.AnchoredCalendar-1'></a>
**`ConfigurableEpi.AnchoredCalendar`** &mdash; *Type*.

```julia
AnchoredCalendar(cal, start_date)
```

The calendar on model time, `t` days after `start_date`, piecewise constant per day and held at its first and last values outside its range.

<a id='ConfigurableEpi.SchoolCalendar'></a>
<a id='ConfigurableEpi.SchoolCalendar-1'></a>
**`ConfigurableEpi.SchoolCalendar`** &mdash; *Type*.

```julia
SchoolCalendar(first_date, values)
```

Daily fraction of school contacts active, from `first_date`, each in `[0, 1]`.

<a id='ConfigurableEpi.assert_calendar_covers-Tuple{SchoolCalendar, Dates.Date, Dates.Date}'></a>
<a id='ConfigurableEpi.assert_calendar_covers-Tuple{SchoolCalendar, Dates.Date, Dates.Date}-1'></a>
**`ConfigurableEpi.assert_calendar_covers`** &mdash; *Method*.

```julia
assert_calendar_covers(cal, from::Date, to::Date)
```

Error unless the calendar has a value for every day in `[from, to]`.

<a id='ConfigurableEpi.load_school_calendar-Tuple{AbstractString}'></a>
<a id='ConfigurableEpi.load_school_calendar-Tuple{AbstractString}-1'></a>
**`ConfigurableEpi.load_school_calendar`** &mdash; *Method*.

```julia
load_school_calendar(path) -> SchoolCalendar
```

Read `date,school_open_fraction` rows, which must be consecutive days.

<a id='ConfigurableEpi.EpiModel'></a>
<a id='ConfigurableEpi.EpiModel-1'></a>
**`ConfigurableEpi.EpiModel`** &mdash; *Type*.

```julia
EpiModel(; vectorfield!, layout, stochastic, observation, hyperparams, priors, initial_state,
         initial_latent_variance = (;), initial_learned_variance = (;),
         initial_accumulator_variance = (;), forgetting_memory_days = (;),
         derived_hyperparameters = nothing, initial_covariance = (hyper, x0, P) -> P,
         initial_particle = (rng, hyper, x0) -> x0, likelihood_warmup_days = 0,
         joint_prior = Independent())
```

Everything [`build_inference`](configurableepi.md#ConfigurableEpi.build_inference-Tuple{StateFilter, HyperMethod, EpiModel}) needs to fit and forecast one model:

- `vectorfield!`: the Petri vector field from [`build_petri_vf`](configurableepi.md#ConfigurableEpi.build_petri_vf-Tuple{Any, Any}).
- `layout`, `stochastic`: the [`StateLayout`](configurableepi.md#ConfigurableEpi.StateLayout) and [`StochasticUpdate`](configurableepi.md#ConfigurableEpi.StochasticUpdate).
- `observation`: a tuple of observation specs.
- `hyperparams`: every hyperparameter the rates, drivers and observation read, including the starting value of each learned one.
- `priors`: `name => ParameterDistribution` for the hyperparameters to learn (a subset of `hyperparams`, at least one).
- `initial_state`: the model-state vector at `t = 0`, or a function `hyperparams -> vector` when the seed depends on the parameters (an equilibrium `S(0) = N / R0`, say).
- `initial_*_variance`: by-name overrides of the initial variance of latent coefficient slots, learned slots (PF) and reset accumulators (EnKF), in unconstrained space.
- `forgetting_memory_days`: the model's default Liu-West forgetting memories (parameter => days), overridden per key by `LiuWest.forgetting_memory_days`.
- `derived_hyperparameters`: optional `hyper -> NamedTuple` summarised alongside the learned parameters by the particle filter.
- `initial_covariance(hyper, x0, P)`: the Gaussian filters' initial state covariance, given the default `P` built from the variances above.
- `initial_particle(rng, hyper, x)`: a particle's initial model state, given `x`, the initial state with the per-slot noise added (to clamp or renormalise it, say).
- `likelihood_warmup_days`: the first days of observations that the filter corrects on but that a marginal log-likelihood leaves out, so the transient from an approximate start does not inform the hyperparameters.
- `joint_prior`: the [`PriorCoupling`](configurableepi.md#ConfigurableEpi.PriorCoupling) of the `priors`, such as an [`RtNBVariancePrior`](configurableepi.md#ConfigurableEpi.RtNBVariancePrior).

<a id='ConfigurableEpi.initial_state'></a>
<a id='ConfigurableEpi.initial_state-1'></a>
**`ConfigurableEpi.initial_state`** &mdash; *Function*.

```julia
initial_state(model::EpiModel, hyperparams = model.hyperparams) -> Vector
```

The model-state vector at `t = 0` under `hyperparams`.

<a id='ConfigurableEpi.learned_names-Tuple{EpiModel}'></a>
<a id='ConfigurableEpi.learned_names-Tuple{EpiModel}-1'></a>
**`ConfigurableEpi.learned_names`** &mdash; *Method*.

The names of the learned hyperparameters.

<a id='ConfigurableEpi.with_fixed_hyperparams-Tuple{EpiModel, NamedTuple}'></a>
<a id='ConfigurableEpi.with_fixed_hyperparams-Tuple{EpiModel, NamedTuple}-1'></a>
**`ConfigurableEpi.with_fixed_hyperparams`** &mdash; *Method*.

```julia
with_fixed_hyperparams(model::EpiModel, fixed::NamedTuple) -> EpiModel
```

`model` with the learned parameters named in `fixed` held at those values: they leave the learned set and its per-parameter options, and their values replace the starting ones. At least one learned parameter must remain, and a parameter the joint prior couples cannot be fixed.

<a id='ConfigurableEpi.with_joint_prior-Tuple{EpiModel, PriorCoupling}'></a>
<a id='ConfigurableEpi.with_joint_prior-Tuple{EpiModel, PriorCoupling}-1'></a>
**`ConfigurableEpi.with_joint_prior`** &mdash; *Method*.

```julia
with_joint_prior(model::EpiModel, joint_prior::PriorCoupling) -> EpiModel
```

`model` with its priors coupled by `joint_prior`; `Independent()` uncouples them.

<a id='ConfigurableEpi.with_likelihood_warmup-Tuple{EpiModel, Real}'></a>
<a id='ConfigurableEpi.with_likelihood_warmup-Tuple{EpiModel, Real}-1'></a>
**`ConfigurableEpi.with_likelihood_warmup`** &mdash; *Method*.

```julia
with_likelihood_warmup(model::EpiModel, days) -> EpiModel
```

`model` with its `likelihood_warmup_days` set to `days`.


## Inference {#Inference}

<a id='ConfigurableEpi.DEFAULT_LATENT_VARIANCE'></a>
<a id='ConfigurableEpi.DEFAULT_LATENT_VARIANCE-1'></a>
**`ConfigurableEpi.DEFAULT_LATENT_VARIANCE`** &mdash; *Constant*.

Default initial variance of a latent coefficient slot (unconstrained space): in a log chart, sd 0.45.

<a id='ConfigurableEpi.DEFAULT_MODEL_RELATIVE_SD'></a>
<a id='ConfigurableEpi.DEFAULT_MODEL_RELATIVE_SD-1'></a>
**`ConfigurableEpi.DEFAULT_MODEL_RELATIVE_SD`** &mdash; *Constant*.

Initial sd of each compartment as a fraction of its own initial value.

<a id='ConfigurableEpi.EngineSettings'></a>
<a id='ConfigurableEpi.EngineSettings-1'></a>
**`ConfigurableEpi.EngineSettings`** &mdash; *Type*.

```julia
EngineSettings(; dt, supersample = 2, integrator = Rk4, n_ahead, n_draws = 2000)
```

The run-level settings every engine shares: the observation interval in days, the integrator and its substeps per interval (see [`build_full_dynamics`](configurableepi.md#ConfigurableEpi.build_full_dynamics-Union{Tuple{S}, Tuple{L}, Tuple{M}, Tuple{N}, Tuple{Any, StochasticUpdate{L}, StateLayout{N, M, L, S}}} where {N, M, L, S})), forecast horizon and forecast draw count.

<a id='ConfigurableEpi.ForecastResult'></a>
<a id='ConfigurableEpi.ForecastResult-1'></a>
**`ConfigurableEpi.ForecastResult`** &mdash; *Type*.

```julia
ForecastResult
```

What [`fit_forecast!`](configurableepi.md#ConfigurableEpi.fit_forecast!) returns: `quantiles`, `fitted_means`, `summary`, `samples` and `latents`; from a [`SplitMixtureEngine`](configurableepi.md#ConfigurableEpi.SplitMixtureEngine) also `ess_fraction` (per slot, `NaN` where nothing was observed) and `forecast_members` (the member each forecast draw came from), `nothing` otherwise.

<a id='ConfigurableEpi.InferenceEngine'></a>
<a id='ConfigurableEpi.InferenceEngine-1'></a>
**`ConfigurableEpi.InferenceEngine`** &mdash; *Type*.

```julia
InferenceEngine
```

A `(filter, hyper)` pairing with all of its mutable state: the filter (cloud or ensemble and its random streams) and the hyperparameter state (learned values, warm-start ensembles, the window checkpoint). Passing it to [`fit_forecast!`](configurableepi.md#ConfigurableEpi.fit_forecast!) again continues inference. A `deepcopy` of a UKF or EnKF engine is an isolated fork, and so is a particle-filter engine, which owns its resampling stream, unless it was built with the default `rng`: that is the task-local stream, and the copies share it.

<a id='ConfigurableEpi.build_inference-Tuple{StateFilter, HyperMethod, EpiModel}'></a>
<a id='ConfigurableEpi.build_inference-Tuple{StateFilter, HyperMethod, EpiModel}-1'></a>
**`ConfigurableEpi.build_inference`** &mdash; *Method*.

```julia
build_inference(filter, hyper, model::EpiModel; dt, supersample = 2, integrator = Rk4, n_ahead,
                n_draws = 2000, rng = Random.default_rng(), kwargs...) -> InferenceEngine
build_inference(cfg::InferenceConfig, model::EpiModel; rng = Random.default_rng())
```

Build the inference engine for a `(filter, hyper)` pairing: [`UKF`](configurableepi.md#ConfigurableEpi.UKF) + [`Optimise`](configurableepi.md#ConfigurableEpi.Optimise), [`PF`](configurableepi.md#ConfigurableEpi.PF) + [`LiuWest`](configurableepi.md#ConfigurableEpi.LiuWest), [`EnKF`](configurableepi.md#ConfigurableEpi.EnKF) + [`EKP`](configurableepi.md#ConfigurableEpi.EKP) or [`PF`](configurableepi.md#ConfigurableEpi.PF) + [`SplitMixture`](configurableepi.md#ConfigurableEpi.SplitMixture) (experimental). Drive it with [`fit_forecast!`](configurableepi.md#ConfigurableEpi.fit_forecast!). The [`InferenceConfig`](configurableepi.md#ConfigurableEpi.InferenceConfig) form takes the pairing, `dt = step_days`, `supersample`, `integrator`, `n_ahead` and `n_draws` from the config.

<a id='ConfigurableEpi.fit_forecast!'></a>
<a id='ConfigurableEpi.fit_forecast!-1'></a>
**`ConfigurableEpi.fit_forecast!`** &mdash; *Function*.

```julia
fit_forecast!(engine, observations, forecast_number; update_range = eachindex(observations),
              emit_forecast = true) -> ForecastResult
```

Assimilate `observations`, one entry per slot of the regular `dt` grid, and forecast `n_ahead` steps ahead. An entry is a number, a vector with one component per observation, or `missing` where nothing is observed: the filter predicts through the slot without correcting. A `missing` component is a signal absent that slot, and every filter corrects on the observed ones only. `forecast_number` counts fitted origins and drives the re-optimisation cadence. The replay engines (UKF, EnKF) require the complete `update_range`; the online PF engine keeps its cloud between calls and `update_range` must start at the slot after the last one it assimilated (the default), so a replay is `reset!(engine.filter)` followed by the full range.

`fitted_means` covers `update_range` (a nowcast at a `missing` slot). For one observation it is a vector, `quantiles` is `[horizon, quantile]` and `samples` (the predictive draws behind them, each simulated through the model's own process and observation noise) is `[horizon, draw]`; several observations add an observation axis: `[slot, observation]`, `[horizon, observation, quantile]` and `[horizon, draw, observation]`. `quantiles` and `samples` are `nothing` when `emit_forecast = false`. `summary` is a `(parameter, statistic, value)` table of estimates and diagnostics. `latents` holds the filtered latents over `update_range` in their unconstrained chart, `(; mean, sd)` as `[slot, latent]` matrices (see [`latent_path_rows`](configurableepi.md#ConfigurableEpi.latent_path_rows-Tuple{Any, AbstractVector, Any})).

<a id='ConfigurableEpi.marginal_loglik-Tuple{Any, Any, Any}'></a>
<a id='ConfigurableEpi.marginal_loglik-Tuple{Any, Any, Any}-1'></a>
**`ConfigurableEpi.marginal_loglik`** &mdash; *Method*.

```julia
marginal_loglik(filter, ys, p; warmup = 0) -> Real
```

Filter marginal log-likelihood of the observation vectors `ys` under hyperparameters `p` after `reset!`, accumulated at the promoted element type so it differentiates (`forward_trajectory(...).ll` sizes its buffers as Float64). A `missing` entry is a grid slot without an observation: the filter predicts through it without correcting. The filter corrects on the first `warmup` slots without counting their terms.

<a id='ConfigurableEpi.positive_cholesky!-Tuple{Any}'></a>
<a id='ConfigurableEpi.positive_cholesky!-Tuple{Any}-1'></a>
**`ConfigurableEpi.positive_cholesky!`** &mdash; *Method*.

```julia
positive_cholesky!(R)
```

Positive-definite Cholesky via `PositiveFactorizations.ldlt!`, which unlike its `cholesky!` wrapper accepts `ForwardDiff.Dual` matrices. It factors in correlation coordinates, so the repair tolerance does not overwrite small latent variances beside large compartment ones, and scales the lower factor back to state units. Only an exactly zero diagonal takes `MIN_MODEL_VARIANCE` as its scale.

<a id='ConfigurableEpi.build_inference-Tuple{UKF, Optimise, EpiModel}'></a>
<a id='ConfigurableEpi.build_inference-Tuple{UKF, Optimise, EpiModel}-1'></a>
**`ConfigurableEpi.build_inference`** &mdash; *Method*.

```julia
build_inference(filter::UKF, hyper::Optimise, model; dt, supersample = 2, integrator = Rk4, n_ahead,
                n_draws = 2000, rng = Random.default_rng(), optimiser = DEFAULT_OPTIMISER_STAGES,
                adtype = AutoForwardDiff())
```

`optimiser` is a single optimiser, a tuple of them, or `(optimiser, options)` pairs. `rng` seeds the forecast draws; the filter and the optimiser are deterministic.

<a id='ConfigurableEpi.PFLiuWestEngine'></a>
<a id='ConfigurableEpi.PFLiuWestEngine-1'></a>
**`ConfigurableEpi.PFLiuWestEngine`** &mdash; *Type*.

```julia
PFLiuWestEngine
```

PF + Liu-West: one persistent particle cloud carrying the learned hyperparameters in its tail, assimilating only the observations it has not yet seen.

<a id='ConfigurableEpi.build_pf_dynamics-Tuple{Any, StateLayout}'></a>
<a id='ConfigurableEpi.build_pf_dynamics-Tuple{Any, StateLayout}-1'></a>
**`ConfigurableEpi.build_pf_dynamics`** &mdash; *Method*.

```julia
build_pf_dynamics(dynamics, layout; rng = Random.default_rng(), learned = nothing, threads = false)
    -> pf_dynamics(x, u, p, t, noise = false)
```

Adapt the augmented `dynamics` from [`build_full_dynamics`](configurableepi.md#ConfigurableEpi.build_full_dynamics-Union{Tuple{S}, Tuple{L}, Tuple{M}, Tuple{N}, Tuple{Any, StochasticUpdate{L}, StateLayout{N, M, L, S}}} where {N, M, L, S}) to the `AdvancedParticleFilter` convention: `noise = true` draws the process noise (and fires the jump drivers) from `rng`, or from a per-thread pool when `threads = true`, so a seeded run reproduces for a fixed thread count. With `learned` each particle's tail overrides `p` and is carried forward unchanged.

<a id='ConfigurableEpi.build_pf_measurement-Tuple{StateLayout, Tuple{Vararg{ObservationSpec}}, StochasticUpdate}'></a>
<a id='ConfigurableEpi.build_pf_measurement-Tuple{StateLayout, Tuple{Vararg{ObservationSpec}}, StochasticUpdate}-1'></a>
**`ConfigurableEpi.build_pf_measurement`** &mdash; *Method*.

```julia
build_pf_measurement(layout, obs_specs, stochastic; rng = Random.default_rng(), learned = nothing)
    -> pf_measure(x, u, p, t, noise = false)
```

The particle filter's measurement: the observation means (floored at `1e-6`), or with `noise = true` a draw from the exact observation distribution via [`sample_observation`](configurableepi.md#ConfigurableEpi.sample_observation).

<a id='ConfigurableEpi.EnKFEKPEngine'></a>
<a id='ConfigurableEpi.EnKFEKPEngine-1'></a>
**`ConfigurableEpi.EnKFEKPEngine`** &mdash; *Type*.

```julia
EnKFEKPEngine
```

EnKF + EKP: replays the complete series each origin and recalibrates every `reopt_interval` origins, warm-starting from the previous outer ensemble.

<a id='ConfigurableEpi.SplitMixtureEngine'></a>
<a id='ConfigurableEpi.SplitMixtureEngine-1'></a>
**`ConfigurableEpi.SplitMixtureEngine`** &mdash; *Type*.

```julia
SplitMixtureEngine
```

Experimental. A grid of PF + Liu-West members over one slow static, weighted by the forecast score of their mixture ([`SplitMixture`](configurableepi.md#ConfigurableEpi.SplitMixture)). Each [`fit_forecast!`](configurableepi.md#ConfigurableEpi.fit_forecast!) appends slots: every member filters them once, forecasts from the score origins among them, origins whose targets are now observed join the score table, and the weights are refitted against the reference. A fork made with [`reseed_split_mixture!`](configurableepi.md#ConfigurableEpi.reseed_split_mixture!-Tuple{SplitMixtureEngine, Integer}) filters and forecasts only.

<a id='ConfigurableEpi.build_inference-Tuple{PF, SplitMixture, EpiModel}'></a>
<a id='ConfigurableEpi.build_inference-Tuple{PF, SplitMixture, EpiModel}-1'></a>
**`ConfigurableEpi.build_inference`** &mdash; *Method*.

```julia
build_inference(filter::PF, hyper::SplitMixture, model; dt, supersample = 2, integrator = Rk4,
                n_ahead, n_draws = 2000, rng = Random.default_rng())
```

Experimental. A [`SplitMixtureEngine`](configurableepi.md#ConfigurableEpi.SplitMixtureEngine): one PF + Liu-West member per grid value of the slow static, all started from one seed, and the reference's own filter. `rng` seeds the members, the reference, the score forecasts and the forecast stream.

<a id='ConfigurableEpi.reseed_split_mixture!-Tuple{SplitMixtureEngine, Integer}'></a>
<a id='ConfigurableEpi.reseed_split_mixture!-Tuple{SplitMixtureEngine, Integer}-1'></a>
**`ConfigurableEpi.reseed_split_mixture!`** &mdash; *Method*.

```julia
reseed_split_mixture!(engine, seed) -> engine
```

Experimental. Turn an already copied [`SplitMixtureEngine`](configurableepi.md#ConfigurableEpi.SplitMixtureEngine) into a forecast fork: reseed every member's streams with one value (keeping the common random numbers), including a threaded filter's per-thread noise streams, and the forecast stream, and stop it scoring or refitting. Typically `reseed_split_mixture!(deepcopy(engine), seed)`.

<a id='ConfigurableEpi.split_mixture_state-Tuple{SplitMixtureEngine}'></a>
<a id='ConfigurableEpi.split_mixture_state-Tuple{SplitMixtureEngine}-1'></a>
**`ConfigurableEpi.split_mixture_state`** &mdash; *Method*.

```julia
split_mixture_state(engine) -> (; parameter, values, weights, reference, learning_rate, scored_origins)
```

Experimental. A fitted [`SplitMixtureEngine`](configurableepi.md#ConfigurableEpi.SplitMixtureEngine)'s grid: the slow static's `values` on its model scale, their `weights`, and the `reference` weights they were shrunk towards.

<a id='ConfigurableEpi.engine_state-Tuple{PFLiuWestEngine}'></a>
<a id='ConfigurableEpi.engine_state-Tuple{PFLiuWestEngine}-1'></a>
**`ConfigurableEpi.engine_state`** &mdash; *Method*.

```julia
engine_state(engine) -> NamedTuple
```

Experimental. The filtering state of a [`PFLiuWestEngine`](configurableepi.md#ConfigurableEpi.PFLiuWestEngine) or a fitted [`SplitMixtureEngine`](configurableepi.md#ConfigurableEpi.SplitMixtureEngine) as plain arrays and numbers, with a `contract` describing the layout they assume. Every filter is predicted to its next slot. Random streams are not part of it: rebuild the engine from its configuration and install the state with [`restore_engine_state!`](configurableepi.md#ConfigurableEpi.restore_engine_state!-Tuple{PFLiuWestEngine, Any}).

<a id='ConfigurableEpi.restore_engine_state!-Tuple{PFLiuWestEngine, Any}'></a>
<a id='ConfigurableEpi.restore_engine_state!-Tuple{PFLiuWestEngine, Any}-1'></a>
**`ConfigurableEpi.restore_engine_state!`** &mdash; *Method*.

```julia
restore_engine_state!(engine, state; seed) -> engine
```

Experimental. Install a state from [`engine_state`](configurableepi.md#ConfigurableEpi.engine_state-Tuple{PFLiuWestEngine}) into an engine built from the same configuration, after checking the state's contract against it, and reseed the engine's random streams (and a split mixture's score seed) from `seed`. A split mixture is first cut down to the grid values the state kept; its members share one seed per stream, as they do when built. Restore the persistent engine, then fork it.

<a id='ConfigurableEpi.LearnedHyperparams'></a>
<a id='ConfigurableEpi.LearnedHyperparams-1'></a>
**`ConfigurableEpi.LearnedHyperparams`** &mdash; *Type*.

```julia
LearnedHyperparams{H}
```

A block of `H` hyperparameters carried per particle in the tail after the model state (`offset == layout.total_dim`). `extract(x)` reads them constrained as a NamedTuple; `to_unconstrained(nt)` maps a constrained NamedTuple to the tail's `SVector{H}`.

<a id='ConfigurableEpi.build_hyperparam_updater-Union{Tuple{LearnedHyperparams{H}}, Tuple{H}} where H'></a>
<a id='ConfigurableEpi.build_hyperparam_updater-Union{Tuple{LearnedHyperparams{H}}, Tuple{H}} where H-1'></a>
**`ConfigurableEpi.build_hyperparam_updater`** &mdash; *Method*.

```julia
build_hyperparam_updater(learned; discount = 0.95, jitter_floor_fraction = DEFAULT_JITTER_FLOOR_FRACTION,
                         forgetting_memory_days = (;), rng = Random.default_rng(), dt = 1.0, moments) -> update!
```

`update!(particles, weights)` refreshes every particle's learned slots in place by the Liu-West kernel `θᵢ ← a θᵢ + (1 - a) θ̄ + ε`, `ε ~ N(0, (1 - a²) V)` with `a = (3δ - 1) / 2δ` and `θ̄, V` the weighted cloud moments, which preserves the weighted mean and variance. The jitter variance is floored at `jitter_floor_fraction` of each prior's variance so a collapsed cloud can re-expand. `moments` is the prior's `(mean, covariance)` in the learned block's order: by default the scalar priors' own, and [`prior_moments`](configurableepi.md#ConfigurableEpi.prior_moments-Tuple{ParameterPriorBundle}) for a coupled prior. Parameters named in `forgetting_memory_days` are additionally pulled toward their prior by Kulhavý forgetting with `λ = exp(-dt / memory)`: the marginal `N(m, v)` becomes the geometric mean of itself and the prior. Call between `correct!` and `predict!` on `state(pf).xprev` with `expweights(pf)`.

<a id='ConfigurableEpi.build_learned_hyperparams-Tuple{NamedTuple, StateLayout}'></a>
<a id='ConfigurableEpi.build_learned_hyperparams-Tuple{NamedTuple, StateLayout}-1'></a>
**`ConfigurableEpi.build_learned_hyperparams`** &mdash; *Method*.

```julia
build_learned_hyperparams(priors, layout) -> LearnedHyperparams
```

`priors` is a NamedTuple (keys equal to the prior names), a tuple of priors, or one prior.

<a id='ConfigurableEpi.DEFAULT_OPTIMISER_STAGES'></a>
<a id='ConfigurableEpi.DEFAULT_OPTIMISER_STAGES-1'></a>
**`ConfigurableEpi.DEFAULT_OPTIMISER_STAGES`** &mdash; *Constant*.

```julia
DEFAULT_OPTIMISER_STAGES
```

Adam first (its step is bounded by the learning rate however badly the filter log-posterior is scaled), then LBFGS to polish; each stage is `remake`d from the previous solution.

<a id='ConfigurableEpi.optimiser_stages-Tuple{Any}'></a>
<a id='ConfigurableEpi.optimiser_stages-Tuple{Any}-1'></a>
**`ConfigurableEpi.optimiser_stages`** &mdash; *Method*.

```julia
optimiser_stages(method) -> Tuple of (optimiser, options)
```

Normalise a single optimiser, a tuple of optimisers, or a tuple of `(optimiser, options)` pairs.

<a id='ConfigurableEpi.optimize_hyperparams-Tuple{Any, NamedTuple, ParameterPriorBundle}'></a>
<a id='ConfigurableEpi.optimize_hyperparams-Tuple{Any, NamedTuple, ParameterPriorBundle}-1'></a>
**`ConfigurableEpi.optimize_hyperparams`** &mdash; *Method*.

```julia
optimize_hyperparams(neg_logposterior, initial::NamedTuple, bundle::ParameterPriorBundle;
                     stages = DEFAULT_OPTIMISER_STAGES, adtype = AutoForwardDiff(), options = (;))
    -> (; θ, ll, retcode, unconstrained)
```

Minimise `neg_logposterior(u, _)` over the bundle's unconstrained coordinates from the constrained `initial` values. `options` (such as `maxiters`) are merged over each stage's own; a stage whose result is non-finite or worse than the incumbent is discarded.


## Output {#Output}

<a id='ConfigurableEpi.DEFAULT_QS'></a>
<a id='ConfigurableEpi.DEFAULT_QS-1'></a>
**`ConfigurableEpi.DEFAULT_QS`** &mdash; *Constant*.

Default forecast quantile levels.

<a id='ConfigurableEpi.append_latent_audit!-Tuple{Any, Any, AbstractVector, AbstractUnitRange{<:Integer}}'></a>
<a id='ConfigurableEpi.append_latent_audit!-Tuple{Any, Any, AbstractVector, AbstractUnitRange{<:Integer}}-1'></a>
**`ConfigurableEpi.append_latent_audit!`** &mdash; *Method*.

```julia
append_latent_audit!(summary, latent_names, xt, latent_range; dt) -> summary
```

In-sample behaviour of each latent's filtered path (unconstrained chart): `is_sd`, the lag-1 autocorrelation `is_acf1`, the implied correlation time `is_tau_days = -dt / log(acf1)` (`NaN` when `acf1 <= 0`) and `is_drift`, the second-half mean minus the first-half mean. Filtered paths absorb data innovations, so read `is_acf1` as a lower bound on the process's own.

<a id='ConfigurableEpi.append_latent_spread!-Tuple{Any, Any, AbstractMatrix}'></a>
<a id='ConfigurableEpi.append_latent_spread!-Tuple{Any, Any, AbstractMatrix}-1'></a>
**`ConfigurableEpi.append_latent_spread!`** &mdash; *Method*.

```julia
append_latent_spread!(summary, latent_names, log_sd) -> summary
```

Per-horizon predictive spread of each latent coefficient: `fc_log_sd_h<h>` (the unconstrained sd, `log_sd[h, l]`) and `fc_factor_h<h> = exp(sd)`, a multiplicative ±1sd spread for a log-chart latent.

<a id='ConfigurableEpi.asof_series-Tuple{Any}'></a>
<a id='ConfigurableEpi.asof_series-Tuple{Any}-1'></a>
**`ConfigurableEpi.asof_series`** &mdash; *Method*.

```julia
asof_series(triangle; r_k, date_col = :date, issue_col = :as_of, group_cols = ()) -> DataFrame
```

No-leakage as-of series at report date `r_k`: rows with `as_of <= r_k`, then the latest issue per reference date (within each `group_cols` series, e.g. `(:location,)`), sorted date-major.

<a id='ConfigurableEpi.backtest_forecast_rows-Tuple{AbstractMatrix, Any, Any, Any}'></a>
<a id='ConfigurableEpi.backtest_forecast_rows-Tuple{AbstractMatrix, Any, Any, Any}-1'></a>
**`ConfigurableEpi.backtest_forecast_rows`** &mdash; *Method*.

```julia
backtest_forecast_rows(quantiles, origin, target_dates, truth; qs = DEFAULT_QS, model_id,
                       date_col = :date, value_col = :counts[, locations, loc_col = :location]) -> DataFrame
```

One row per (horizon, quantile) with columns `origin, horizon, target_date, quantile, value, observed, model_id`, `observed` joined from `truth` at each target date. A `[horizon, observation, quantile]` array with `locations` labelling the observations prepends a `location` column and joins on `(location, date)`.

<a id='ConfigurableEpi.forecast_ensemble-Tuple{Any, AbstractVector, Any}'></a>
<a id='ConfigurableEpi.forecast_ensemble-Tuple{Any, AbstractVector, Any}-1'></a>
**`ConfigurableEpi.forecast_ensemble`** &mdash; *Method*.

```julia
forecast_ensemble(filter, init_states, p; n_ahead, t0, dt = 1.0, u = Float64[], latent_range = 1:0,
                  n_obs = 1, observe_state = Returns(nothing)) -> (samples, latent_samples)
```

Roll each state forward `n_ahead` steps with `sample_state` and draw a predictive observation with `sample_measurement` (no `correct!`). `samples[h, j, o]` is the non-negative predictive draw of observation `o`; `latent_samples[h, j, l]` the requested slots (`latent_range`, any integer vector) in their unconstrained chart, the forecast-spread diagnostic. `observe_state(h, j, x)` sees draw `j`'s state at every horizon `h`, from the origin `h = 0`.

<a id='ConfigurableEpi.forecast_quantiles-Tuple{AbstractMatrix}'></a>
<a id='ConfigurableEpi.forecast_quantiles-Tuple{AbstractMatrix}-1'></a>
**`ConfigurableEpi.forecast_quantiles`** &mdash; *Method*.

```julia
forecast_quantiles(samples; qs = DEFAULT_QS)
```

Per-horizon quantiles over draws: `[horizon, quantile]` from `samples[h, j]`, or `[horizon, observation, quantile]` from `samples[h, j, o]`.

<a id='ConfigurableEpi.latent_path_rows-Tuple{Any, AbstractVector, Any}'></a>
<a id='ConfigurableEpi.latent_path_rows-Tuple{Any, AbstractVector, Any}-1'></a>
**`ConfigurableEpi.latent_path_rows`** &mdash; *Method*.

```julia
latent_path_rows(stochastic, dates, latents) -> DataFrame
```

Filtered latents `(; mean, sd)`, each `[slot, latent]` in the unconstrained chart the filter carries, as one row per date and latent: `unconstrained_mean`, `unconstrained_sd`, and `q05`, `median` and `q95` on the latent's own scale, the chart's Gaussian quantiles mapped through its constraint. `dates` are the dates of the slots. Empty for `latents === nothing`.

<a id='ConfigurableEpi.forecast_sample_rows-Tuple{AbstractMatrix, Any}'></a>
<a id='ConfigurableEpi.forecast_sample_rows-Tuple{AbstractMatrix, Any}-1'></a>
**`ConfigurableEpi.forecast_sample_rows`** &mdash; *Method*.

```julia
forecast_sample_rows(samples, target_dates; geo_value, disease, variable, resolution, metadata = (;))
forecast_sample_rows(samples, target_dates; geo_values, diseases, variables, resolution, metadata = (;))
```

Long draw-level rows from `samples[horizon, draw]` (or `[horizon, draw, signal]` with one label per signal): draw-major, with `Int32` draw ids. `metadata` appends scalar or row-length columns after the routine ones (a backtest's `origin`, say).

<a id='ConfigurableEpi.write_forecast_samples-Tuple{AbstractString, DataFrames.DataFrame}'></a>
<a id='ConfigurableEpi.write_forecast_samples-Tuple{AbstractString, DataFrames.DataFrame}-1'></a>
**`ConfigurableEpi.write_forecast_samples`** &mdash; *Method*.

```julia
write_forecast_samples(path, table_or_tables) -> path
```

Write one sample table, or an iterable of schema-identical tables, to `samples.parquet` through DuckDB (`COPY ... FORMAT parquet`), combining the batches inside DuckDB.

<a id='ConfigurableEpi.read_engine_state-Tuple{AbstractString}'></a>
<a id='ConfigurableEpi.read_engine_state-Tuple{AbstractString}-1'></a>
**`ConfigurableEpi.read_engine_state`** &mdash; *Method*.

```julia
read_engine_state(dir) -> (; state, metadata)
```

Experimental. Read a directory written by [`write_engine_state`](configurableepi.md#ConfigurableEpi.write_engine_state-Tuple{AbstractString, Any}), after verifying every table against its checksum. `state` has the shape [`engine_state`](configurableepi.md#ConfigurableEpi.engine_state-Tuple{PFLiuWestEngine}) returns and goes to [`restore_engine_state!`](configurableepi.md#ConfigurableEpi.restore_engine_state!-Tuple{PFLiuWestEngine, Any}); `metadata` is the caller's, as written.

<a id='ConfigurableEpi.write_engine_state-Tuple{AbstractString, Any}'></a>
<a id='ConfigurableEpi.write_engine_state-Tuple{AbstractString, Any}-1'></a>
**`ConfigurableEpi.write_engine_state`** &mdash; *Method*.

```julia
write_engine_state(dir, state; metadata = Dict()) -> dir
```

Experimental. Write a state from [`engine_state`](configurableepi.md#ConfigurableEpi.engine_state-Tuple{PFLiuWestEngine}) to the new directory `dir`: parquet tables for the particle clouds and score draws, and `manifest.toml` holding the contract, the small arrays, a SHA-256 per table and the caller's `metadata` (anything TOML can hold; this package does not read it). The manifest is written last, so a directory with one is complete. An existing state is never overwritten.

<a id='ConfigurableEpi.DataLink'></a>
<a id='ConfigurableEpi.DataLink-1'></a>
**`ConfigurableEpi.DataLink`** &mdash; *Type*.

```julia
DataLink(schema[, value_column = :value, pivot_column = nothing])
```

How a DataFrame maps onto a schema: already wide (one column per observation name), or long with a `pivot_column` whose values are the observation names and a `value_column`.

<a id='ConfigurableEpi.ObservationSchema'></a>
<a id='ConfigurableEpi.ObservationSchema-1'></a>
**`ConfigurableEpi.ObservationSchema`** &mdash; *Type*.

```julia
ObservationSchema(names, time_column)
```

The observation names, in the order the measurement model emits them, and the time column.

<a id='ConfigurableEpi.build_observation_schema-Tuple{Tuple{Vararg{ObservationSpec}}}'></a>
<a id='ConfigurableEpi.build_observation_schema-Tuple{Tuple{Vararg{ObservationSpec}}}-1'></a>
**`ConfigurableEpi.build_observation_schema`** &mdash; *Method*.

```julia
build_observation_schema(obs_specs; time_column = :date)
```

The schema named by a tuple of observation specs, in their order.

<a id='ConfigurableEpi.build_observations-Union{Tuple{N}, Tuple{DataFrames.DataFrame, DataLink{N}}} where N'></a>
<a id='ConfigurableEpi.build_observations-Union{Tuple{N}, Tuple{DataFrames.DataFrame, DataLink{N}}} where N-1'></a>
**`ConfigurableEpi.build_observations`** &mdash; *Method*.

```julia
build_observations(df, link::DataLink; T = Float64) -> (; y, times)
build_observations(df, obs_specs; time_column = :date, value_column = :value, pivot_column = nothing, T = Float64)
```

Observation vectors `y::Vector{SVector{N, T}}` in schema order, one per time point, and the times. Missing cells throw.

<a id='ConfigurableEpi.pivot_to_wide-Tuple{DataFrames.DataFrame, DataLink}'></a>
<a id='ConfigurableEpi.pivot_to_wide-Tuple{DataFrames.DataFrame, DataLink}-1'></a>
**`ConfigurableEpi.pivot_to_wide`** &mdash; *Method*.

```julia
pivot_to_wide(df, link::DataLink) -> DataFrame
```

Wide frame with the time column followed by one column per schema name, sorted by time. A wide input is validated and sorted; a long one is unstacked on `link.pivot_column`.

<a id='ConfigurableEpi.reindex_to_grid-Tuple{DataFrames.DataFrame, Integer}'></a>
<a id='ConfigurableEpi.reindex_to_grid-Tuple{DataFrames.DataFrame, Integer}-1'></a>
**`ConfigurableEpi.reindex_to_grid`** &mdash; *Method*.

```julia
reindex_to_grid(df, step_days; date_col = :date, start = nothing, stop = nothing,
                value_cols = (:counts,)) -> DataFrame
```

Return `df`'s `value_cols` on the regular grid `start:Day(step_days):stop` (by default the first and last dates of `df`) that [`fit_forecast!`](configurableepi.md#ConfigurableEpi.fit_forecast!) reads, one row per slot. A grid date `df` lacks gets `missing`, a predict-only slot, so reporting gaps keep model time on the calendar. `df` must be strictly increasing in `date_col` with every date on the grid; other columns are dropped.

<a id='ConfigurableEpi.require_complete_grid-Union{Tuple{N}, Tuple{DataFrames.DataFrame, DataLink{N}}} where N'></a>
<a id='ConfigurableEpi.require_complete_grid-Union{Tuple{N}, Tuple{DataFrames.DataFrame, DataLink{N}}} where N-1'></a>
**`ConfigurableEpi.require_complete_grid`** &mdash; *Method*.

```julia
require_complete_grid(df, link) -> df
```

Assert exactly one row for every (observation, time) cell of a long frame, reporting every missing and duplicated cell at once (the pivot alone would take the first duplicate silently).
