# AlgebraicEpiMech

AlgebraicEpiMech builds a representation of the dynamics of compartmental epidemic models as typed Petri nets, following the algebraic framework of [Libkind et al. (2023), *An algebraic framework for structured epidemic modelling*](https://royalsocietypublishing.org/doi/10.1098/rsta.2021.0309).
Species are compartments, transitions are flows, and each model is typed over a small type system so that models built separately can be composed.
In this paradigm, the "type" of a petri net species/transition are conceptually close to choosing join keys to combine dataframes but come with guaranteed structure preservation.

## Typing

An `EpidemiologicalTyping` fixes the type system every model is mapped into; `type_system(typing)` materialises it as a Petri net.

- `OnePopulationTyping()`: every compartment has one population type, so every compartment is stratified the same way.
- `UninfectedInfectedTyping()`: uninfected and infected compartments have different types and can be stratified differently.

Competing strains and immune history need the more complex typing structure; a rule of thumb could be that if you were writing the dynamics of the epidemiological model mathematically and different *variables* need different *indices* then in this representation they need different species types.

Transitions are typed by kind: transmission, disease progression, reversion and waning, movement between strata (`:strata`), birth, death, importation, and observation.
`type_system(typing, extras...)` adds further types for Petri-level experiments.

## Templates

`create_model(typing, model)` builds a typed Petri net from a template, via an undirected wiring diagram (`create_model_uwd`) assembled from mechanisms such as `add_infection!` and `add_disease_progression!`.

  | Template        | Compartments |
  | --------------- | ------------ |
  | `SI`, `SIS`     | S, I         |
  | `SEI`, `SEIS`   | S, E, I      |
  | `SIR`           | S, I, R      |
  | `SEIR`, `SEIRS` | S, E, I, R   |

`number_E_stages` and `number_I_stages` split a compartment into sequential stages for phase-type dwell times, for example `SEIR(number_E_stages = 2, number_I_stages = 3)`.

`Demography(; births, deaths, importation)`, passed as keywords to a template (`SIR(births = [:S], deaths = [:S, :I, :R])`), opens the population: births are zero-order (people per day), deaths per capita, and importation is a per-capita route from `S` into the first infected stage with no infector.

Every transition gets a unique name (`generate_transition_names`): a single-input transition is `input_to_output` (`E1_to_E2`), and a multi-input one is `box_input1_input2` (`transmission_S_I2`).

## Composition

Structure is added by building a second model over the same typing and taking the typed product with `AlgebraicPetri.TypedPetri.typed_product`.

- **Stratification.** `AgeStratification`, `GeographicStratification` and the general `ContactStratification` replicate each compartment per stratum, keep progression within strata, and give one transmission transition per (infectee, infector) pair of strata.
  `transitions = [:child => :adult]` adds movement between strata, and `births` and `deaths` place demography on the strata.
  Stratifications stack with `*` or `compose_stratifications`, which multiplies their movement graphs.
- **Strains.** `NoCrossImmunity` (independent strains, over `OnePopulationTyping`) and `CompleteCrossImmunity` (strains competing for one susceptible pool, over `UninfectedInfectedTyping`).
- **Immune history.** `ImmuneHistory(strains; mode)` indexes susceptibles by the strains they are immune to, with `FullHistory()` ($2^n$ classes) or `LatestInfection()` ($n + 1$ classes).
  Escape and history updates follow from the product, and `waning = true` adds per-strain waning between classes.

A factor keeps another model's transitions of a kind within each stratum by listing them in `include_reflexives`: `true` for the defaults (`default_reflexives`), or names such as `(:strata, :death, :importation)`.

Composed species and transitions have tuple names such as `(:S, :child)`; `flatten_symbols` joins them into `:S_child`.

## Observation

`attach_observation(pn, target; n_stages)` adds an Erlang observation delay chain to a built net, by pushout:

- `AtCompartment(:I)` samples a compartment at a rate times its occupancy (prevalence-type signals).
- `AtEvent(:transmission)` records a transition's flow (incidence-type signals).
  `AtEvent((:transmission, :importation); source = :infection, group = f)` records several transitions into one set of chains, merged across strata by `group`.

Attach observation after composition, so that each stratum gets its own chain.
`observation_layout` reports the chains of an augmented net.

## Vector fields

`vectorfield_flat(pn)` returns an in-place mass-action ODE right-hand side `f!(du, u, p, t)` that indexes state and parameters by flattened name, so `LVector`s and `NamedTuple`s work directly.
This exploits that all the information required for vectorfield can be extracted from the domain petri net of the typed petri-net structure; this is the key insight into why algebraic operations on petri nets automatically create vector fields.

`kinetic_structure(pn; rate_class)` analyses a net once into sparse zero-order, first-order and factored catalysed terms, sharing rate keys across transitions by `rate_class`, and `vectorfield_factored` evaluates it with the same signature.
For stratified models it does far fewer operations per call than the flat field.

## Examples

- [Compartmental models](../examples/compartmental_models.md)
- [Stratified models](../examples/stratified_models.md)
- [Multistrain models and immune history](../examples/multistrain_immune_history.md)
- [Demography and movement](../examples/demography_and_movement.md)
- [The factored vector field](../examples/factored_vector_field.md)

The full list of exports is in the [API reference](../api/algebraicepimech.md).
