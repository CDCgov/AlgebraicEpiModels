# Getting started

## Installation

The packages need Julia 1.11 or later and are not yet registered.
Add them from GitHub, AlgebraicEpiMech first, because ConfigurableEpi depends on it:

```julia
using Pkg
Pkg.add(url = "https://github.com/CDCgov/AlgebraicEpiModels", subdir = "AlgebraicEpiMech")
Pkg.add(url = "https://github.com/CDCgov/AlgebraicEpiModels", subdir = "ConfigurableEpi")
```

On Julia 1.13 or later, you can instead install only the convenience wrapper:

```julia
using Pkg
Pkg.add(url = "https://github.com/CDCgov/AlgebraicEpiModels", subdir = "AlgebraicEpiModels")
```

This installs both underlying packages and re-exports their public APIs.
Installing only the wrapper relies on recursive package sources, which are a Julia 1.13+ feature.

Drawing Petri nets with `to_graphviz` needs the [Graphviz](https://graphviz.org/download/) `dot` executable on the `PATH`.

To work on the packages themselves, clone the repository and instantiate the package you are working on; each package's test environment is a workspace project:

```bash
git clone https://github.com/CDCgov/AlgebraicEpiModels
cd AlgebraicEpiModels
julia --project=ConfigurableEpi -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
```

### Pinning a release from another project

A project that depends on the packages, such as a production forecasting pipeline, should pin a release tag so that its results do not change when `main` does.
List both packages in its `Project.toml`, each with its `url`, `subdir` and `rev`, and commit its `Manifest.toml`:

```toml
[deps]
AlgebraicEpiMech = "a6e39d6b-8b2d-49f3-aca0-f4154643f040"
ConfigurableEpi = "805b86f7-2d53-4db0-a930-efd5b25deb53"

[sources]
AlgebraicEpiMech = {url = "https://github.com/CDCgov/AlgebraicEpiModels", subdir = "AlgebraicEpiMech", rev = "v0.3.1"}
ConfigurableEpi = {url = "https://github.com/CDCgov/AlgebraicEpiModels", subdir = "ConfigurableEpi", rev = "v0.3.1"}
```

Both entries are needed on Julia 1.11 and 1.12, where ConfigurableEpi's own source for AlgebraicEpiMech is not followed, and they keep the two packages at one tag on any version.
`Pkg.instantiate()` then installs exactly what the manifest records.
To move to a later release, change both `rev`s and run `Pkg.update()`.

## The basic idea: composing nets with pullbacks and pushouts

AlgebraicEpiMech uses two complementary ways to combine Petri nets.
A **pullback** matches compatible parts of two models through a shared type system; a **pushout** glues new structure onto a part that two models have in common.

### Typing supplies the join keys

`create_model` returns a *typed* Petri net.
More precisely, it returns a morphism

\[ \phi : P \longrightarrow P\_{\mathrm{type}}, \]

between two Petri nets.
`dom(φ)` is the concrete model \(P\), such as an SIR or age net, while `codom(φ)` is the common type system \(P\_{\mathrm{type}}\).
The morphism maps the domain's species, transitions, and arcs into that codomain while preserving which species each transition consumes and produces.
Typing is therefore more than adding labels to a net: it is a structure-preserving map between the domain and codomain nets.

The codomain acts like a small shared schema.
For example, it can say that a species is a population and that a transition is transmission, disease progression, reversion, or waning.
Two nets typed over the same codomain can then be matched by those roles even when their display names differ.

### Pullback: join compatible structure

Think of two dataframes with a common `type` column.
An inner join forms rows from pairs whose keys agree.
A pullback does the analogous job for structured objects: it pairs species and transitions that map to the same type, while also preserving the Petri-net incidence structure.

Consider two typed Petri nets:

\[ \phi\_{\mathrm{SIR}} : P\_{\mathrm{SIR}} \longrightarrow P\_{\mathrm{type}}, \]

Which types a petri net that defines the SIR compartmental model, for example, each compartment species is typed to a "Population"-type, transmission is typed as a "transmission"-type transition and recovery is typed as a "disease progression"-type transition.
Then consider

\[ \phi\_{\mathrm{age}} : P\_{\mathrm{age}} \longrightarrow P\_{\mathrm{type}}, \]

Which types a petri net that defines a demographic-mixing model of age groups, such as "<1" year old, "1-2" year old etc. The demographic model species can also all be typed to the same "Population"-type, mixing between groups typed to a "transmission"-type transition.
Aging can be typed to a new "demography"-type transition.

```mermaid
flowchart TB
    SIR["<b>SIR domain net</b> <code>P_SIR</code><br/>S, I, R<br/>transmission, recovery"]
    AGE["<b>Age domain net</b> <code>P_age</code><br/>under 1, 1–2 years, …<br/>mixing, aging"]
    PULLBACK(["Pullback over <code>P_type</code><br/><code>typed_product</code><br/>pair parts whose types agree"])
    MODEL["<b>Model we want</b> <code>P_model</code><br/><code>P_SIR ×_P_type P_age</code><br/>age-stratified SIR"]
    TYPE["<b>Common typing Petri net</b> <code>P_type</code><br/>Population<br/>transmission, disease progression, demography"]

    SIR -->|"typing morphism φ_SIR"| TYPE
    AGE -->|"typing morphism φ_age"| TYPE
    MODEL -->|"induced typing morphism φ_model"| TYPE

    SIR ==>|"pullback input"| PULLBACK
    AGE ==>|"pullback input"| PULLBACK
    PULLBACK ==>|"produces"| MODEL
```

The pullback produces the new Petri net \(P\_{\mathrm{model}}\), as the domain of the induced morphism

\[ \phi\_{\mathrm{model}} : P\_{\mathrm{model}} \longrightarrow P\_{\mathrm{type}}, \]

which is the age-stratified SIR model we want.
In practical terms, pulling back an SIR net and a two-group age net produces compartments such as `S_child`, `I_child`, `R_child`, `S_adult`, and so on.
Transmission is combined with compatible contact transitions, while recovery is combined with the within-group disease transitions.
This is what `typed_product` computes; the common codomain supplies the join keys.

Why keep the morphism when we only want the domain petri net?
Because we can continue to compose model structures, for example, layering geographic structure, strain dynamics and immune history effects on top of the age-stratified SIR model.

The dataframe analogy is deliberately approximate.
An ordinary join only compares values in columns; a Petri-net pullback must also respect inputs, outputs, and the maps between the two nets and their common type system.

### Pushout: glue along shared structure

A pushout starts from the opposite-looking situation: a shared piece is included in two structures, and the result glues those structures together along that piece.
For dataframes, picture an outer merge in which matching identifiers refer to the same entity: keep the additions from both sides, but represent the matched record only once.

```mermaid
flowchart TB
    L["Shared interface <code>L</code><br/>an event or compartment"]
    P["Composed epidemic net <code>P</code>"]
    R["Observation extension <code>R</code><br/>adds an accumulator and delay chain"]
    PO["Observed net<br/><code>P ⊔_L R</code>"]

    L -->|"matched in the model"| P
    L -->|"included in the rule"| R
    P -->|"keep the dynamics"| PO
    R -->|"glue in the extension"| PO
```

This is the construction behind `attach_observation`.
For `AtEvent(:transmission)`, the shared interface is an infection event and the extension records that same event in an observation accumulator.
For `AtCompartment(:I)`, the shared interface is the infectious compartment and the extension adds a catalytic tap that observes `I` without consuming it.

Observation is attached after the pullback composition.
The pushout therefore sees the final age, location, or strain structure and adds the appropriate observation chain to each resulting stratum; the stratification models do not need to know that observation exists.

## A first model

We build a typed net that represents the SIR model on a homogeneous population with standard types for transitions using `create_model`.
The net that represents the SIR model is the domain of the typed Petri net, which is accessible using `dom`.
That net defines a vector field which is constructed using `vectorfield_flat`.
This vector field comes with an expectation that input vectors will follow a naming scheme.
We solve it as an ODE, using the `SciML` package `OrdinaryDiffEqTsit5`:

```julia
using AlgebraicEpiMech, AlgebraicPetri, Catlab, LabelledArrays, OrdinaryDiffEqTsit5

pn = dom(create_model(OnePopulationTyping(), SIR()))
snames(pn), tnames(pn)  # ([:S, :I, :R], [:transmission_S_I, :I_to_R])

u0 = LVector(S = 990.0, I = 10.0, R = 0.0)
p = LVector(transmission_S_I = 0.5 / 1000, I_to_R = 0.25)
sol = solve(ODEProblem(vectorfield_flat(pn), u0, (0.0, 120.0), p), Tsit5())
```

## Next steps

[Compartmental models](examples/compartmental_models.md) continues from here towards more complex compartmental models such as SEIR or multiple E/I compartments.
[Stratified models](examples/stratified_models.md) and [Multistrain models and immune history](examples/multistrain_immune_history.md) show how to build other epidemiological models as nets and how the typing of the Petri net allows valid compositions via algebraic pullback.

## A first fit

[Inference engines](examples/inference_engines.md) takes a model through the ConfigurableEpi contract: describe it as an `EpiModel`, build an engine with `build_inference`, and call `fit_forecast!` on a count series.
[ConfigurableEpi](packages/configurableepi.md) describes the parts of an `EpiModel` and the run configuration.
