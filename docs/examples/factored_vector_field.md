# The factored vector field

`vectorfield_flat` evaluates a Petri net one transition at a time.
In a stratified model the transmission transitions grow with the square of the strata, but they share structure: every infectee stratum is infected by the same infectious compartments, at rates that differ only by a contact weight.
`kinetic_structure` analyses a net once into sparse zero-order, first-order and factored catalysed terms, and `vectorfield_factored` evaluates the result.

```julia
using AlgebraicEpiMech
using AlgebraicPetri
using AlgebraicPetri.TypedPetri: typed_product
using Catlab
using CairoMakie
using LabelledArrays
using OrdinaryDiffEqTsit5
using SymbolicIndexingInterface: SymbolCache
```

## An age-structured SEIR

Four age groups with a full contact matrix: sixteen transmission transitions.

```julia
groups = [:young, :school, :adult, :older]
typing = OnePopulationTyping()
pn = dom(typed_product(create_model(typing, SEIR()), create_model(typing, AgeStratification(groups))))
transitions = flatten_symbols.(tnames(pn))
length(transitions)
```

```
24
```

## Rate classes

`rate_class(name)` maps a transition name to a rate key and a weight; the transition's rate is `weight * p[key]`.
Here every transmission shares one key, `:beta`, weighted by a synthetic contact matrix (row: infectee, column: infector), and every other transition keeps its own key.

```julia
contacts = [
    3.0 1.0 0.8 0.3
    1.0 6.0 1.2 0.4
    0.8 1.2 2.5 0.7
    0.3 0.4 0.7 1.5
]
index = Dict(g => i for (i, g) in enumerate(groups))
function rate_class(name)
    disease, pair = name
    startswith(string(disease), "transmission") || return name => 1.0
    infectee, infector = Symbol.(split(string(pair), "_"))
    return :beta => contacts[index[infectee], index[infector]]
end
structure = kinetic_structure(pn; rate_class)
structure.rate_keys
```

```
9-element Vector{Symbol}:
 :beta
 :E_to_I_young
 :I_to_R_young
 :E_to_I_school
 :I_to_R_school
 :E_to_I_adult
 :I_to_R_adult
 :E_to_I_older
 :I_to_R_older
```

The report counts what the analysis found: the transitions by kind, how the catalysed (transmission) terms were factored, and the multiplications and additions per call of each form.
The sixteen transmissions become four classes (one per infectee group) over four infectious compartments.

```julia
r = structure.report
(; r.transitions, r.first_order, r.catalysed, r.classes, r.left_factors, r.right_factors, r.factored_operations, r.flat_operations)
```

```
(transitions = 24, first_order = 8, catalysed = 16, classes = 4, left_factors = 4, right_factors = 4, factored_operations = 112, flat_operations = 160)
```

## Agreement with the flat field

The flat field takes one rate per transition, so expand `weight * p[key]`; the two agree to rounding.

```julia
rates = (beta = 0.3 / 10_000, E_to_I = 1 / 3, I_to_R = 1 / 5)
key_rate(key) = key == :beta ? rates.beta : startswith(string(key), "E_to_I") ? rates.E_to_I : rates.I_to_R
p = NamedTuple{Tuple(structure.rate_keys)}(Tuple(key_rate.(structure.rate_keys)))
function flat_rate(name)
    key, weight = rate_class(name)
    return weight * key_rate(flatten_symbols(key))
end
p_flat = NamedTuple{Tuple(transitions)}(Tuple(flat_rate.(tnames(pn))))

species = flatten_symbols.(snames(pn))
population = Dict(:young => 2_000.0, :school => 2_500.0, :adult => 4_000.0, :older => 1_500.0)
seed = Dict(:I_school => 5.0)
function initial(s)
    compartment, group = Symbol.(split(string(s), "_"))
    compartment == :S || return get(seed, s, 0.0)
    return population[group] - get(seed, Symbol(:I_, group), 0.0)
end
u0 = LVector(NamedTuple{Tuple(species)}(Tuple(initial.(species))))
du_flat, du_factored = zero(u0), zero(u0)
vectorfield_flat(pn)(du_flat, u0, p_flat, 0.0)
vectorfield_factored(structure)(du_factored, u0, p, 0.0)
maximum(abs.(du_flat .- du_factored))
```

```
1.1102230246251565e-16
```

## Solving with the factored field

`vectorfield_factored(structure)` has the same `(du, u, p, t)` signature, so it drops into an ODE solver in place of the flat field, with `p` keyed by `structure.rate_keys`.

```julia
f = ODEFunction(vectorfield_factored(structure); sys = SymbolCache(species))
sol = solve(ODEProblem(f, u0, (0.0, 200.0), p), Tsit5(); saveat = 1.0)

fig = Figure(size = (820, 400))
ax = Axis(fig[1, 1]; xlabel = "Time (days)", ylabel = "Infected fraction", title = "Infection by age group")
for g in groups
    lines!(ax, sol.t, sol[Symbol(:I_, g)] ./ population[g]; linewidth = 2, label = string(g))
end
axislegend(ax; position = :rt)
fig
```

![](factored_vector_field-13.png)

ConfigurableEpi's `build_petri_vf` builds on this field and passes `rate_class` through.
