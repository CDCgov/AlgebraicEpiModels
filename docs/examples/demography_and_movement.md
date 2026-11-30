# Demography and movement

A model is a closed population unless its specification says otherwise.
Births, deaths, movement between strata and imported infection are transition kinds of their own: declared on the model, typed like the rest, and composed with `typed_product`.

```julia
using AlgebraicEpiMech
using AlgebraicPetri
using AlgebraicPetri.TypedPetri: typed_product
using Catlab
using CairoMakie
using LabelledArrays
using OrdinaryDiffEqTsit5
using SymbolicIndexingInterface: SymbolCache

flat_transitions(pn) = flatten_symbols.(tnames(pn))

function solve_net(pn, u0, p, tspan)
    f = ODEFunction(vectorfield_flat(pn); sys = SymbolCache(collect(keys(u0))))
    return solve(ODEProblem(f, u0, tspan, p), Tsit5(); saveat = 1.0)
end
```

## An open population

`births` names the compartments newborns enter and `deaths` the compartments that die.
A birth is a zero-order transition, so its rate is people per day; a death is per capita.

```julia
typing = OnePopulationTyping()
pn = dom(create_model(typing, SIR(births = [:S], deaths = [:S, :I, :R])))
flat_transitions(pn)
```

```
6-element Vector{Symbol}:
 :transmission_S_I
 :I_to_R
 :birth_S
 :death_S
 :death_I
 :death_R
```

With the same mortality `μ` everywhere, the total follows `N' = B - μN` whatever the epidemic does, and settles at `B / μ`.
Turnover feeds the susceptibles, so after the first wave the infection settles into damped waves around an endemic level.
A short lifespan keeps the time scales visible, and the run starts part-way to equilibrium so the waves stay away from fade-out.

```julia
births_per_day, mortality = 20.0, 1 / (5 * 365)
p = LVector(
    transmission_S_I = 0.3 / 40_000, I_to_R = 1 / 7, birth_S = births_per_day,
    death_S = mortality, death_I = mortality, death_R = mortality,
)
u0 = LVector(S = 28_000.0, I = 100.0, R = 11_900.0)
sol = solve_net(pn, u0, p, (0.0, 20 * 365.0))

fig = Figure(size = (820, 440))
ax = Axis(fig[1, 1]; xlabel = "Time (years)", ylabel = "Infected", title = "Endemic SIR with births and deaths")
lines!(ax, sol.t ./ 365, sol[:I]; linewidth = 2)
ax2 = Axis(fig[1, 2]; xlabel = "Time (years)", ylabel = "Population")
lines!(ax2, sol.t ./ 365, sum.(sol.u); linewidth = 2, label = "N")
hlines!(ax2, [births_per_day / mortality]; linestyle = :dash, color = :gray, label = "B / μ")
axislegend(ax2; position = :rt)
fig
```

![](demography_and_movement-7.png)

## Ageing

Movement between strata is a graph on the stratification: `transitions = [:child => :adult]` ages children into adults.
Births and deaths can be placed on the stratification too, here entering as children and leaving as adults.
The disease model lists `:strata` and `:death` in `include_reflexives`, so every compartment ages and dies.

```julia
ages = AgeStratification([:child, :adult]; transitions = [:child => :adult], births = [:child], deaths = [:adult])
model = typed_product(
    create_model(typing, SIR(births = [:S]); include_reflexives = (:strata, :death)),
    create_model(typing, ages),
)
to_graphviz(dom(model))
```

![](demography_and_movement-9.svg)

Newborns enter `S_child`; each compartment has its own ageing transition (`S_child_to_adult`) and adult death (`death_S_adult`).

```julia
pn = dom(model)
flat_transitions(pn)
```

```
13-element Vector{Symbol}:
 :transmission_S_I_child_child
 :transmission_S_I_child_adult
 :transmission_S_I_adult_child
 :transmission_S_I_adult_adult
 :I_to_R_child
 :I_to_R_adult
 :S_child_to_adult
 :I_child_to_adult
 :R_child_to_adult
 :birth_S_child
 :death_S_adult
 :death_I_adult
 :death_R_adult
```

Ageing at rate `a` and adult mortality `μ` give `child' = B - a·child` and `adult' = a·child - μ·adult`, with equilibria `B / a` and `B / μ`.

```julia
births_per_day, ageing, mortality = 4.0, 1 / (18 * 365), 1 / (50 * 365)
function rate(name)
    s = string(name)
    startswith(s, "transmission") && return 0.3 / 40_000
    startswith(s, "I_to_R") && return 1 / 7
    startswith(s, "birth") && return births_per_day
    startswith(s, "death") && return mortality
    return ageing
end
p = LVector(NamedTuple{Tuple(flat_transitions(pn))}(rate.(flat_transitions(pn))))
species = flatten_symbols.(snames(pn))
start = Dict(:S_child => 20_000.0, :S_adult => 50_000.0, :I_adult => 10.0)
u0 = LVector(NamedTuple{Tuple(species)}(Tuple(get(start, s, 0.0) for s in species)))
sol = solve_net(pn, u0, p, (0.0, 250 * 365.0))

children = [u.S_child + u.I_child + u.R_child for u in sol.u]
adults = [u.S_adult + u.I_adult + u.R_adult for u in sol.u]
fig = Figure(size = (820, 400))
ax = Axis(fig[1, 1]; xlabel = "Time (years)", ylabel = "Population", title = "Ageing with births and adult deaths")
lines!(ax, sol.t ./ 365, children; linewidth = 2, label = "children")
lines!(ax, sol.t ./ 365, adults; linewidth = 2, label = "adults")
hlines!(ax, [births_per_day / ageing, births_per_day / mortality]; linestyle = :dash, color = :gray, label = "B / a, B / μ")
axislegend(ax; position = :rc)
fig
```

![](demography_and_movement-13.png)

## Importation

`importation = true` adds a per-capita route from `S` into the first infected compartment with no infector, so infection arrives from outside even when there is none locally.

```julia
pn = dom(create_model(typing, SEIR(importation = true)))
flat_transitions(pn)
```

```
4-element Vector{Symbol}:
 :transmission_S_I
 :E_to_I
 :I_to_R
 :importation_S_to_E
```

```julia
p = LVector(transmission_S_I = 0.25 / 10_000, E_to_I = 1 / 3, I_to_R = 1 / 5, importation_S_to_E = 1.0e-6)
sol = solve_net(pn, LVector(S = 10_000.0, E = 0.0, I = 0.0, R = 0.0), p, (0.0, 365.0))

fig = Figure(size = (820, 360))
ax = Axis(fig[1, 1]; xlabel = "Time (days)", ylabel = "Infected", title = "An epidemic seeded only by importation")
lines!(ax, sol.t, sol[:I]; linewidth = 2)
fig
```

![](demography_and_movement-16.png)

In a stratified model, a factor keeps the disease model's importation when it lists `:importation` in `include_reflexives`, giving one route per stratum.
