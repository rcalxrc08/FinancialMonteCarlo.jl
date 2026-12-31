# Pricing plans (#94, D-025): what a method can compute once and reuse, for payoffs priced one after the other on a model
# and for models that change under the same payoffs (a calibration). The verbs are CommonSolve's: `init` is the function of
# the SciML packages, so exporting it does not clash with theirs when StochasticDiffEq is loaded.
#
# A plan has two layers:
# - the structure: constants for differentiation (grids, nodes, sizes chosen from a tolerance), kept by with_model and
#   with_market. A method package may grow it while pricing (a grid per maturity, at the first payoff that needs it);
# - the values: what depends on the parameters of the model alone (the exponent of a Lévy model at the nodes), computed by
#   init and with_model with the number type of the model, never written again: no mutation, so every back-end goes
#   through them.
# A method takes part by the hooks plan_structure, plan_values, plan_price and widen!; without them its plan stores the
# arguments and solve is pricer.

"""
    FinancialMonteCarlo.AbstractPlanStructure

What [`FinancialMonteCarlo.plan_structure`](@ref) returns for a method that specializes its plan. A constant for every
back-end: the Mooncake extension gives it no tangent, the Enzyme one marks it inactive.
"""
abstract type AbstractPlanStructure end

"""
    FinancialMonteCarlo.PricingPlan

A pricing method set up for a model and its market, built by [`init`](@ref) and priced by [`solve`](@ref):
`plan.method`, `plan.model`, `plan.underlying`, `plan.zero_rate`, and what the method keeps (`plan.structure`,
`plan.values`).
"""
struct PricingPlan{methodType <: AbstractMethod, modelType <: BaseProcess, undType <: UnderlyingArg, curveType <: AbstractZeroRateCurve, structureType, valuesType}
    method::methodType
    model::modelType
    underlying::undType
    zero_rate::curveType
    structure::structureType
    values::valuesType
end
# a scalar under broadcasting: solve.(plan, payoffs)
Base.broadcastable(plan::PricingPlan) = Ref(plan)
# the structure and the values may hold large arrays
Base.show(io::IO, plan::PricingPlan) = print(io, "PricingPlan(", plan.method, ", ", plan.model, ", ", plan.underlying, ", ", plan.zero_rate, ")")

# The structure of a plan, hidden from constant propagation: the arrays of a plan that is a global constant would be
# inlined as such in the broadcasts with the active numbers, which Enzyme takes for a need of runtime activity.
kept_structure(plan::PricingPlan) = Base.compilerbarrier(:const, plan.structure)
ChainRulesCore.@non_differentiable kept_structure(::Any)

"""
    FinancialMonteCarlo.plan_structure(method, model, underlying, zero_rate)

What a plan of `method` keeps whatever the model: `nothing` (the default, no specialized plan) or an
[`FinancialMonteCarlo.AbstractPlanStructure`](@ref). A constant for differentiation: it holds no number of the model or of the market,
only what is chosen from their values.
"""
plan_structure(method::AbstractMethod, model, und, zero_rate) = nothing
ChainRulesCore.@non_differentiable plan_structure(::Any, ::Any, ::Any, ::Any)

"""
    FinancialMonteCarlo.plan_values(method, structure, model)

What a plan of `method` computes once per model: a function of the parameters of the model only (not of the market nor
of the payoffs), `nothing` by default. It keeps the number type of the model and is differentiated.
"""
plan_values(method::AbstractMethod, structure, model) = nothing

"""
    FinancialMonteCarlo.plan_price(model, underlying, zero_rate, method, structure, values, payoffs)

The prices of `solve(plan, payoffs)`, from the parts of the plan: `pricer(model, underlying, zero_rate, method, payoffs)`
by default. The structure is an argument of its own, and not a field next to the numbers of the model, because Enzyme
asks for runtime activity on a struct that mixes constant arrays and active numbers: code that Enzyme differentiates
can call this function with the structure constant.
"""
plan_price(model, und, zero_rate, method::AbstractMethod, structure, values, payoffs) = pricer(model, und, zero_rate, method, payoffs)
# With a specialized plan, the smiles of a surface one after the other on it, into one flat vector in the order of
# flatview(surface.K). An array of payoffs is a broadcast, solve.(plan, payoffs), as with pricer.
plan_price(model, und, zero_rate, method::AbstractMethod, structure::AbstractPlanStructure, values, surface::AbstractSurface) = smile_prices(model, und, zero_rate, method, structure, values, surface, flatview(surface.K))
# On the host a loop of vcats: the closure of a comprehension stores the constant structure next to the active values,
# which Enzyme takes for a need of runtime activity, and a mutation would stop Zygote. Elsewhere the comprehension and one
# reduce(vcat), which Mooncake differentiates on the device through its rule (FinancialCalibrator.jl#41).
function smile_prices(model, und, zero_rate, method, structure, values, surface, ::Array)
    prices = vec(plan_price(model, und, zero_rate, method, structure, values, smile(surface, 1)))
    for i = 2:length(maturities(surface))
        prices = vcat(prices, vec(plan_price(model, und, zero_rate, method, structure, values, smile(surface, i))))
    end
    return prices
end
smile_prices(model, und, zero_rate, method, structure, values, surface, ::AbstractArray) = reduce(vcat, [vec(plan_price(model, und, zero_rate, method, structure, values, smile(surface, i))) for i in eachindex(maturities(surface))])
# Reverse rule for Zygote (#168): the pullback of each maturity by the backend, and their cotangents added once. In the traced loop each smile taken out of the surface costs
# a cotangent of the size of the surface, added to those of the others, and each vcat one of all the prices so far.
smile_prices_of(model, und, zero_rate, method, structure, values, smile_) = vec(plan_price(model, und, zero_rate, method, structure, values, smile_))
function ChainRulesCore.rrule(config::RuleConfig{>:HasReverseMode}, ::typeof(smile_prices), model, und, zero_rate, method, structure, values, surface, ::AbstractArray)
    parts = [ChainRulesCore.rrule_via_ad(config, smile_prices_of, model, und, zero_rate, method, structure, values, smile_) for smile_ in smiles(surface)]
    offsets = maturity_offsets(surface.K)
    function smile_prices_pullback(Δ)
        dy = unthunk(Δ)
        cotangents = [last(part)(dy[(offsets[i]-first(offsets)+1):(offsets[i+1]-first(offsets))]) for (i, part) in enumerate(parts)]
        total(k) = sum(c -> unthunk(c[k]), cotangents)
        # one value for each maturity, or no derivative
        each(f) = (x = [unthunk(f(unthunk(c[8]))) for c in cotangents]; eltype(x) <: AbstractZero ? ZeroTangent() : x)
        dsurface = Tangent{typeof(surface)}(; T = each(c -> c.T), K = each(c -> c.K))
        return NoTangent(), total(2), total(3), total(4), total(5), total(6), total(7), dsurface, NoTangent()
    end
    return reduce(vcat, map(first, parts)), smile_prices_pullback
end

"""
    FinancialMonteCarlo.widen!(plan, payoffs)

Check the sizes that `plan` chose from a tolerance at the parameters of `plan.model`, and widen those that no longer meet
it for `payoffs`. Returns whether a size changed: the values of `plan` were then computed on the former sizes, and
`with_model(plan, plan.model)` computes them again. The sizes only grow. `false`, with nothing done, for a method without a tolerance.

A plan chooses its sizes at the first payoff that needs them and keeps them when the model changes
([`with_model`](@ref)): call this where the parameters may have moved far, such as at the optimum of a calibration.
"""
widen!(plan::PricingPlan, payoffs)::Bool = widen!(plan.model, plan.underlying, plan.zero_rate, plan.method, plan.structure, payoffs)
widen!(model, und, zero_rate, method::AbstractMethod, structure, payoffs) = false
# every smile is checked, also after a first one that changed: any of an array, not of a generator
widen!(model, und, zero_rate, method::AbstractMethod, structure::AbstractPlanStructure, surface::AbstractSurface) = any([widen!(model, und, zero_rate, method, structure, smile_) for smile_ in smiles(surface)])

ChainRulesCore.@non_differentiable widen!(::Any, ::Any)
ChainRulesCore.@non_differentiable widen!(::Any, ::Any, ::Any, ::Any, ::Any, ::Any)

# init, with_model, with_market and solve are inlined: a plan mixes the arrays of a constant method (the state of a
# generator) with the active numbers of the model, which Enzyme takes for a need of runtime activity unless the struct
# dissolves in the caller.
"""
    init(method, model, underlying, zero_rate)

A plan: `method` set up for `model`, `underlying` and `zero_rate`, to price any payoffs with [`solve`](@ref). The payoffs
are not part of the setup. `init` and `solve` are the functions of CommonSolve.jl.

What a plan saves depends on the method. The default plan stores the arguments, and `solve` costs what
[`pricer`](@ref) does (the Monte Carlo methods of this package). The Fourier methods of FinancialFFT keep the grids they
choose from a tolerance, and the characteristic exponent of a Lévy model, shared by all the maturities.

# Arguments
- `method`: the pricing method, e.g. a [`MonteCarloConfiguration`](@ref).
- `model`: the model, a single name or multivariate process.
- `underlying`: the [`Underlying`](@ref), a tuple of them for a multivariate model.
- `zero_rate`: the zero rate curve, e.g. [`ZeroRate`](@ref).

# Examples
```julia
plan = init(MonteCarloConfiguration(10_000, 30), BlackScholesProcess(0.2), Underlying(100.0, 0.01), ZeroRate(0.02))
solve(plan, EuropeanOption(1.0, 100.0))
solve.(plan, [EuropeanOption(T, 100.0) for T in (0.5, 1.0)])
solve(with_model(plan, BlackScholesProcess(0.3)), EuropeanOption(1.0, 100.0))
```
"""
@inline function init(method::AbstractMethod, model::BaseProcess, und::UnderlyingArg, zero_rate::AbstractZeroRateCurve)
    structure = plan_structure(method, model, und, zero_rate)
    return PricingPlan(method, model, und, zero_rate, structure, plan_values(method, structure, model))
end

"""
    solve(plan, payoffs)

The prices of `payoffs` with the plan of [`init`](@ref): those of
`pricer(plan.model, plan.underlying, plan.zero_rate, plan.method, payoffs)`, for whatever payoffs that takes with
the method (a payoff, a smile, a surface; an array of payoffs or a position with the methods of this package). Payoffs of
any maturities are a broadcast on one plan: `solve.(plan, payoffs)`.

# Arguments
- `plan`: the plan, from [`init`](@ref), [`with_model`](@ref) or [`with_market`](@ref).
- `payoffs`: what to price.
"""
@inline solve(plan::PricingPlan, payoffs) = plan_price(plan.model, plan.underlying, plan.zero_rate, plan.method, kept_structure(plan), plan.values, payoffs)

"""
    with_model(plan, model)

A plan of the same method, market and structure for another `model`, of any number type: `plan` is not changed. What the
method chose for the first model (a grid from a tolerance) is kept, see [`FinancialMonteCarlo.widen!`](@ref).

# Arguments
- `plan`: the plan, from [`init`](@ref).
- `model`: the new model, e.g. `with_parameters(plan.model, params)`, with dual numbers to differentiate.
"""
@inline with_model(plan::PricingPlan, model::BaseProcess) = PricingPlan(plan.method, model, plan.underlying, plan.zero_rate, plan.structure, plan_values(plan.method, kept_structure(plan), model))

"""
    with_market(plan, underlying, zero_rate)

A plan of the same method, model and structure on another market: `plan` is not changed. Nothing is computed again, not
even what depends on the parameters of the model.

# Arguments
- `plan`: the plan, from [`init`](@ref).
- `underlying`: the new [`Underlying`](@ref), a tuple of them for a multivariate model.
- `zero_rate`: the new zero rate curve.
"""
@inline with_market(plan::PricingPlan, und::UnderlyingArg, zero_rate::AbstractZeroRateCurve) = PricingPlan(plan.method, plan.model, und, zero_rate, plan.structure, plan.values)

export init, solve, with_model, with_market
