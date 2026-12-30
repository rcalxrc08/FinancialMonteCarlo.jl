```@raw html
<div class="fc-page-head">
<p class="fc-kicker"><span>Guide</span> Your own models and payoffs</p>
```

# Extending the package

Models, payoffs and pricing methods are open for extension: implement a struct and one method, and all metrics,
simulation methods, positions and portfolios work with it.

```@raw html
</div>
```

## A new model

1. Define a struct subtyping the abstract type that describes it (see the hierarchy in
   [Models](@ref)): an `AbstractMonteCarloEngine` if it knows nothing about rates and dividends,
   otherwise a `SingleNameProcess`, a `LevyProcess` or a `MultivariateProcess`. A [`FinancialMonteCarlo.LevyProcess`](@ref) promises independent
   increments of the log price, with a law that depends only on the length of the step, and other packages rely on it;
   a `SingleNameProcess` promises nothing. It holds only its parameters: the spot and the
   dividends come with the [`Underlying`](@ref) passed next to it. The number type of the paths is read from the types of
   the fields: numbers, arrays and tuples of numbers, curves, distributions and other models need nothing, a field of
   another type needs a method of `FinancialMonteCarlo.number_type` on it.
2. Implement `FinancialMonteCarlo.simulate!(S, model, underlying, rfCurve, mcConfig, T)` (engines: without
   `underlying` and `rfCurve`) filling the preallocated `Nsim × (Nstep + 1)` matrix `S`.
3. If the model is not a `LevyProcess` and its prices scale with the forward, say so:
   `FinancialMonteCarlo.scales_with_forward(::MyModel) = true` (see [`FinancialMonteCarlo.scales_with_forward`](@ref)). Without it nothing
   is wrong, but a method that computes prices once for every market, as FinancialChebyshev.jl, accepts only the market it started from.

Reusing an engine for the random part is usually enough. For instance, Black-Scholes parametrised
by the variance instead of the volatility:

```@example extending
using FinancialMonteCarlo

struct BlackScholesVarianceProcess{num <: Number} <: FinancialMonteCarlo.LevyProcess
    v::num # variance
end

function FinancialMonteCarlo.simulate!(
    S,
    model::BlackScholesVarianceProcess,
    underlying::FinancialMonteCarlo.AbstractUnderlying,
    rfCurve::FinancialMonteCarlo.AbstractZeroRateCurve,
    mcConfig::FinancialMonteCarlo.AbstractMonteCarloConfiguration,
    T::Number,
)
    μ = rfCurve.r - underlying.d # risk neutral drift
    engine = FinancialMonteCarlo.GeometricBrownianMotion(sqrt(model.v), μ, underlying.S0)
    FinancialMonteCarlo.simulate!(S, engine, mcConfig, T)
    return nothing
end

model = BlackScholesVarianceProcess(0.04)
underlying = Underlying(100.0, 0.01)
mcConfig = MonteCarloConfiguration(10_000, 30)
pricer(model, underlying, ZeroRate(0.02), mcConfig, EuropeanOption(1.0, 100.0))
```

A model built on an engine inherits everything the engine supports: antithetic variates, Sobol
sequences, time dependent rates (`μ` above is a curve when `rfCurve` is one) and, with CUDA.jl
loaded, the GPU. Nothing else needs to be written.

A model that needs its own time stepping can still support all of them with a single
`simulate!` body, built on the hooks the built-in models use (see `src/02_models/models/paths.jl`):

- `step_drifts(μ, dt, Nstep)` and `drift_of_step(drifts, j)`: the drift of each step, a single
  number for a constant rate and a vector only for a curve;
- `path_sides(X, mcConfig)`: the paths to fill with the sign of their normal draws, all of them,
  or the two halves with antithetic variates;
- `draw_buffer(mcConfig, type, N)` and `draw_normals!(Z, mcConfig)`: buffers and normal draws on
  the device of the mode of the configuration (CPU, or GPU with `CudaMode`).

Sobol sequences draw path by path, so they need a separate method dispatching on
`FinancialMonteCarlo.SobolConfig`, a `MonteCarloConfiguration` with `SobolMC` sampling.

## A new payoff

1. Define a struct subtyping the payoff family (`EuropeanPayoff`, `PathDependentPayoff`,
   `AmericanPayoff`, ...), with the maturity in a field named `T`.
2. Implement `FinancialMonteCarlo.payout`: for European and American payoffs it takes the value
   of the underlying at one time, for path dependent payoffs the whole path.

The generic engine of the family takes care of picking the right time steps, discounting and,
for early exercise, of the Longstaff-Schwartz regression. A capped call:

```@example extending
struct CappedCall{num <: Number} <: FinancialMonteCarlo.EuropeanPayoff{num}
    T::num
    K::num
    cap::num
end

FinancialMonteCarlo.payout(ST::Number, p::CappedCall) = min(max(ST - p.K, zero(ST)), p.cap)

capped = CappedCall(1.0, 100.0, 10.0)
pricer(model, underlying, ZeroRate(0.02), mcConfig, capped)
```

The new payoff takes part in the contract algebra like the built-in ones:

```@example extending
position = 2.0 * capped - EuropeanOption(1.0, 110.0)
pricer(model, underlying, ZeroRate(0.02), mcConfig, position)
```

## A new pricing method

A method is a subtype of `FinancialMonteCarlo.AbstractMethod` with its own `pricer`, as those of FinancialFFT.jl and
VibratoMonteCarlo.jl. [Plans](@ref pricing-plans) work with it as they are: `solve` calls `pricer`. A method that computes
something it could reuse says what in up to four functions:

- `FinancialMonteCarlo.plan_structure(method, model, underlying, zero_rate)`: what stays when the model changes (nodes,
  an FFT plan, a dictionary of the sizes chosen for each maturity), a subtype of `FinancialMonteCarlo.AbstractPlanStructure`. It is
  a constant for every AD back-end;
- `FinancialMonteCarlo.plan_values(method, structure, model)`: what depends on the parameters of the model only, computed
  again by `with_model`, with their number type;
- `FinancialMonteCarlo.plan_price(model, underlying, zero_rate, method, structure, values, payoff)`: the price from them.
  The smiles of a surface are priced one after the other through it;
- `FinancialMonteCarlo.widen!(model, underlying, zero_rate, method, structure, payoff)`, for a method that chooses its
  sizes from a tolerance: whether they no longer meet it, after making them larger.

A midpoint rule for European options under Black-Scholes, whose nodes are kept by the plan:

```@example extending
struct MidpointMethod <: FinancialMonteCarlo.AbstractMethod
    N::Int
end
struct MidpointNodes <: FinancialMonteCarlo.AbstractPlanStructure
    z::Vector{Float64}
end
nodes(method::MidpointMethod) = [8 * (2 * i - 1 - method.N) / method.N for i = 1:method.N]

function midpoint_price(z, model, underlying, zero_rate, option)
    T = option.T
    rT = FinancialMonteCarlo.integral(zero_rate.r, T)
    dT = FinancialMonteCarlo.integral(underlying.d, T)
    S = @. underlying.S0 * exp(rT - dT - model.σ^2 * T / 2 + model.σ * sqrt(T) * z)
    payoff = @. exp(-z^2 / 2) * max(S - option.K, 0)
    return exp(-rT) * (z[2] - z[1]) / sqrt(2 * pi) * sum(payoff)
end

FinancialMonteCarlo.pricer(
    model::BlackScholesProcess,
    underlying::Underlying,
    zero_rate::ZeroRate,
    method::MidpointMethod,
    option::EuropeanOption,
) = midpoint_price(nodes(method), model, underlying, zero_rate, option)

FinancialMonteCarlo.plan_structure(method::MidpointMethod, model, underlying, zero_rate) =
    MidpointNodes(nodes(method))

FinancialMonteCarlo.plan_price(
    model,
    underlying,
    zero_rate,
    ::MidpointMethod,
    structure::MidpointNodes,
    values,
    option::EuropeanOption,
) = midpoint_price(structure.z, model, underlying, zero_rate, option)

plan = init(MidpointMethod(10_000), BlackScholesProcess(0.2), underlying, ZeroRate(0.02))
solve.(plan, [EuropeanOption(T, 100.0) for T in (0.5, 1.0)])
```

A `EuropeanOptionSurface` is priced a maturity at a time by default. A method that is faster with all the quotes in one call
adds a `pricer(model, underlying, zero_rate, method, surface::EuropeanOptionSurface)`, and `solve(plan, surface)` calls it: FinancialClosedForms.jl does so,
with one broadcast for the surface, one kernel on the GPU. It returns a price for each quote, in the order of `flatview(surface.K)`; `surface.maturity_of`
is the maturity of each. It computes the rates and the dividends of the maturities from the curves at every call: kept in the plan
structure they would be constants for the AD back-ends, and `with_market` would keep the old ones.

## Automatic differentiation friendliness

To keep dual numbers working:

- keep numeric fields parametric (`CappedCall` uses one shared parameter, the built-in structs one
  per field) so that they can hold dual numbers. One parameter per field is also faster when only one of them is a dual
  number, since the others stay plain floats;
- allocate with the number type returned by `FinancialMonteCarlo.price_type(inputs...)`, never `Float64`;
- validate in a named function marked `ChainRulesCore.@non_differentiable` and called directly (not in a
  `ChainRulesCore.@ignore_derivatives` block, whose closure Zygote traces at every call). The mark is for Zygote only: Enzyme and Mooncake go through the function,
  unless your package gives them a rule (`EnzymeRules.inactive`, `Mooncake.@zero_derivative`).

For [Enzyme](@ref enzyme) as well:

- draw scalar random numbers with `FinancialMonteCarlo.draw_uniform`, `draw_exponential` and
  `draw_normal`, which the extension marks inactive, rather than `rand(rng)`: Enzyme cannot analyse
  the scalar draws of the `MersenneTwister`;
- go through the paths of `FinancialMonteCarlo.path_sides` with `foreach`, not with a `for` loop
  over the tuple, whose iteration state Enzyme cannot type;
- avoid LAPACK factorizations (`lu`, `qr`) inside the simulation or the payoff, Enzyme has no rule
  for them.
