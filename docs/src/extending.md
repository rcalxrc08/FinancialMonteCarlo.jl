# Extend the package

You can add a payoff, a model or a pricing method with a struct and one or two functions. Everything else then works with it: the errors, the samplings, the combinations and the derivatives.

## A new payoff

Define a type with the maturity in a field `T`, and a method of `payout` that says what it pays:

```@example extending
using FinancialMonteCarlo

struct CappedCall{N <: Number} <: FinancialMonteCarlo.EuropeanPayoff{N}
    T::N
    K::N
    cap::N
end

FinancialMonteCarlo.payout(S::Number, p::CappedCall) = clamp(S - p.K, zero(S), p.cap)

model, underlying, rate = BlackScholesProcess(0.2), Underlying(100.0, 0.01), ZeroRate(0.02)
mc = MonteCarloConfiguration(10_000, 30)
capped = CappedCall(1.0, 100.0, 10.0)
pricer(model, underlying, rate, mc, 2.0 * capped - EuropeanOption(1.0, 110.0))
```

The family that the type belongs to decides what `payout` receives:

- `EuropeanPayoff`: the price at maturity
- `PathDependentPayoff`: the values of the whole path
- `AmericanPayoff`: the price at the moment of the exercise. The package finds the moment

The package discounts the payment and finds the time step of the maturity.

## A new model

Define a type with the parameters, and a method of `simulate!` that fills the matrix of the paths, one row for each path. The spot, the dividends and the rate are arguments, never fields of the model. The random part is often one of the [engines](#Engines), and then the model is short. This is Black–Scholes written with the variance:

```@example extending
struct BlackScholesVarianceProcess{num <: Number} <: FinancialMonteCarlo.LevyProcess
    v::num # variance
end

function FinancialMonteCarlo.simulate!(
    S,
    model::BlackScholesVarianceProcess,
    underlying::FinancialMonteCarlo.AbstractUnderlying,
    rate::FinancialMonteCarlo.AbstractZeroRateCurve,
    mc::FinancialMonteCarlo.AbstractMonteCarloConfiguration,
    T::Number,
)
    μ = rate.r - underlying.d # risk neutral drift
    engine = FinancialMonteCarlo.GeometricBrownianMotion(sqrt(model.v), μ, underlying.S0)
    FinancialMonteCarlo.simulate!(S, engine, mc, T)
    return nothing
end

pricer(BlackScholesVarianceProcess(0.04), underlying, rate, mc, EuropeanOption(1.0, 100.0))
```

Such a model has all that the engine has: antithetic and Sobol sampling, rates from a curve, and the GPU. To check it, price a [`Forward`](@ref): its price does not depend on the model.

The type above the model is a promise to the pricing methods:

- `FinancialMonteCarlo.LevyProcess`: the moves of the log-price in different time steps are independent, and have the same law if the steps are equal. Other packages rely on it
- `FinancialMonteCarlo.SingleNameProcess`: no promise, for any other model of one asset
- `FinancialMonteCarlo.MultivariateProcess`: several assets

If the model is not a `LevyProcess`, and multiplying the spot by a number multiplies every simulated price by it, say so with `FinancialMonteCarlo.scales_with_forward(::MyModel) = true`. Without it the prices are right, but FinancialChebyshev.jl cannot move them to another market ([`FinancialMonteCarlo.scales_with_forward`](@ref)).

### Engines

An engine is a random process without rates and dividends:

- [`FinancialMonteCarlo.BrownianMotion`](@ref)`(σ, μ)`: ``X_t = μ t + σ W_t``
- [`FinancialMonteCarlo.GeometricBrownianMotion`](@ref)`(σ, μ, x0)`: ``dX_t = μ X_t\,dt + σ X_t\,dW_t``
- [`FinancialMonteCarlo.SubordinatedBrownianMotion`](@ref)`(σ, μ, θ, subordinator)`: ``X_{t+Δt} = X_t + μ\,Δt + θ\,Δτ + σ\sqrt{Δτ}\,Z``, with ``Δτ`` drawn from `subordinator`, any continuous `Distribution`. With it a new Lévy model needs only that law and its drift

The drift ``μ`` is a number or a curve.

### A time step of your own

If no engine fits, write the loop over the steps in `simulate!`. These functions make the same loop work for antithetic sampling, for curves and on the GPU. `HestonProcess` in `src/02_models/models/heston.jl` uses all of them:

- `step_drifts(μ, dt, Nstep)` and `drift_of_step(drifts, j)`: the drift of each step
- `path_sides(X, mc)`: the paths to fill, each group with the sign of its random numbers
- `draw_buffer(mc, type, N)` and `draw_normals!(Z, mc)`: normal random numbers, on the right device

Sobol sampling needs a method of its own, for a configuration of type `FinancialMonteCarlo.SobolConfig`.

## A new pricing method

A method is a subtype of `FinancialMonteCarlo.AbstractMethod` with its own method of `pricer`, as in FinancialFFT.jl and VibratoMonteCarlo.jl. [Plans](@ref pricing-plans) work with it at once. If the method computes something that it can use again, tell the plan with up to four functions:

- `FinancialMonteCarlo.plan_structure(method, model, underlying, zero_rate)`: what stays when the model changes, such as a grid. It is a subtype of `FinancialMonteCarlo.AbstractPlanStructure`, and a constant for every differentiation package
- `FinancialMonteCarlo.plan_values(method, structure, model)`: what depends only on the parameters of the model. `with_model` computes it again
- `FinancialMonteCarlo.plan_price(model, underlying, zero_rate, method, structure, values, payoff)`: the price, from the two above
- `FinancialMonteCarlo.widen!(model, underlying, zero_rate, method, structure, payoff)`: for a method with an error tolerance. It makes the grids larger if they are too small, and returns whether it did

This method integrates the price of a European option in Black–Scholes with the midpoint rule, and its plan keeps the points:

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

plan = init(MidpointMethod(10_000), BlackScholesProcess(0.2), underlying, rate)
solve.(plan, [EuropeanOption(T, 100.0) for T in (0.5, 1.0)])
```

A surface is priced one maturity at a time. If your method is faster with all the quotes in one call, add a method of `pricer` for a [`EuropeanOptionSurface`](@ref), and `solve` uses it. It returns a price for each quote, in the order of `flatview(surface.K)`, and `surface.maturity_of` has the maturity of each. Compute the discount factors inside it, and do not keep them in the structure: there they would have no derivative, and `with_market` would use the old ones.

## Keep it differentiable

A new type works with dual numbers and ForwardDiff if you follow three rules:

- give a type parameter to the numeric fields, as `N` in `CappedCall`, never `Float64`. With one parameter for each field it is faster
- create arrays of the type `FinancialMonteCarlo.price_type(inputs...)`, never of `Float64`
- put the checks of the arguments in a function of their own, marked `ChainRulesCore.@non_differentiable`, for Zygote

A field that is not a number, an array or tuple of numbers, a curve, a distribution or a model also needs a method of `FinancialMonteCarlo.number_type`.

For [Enzyme](@ref enzyme), three more:

- draw single random numbers with `FinancialMonteCarlo.draw_uniform`, `draw_exponential` and `draw_normal`, not with `rand(rng)`
- go through `path_sides` with `foreach`, not with a `for` loop
- do not call matrix factorizations such as `lu` and `qr`
