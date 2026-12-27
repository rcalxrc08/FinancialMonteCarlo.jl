```@raw html
<div class="fc-page-head">
<p class="fc-kicker"><span>Guide</span> Price, variance, confidence, Greeks</p>
```

# Metrics

Metrics are functions of a model, an underlying, a zero rate curve, a Monte Carlo configuration and a payoff.
They all accept a single payoff or a vector of payoffs (priced on the same paths), and most of
them also positions and portfolios.

```@raw html
</div>
```

| Metric | Returns |
|:--|:--|
| [`pricer`](@ref) | Monte Carlo estimate of the price |
| [`variance`](@ref) | variance of the discounted payoff per path: the variance of the price times `Nsim` (with `AntitheticMC`, from the averages of the antithetic pairs) |
| [`confinter`](@ref) | confidence interval of the price at a given level (default 99%); with `AntitheticMC` from the antithetic pairs, which are the independent samples, and not an error estimate with `SobolMC` |
| [`delta`](@ref) | sensitivity to the spot price, by bump and reprice |
| [`rho`](@ref) | sensitivity to the zero rate, by bump and reprice |
| [`FinancialMonteCarlo.distribution`](@ref) | simulated values of the underlying at a given time |

```julia
pricer(model, underlying, rfCurve, mcConfig, payoff)
pricer(model, underlying, rfCurve, mcConfig, [payoff_1, payoff_2])     # vector of prices
pricer(model, underlying, rfCurve, mcConfig, 2.0 * payoff_1 - payoff_2) # price of a position
variance(model, underlying, rfCurve, mcConfig, payoff)
confinter(model, underlying, rfCurve, mcConfig, payoff, 0.95)
delta(model, underlying, rfCurve, mcConfig, payoff, 1e-4)               # spot bump
rho(model, underlying, rfCurve, mcConfig, payoff, 1e-4)                 # rate bump
```

The bump and reprice greeks use the same seed for the base and the bumped prices, so the Monte
Carlo noise largely cancels. Without a bump they take `1e-7`; where the prices are not `Float64` but of another float type `T`,
`S0 * sqrt(eps(T))` for the spot and `sqrt(eps(T))` for the rate. Both prices are computed in the same type, so
`Float32` inputs give `Float32` greeks. For exact pathwise derivatives, use dual numbers instead, see
[Automatic differentiation](@ref autodiff). For a binary or a barrier option pass a bump of about 1% of the input: with the
default one no path crosses the strike or the barrier, and the result misses that part of the sensitivity
([Bump and reprice](../theory/estimator.md#Bump-and-reprice)).

For a market data set and a portfolio, [`delta`](@ref) takes the name of the underlying to bump:

```julia
delta(market, rfCurve, mcConfig, portfolio, "ENI")
```

## [Pricing plans](@id pricing-plans)

A plan is a method set up for a model and its market. [`init`](@ref) builds it, before any payoff is known, and
[`solve`](@ref) prices payoffs with it, the same prices as [`pricer`](@ref):

```@example plans
using FinancialMonteCarlo
model, underlying, rfCurve = BlackScholesProcess(0.2), Underlying(100.0, 0.01), ZeroRate(0.02)
mcConfig, call = MonteCarloConfiguration(10_000, 30), EuropeanOption(1.0, 100.0)

plan = init(mcConfig, model, underlying, rfCurve)
solve(plan, call) == pricer(model, underlying, rfCurve, mcConfig, call)
```

[`with_model`](@ref) and [`with_market`](@ref) return a plan for other parameters or another market, sharing what does not
depend on them, and leave the first plan as it is. The new model holds any number type, so a plan is
differentiated by every back-end like a price:

```@example plans
solve(with_model(plan, BlackScholesProcess(0.3)), call)
```

What this saves depends on the method. The Monte Carlo methods of this package keep nothing in their plans yet: `solve`
costs what `pricer` does. The Fourier methods of FinancialFFT.jl keep the grids they choose from a tolerance, their FFT
plans and the characteristic exponent of a Lévy model, which all the maturities share. Code written on plans gets the
savings with the methods that have them: this is what a calibration does, thousands of models on the same payoffs.

`init` and `solve` are the functions of CommonSolve.jl, those of the SciML packages: loading both
FinancialMonteCarlo and StochasticDiffEq does not make the names ambiguous. To write a method with a plan of its own,
see [A new pricing method](@ref).

See [Metrics](@ref api-metrics) in the API reference.
