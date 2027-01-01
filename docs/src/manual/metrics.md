# Compute prices, errors and deltas

These functions take the same five arguments: the model, the asset, the rate, the configuration and the contract.

- [`pricer`](@ref): the price
- [`confinter`](@ref): an interval that contains the price with a given probability, 99% if you do not choose
- [`variance`](@ref): the variance of one path. Divide it by the number of paths for the variance of the price
- [`delta`](@ref) and [`rho`](@ref): the sensitivity to the spot and to the rate, from a second simulation
- [`FinancialMonteCarlo.distribution`](@ref): the simulated values of the asset at a date

```@example metrics
using FinancialMonteCarlo
model, und, rate = BlackScholesProcess(0.2), Underlying(100.0, 0.01), ZeroRate(0.02)
mc = MonteCarloConfiguration(100_000, 50; sampling = AntitheticMC())
option = AsianFixedStrikeOption(1.0, 100.0)
(price = pricer(model, und, rate, mc, option),
    interval = confinter(model, und, rate, mc, option, 0.95))
```

The interval measures the error of a finite number of paths. It does not contain the error of the time steps, and with `SobolMC` it is not an error estimate.

## Several contracts on the same paths

Pass a vector for a price each, or a sum for the price of the whole. Both need one simulation:

```@example metrics
call, put = EuropeanOption(1.0, 100.0), EuropeanOption(1.0, 100.0, false)
(each = pricer(model, und, rate, mc, [call, put]),
    straddle = pricer(model, und, rate, mc, call + put))
```

The interval of a sum takes into account that its contracts move together. [Price a portfolio](../tutorials/portfolios.md) goes on from here.

## Delta and rho

`delta` moves the spot, prices again on the same random numbers, and divides the difference by the move:

```@example metrics
(delta = delta(model, und, rate, mc, option), rho = rho(model, und, rate, mc, option))
```

!!! warning "For a barrier or a binary option, choose the move yourself"
    The default move is tiny. No path crosses the barrier or the strike for so small a move, and the result misses that part of the sensitivity. Pass about 1% of the spot as the last argument:

```@example metrics
using FinancialToolbox: blsbin
using DualNumbers
binary = BinaryEuropeanOption(1.0, 100.0)
(default = delta(model, und, rate, mc, binary),
    one_percent = delta(model, und, rate, mc, binary, 1.0),
    formula = blsbin(dual(100.0, 1.0), 100.0, 0.02, 1.0, 0.2, 0.01).epsilon)
```

[Bump and reprice](../theory/estimator.md#Bump-and-reprice) explains why, and how to choose the move.

For the other inputs, for exact derivatives along the paths, or for many of them at once, see [Differentiate a price](autodiff.md).

## [Many models on the same contract](@id pricing-plans)

A calibration prices the same contracts with thousands of parameters. Write such code with a plan: [`init`](@ref) prepares the method, [`solve`](@ref) prices, and [`with_model`](@ref) or [`with_market`](@ref) change the parameters or the market.

```@example metrics
plan = init(mc, model, und, rate)
solve(plan, option)
```

```@example metrics
solve(with_model(plan, BlackScholesProcess(0.3)), option)
```

A simulation has nothing to keep between two calls, so here `solve` takes the same time as `pricer`. The Fourier methods of FinancialFFT.jl do keep their grids, and the same code is then faster. To give a plan to a method of your own, see [A new pricing method](../extending.md#A-new-pricing-method).

[Metrics](@ref api-metrics) in the API has every signature.
