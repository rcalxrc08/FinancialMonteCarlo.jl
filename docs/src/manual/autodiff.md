# [Differentiate a price](@id autodiff)

Every input of a price can be differentiated: the spot, the rates, the dividends, the parameters of the model, the strike and the maturity. The package runs the simulation on the numbers of a differentiation package, and the derivative follows each path.

## When the derivatives are wrong

A derivative along the paths sees how each path moves. It does not see an event that happens on more or fewer paths. No error message appears in these cases:

- **Barrier and binary options, in every input.** The paths that cross the level are missed. The derivative of a binary option is exactly zero. Use [`delta`](@ref) with [a move of about 1%](metrics.md#Delta-and-rho), or [VibratoMonteCarlo.jl](https://rcalxrc08.github.io/VibratoMonteCarlo.jl/) for a binary option
- **Merton and Kou, in the intensity `λ` and in the maturity.** The number of jumps does not follow the input. The derivative in `λ` can be wrong by a factor of two. The other parameters are right
- **Heston, when ``2κθ`` is much smaller than ``σ^2``.** The [simulation itself](models.md#Heston) needs more time steps
- **Second derivatives, such as a gamma.** They can be computed, and are seldom useful: for a call the result is zero

The derivatives of a call in the Merton model show this. The one in `σ` is right, and the one in `λ` is more than twice the exact value:

```@example autodiff
using FinancialMonteCarlo, DualNumbers
und, rate, call = Underlying(100.0, 0.01), ZeroRate(0.02), EuropeanOption(1.0, 100.0)
mc = MonteCarloConfiguration(100_000, 10; sampling = AntitheticMC())
merton(σ, λ) = pricer(MertonProcess(σ, λ, -0.1, 0.15), und, rate, mc, call)
(σ = merton(dual(0.2, 1.0), 1.0).epsilon, λ = merton(0.2, dual(1.0, 1.0)).epsilon)
```

The exact values come from a Fourier method, which has no paths:

```julia
using FinancialFFT, ForwardDiff
merton(x) = pricer(MertonProcess(x[1], x[2], -0.1, 0.15), und, rate, CosMethod(1e-7), call)
ForwardDiff.gradient(merton, [0.2, 1.0])   # 30.778, 2.112
```

To test a derivative of your own, compute it for a European option and compare it with [FinancialFFT.jl](https://rcalxrc08.github.io/FinancialFFT.jl/) in this way.

## Which package

- **One input**: DualNumbers, or ForwardDiff
- **Up to a few dozen inputs**: ForwardDiff
- **More inputs, such as the points of a curve or the quotes of a calibration**: Enzyme or Mooncake in reverse mode. Their time does not grow with the number of inputs
- **With [threads or processes](configuration.md#Use-threads,-processes-or-a-GPU)**: ForwardDiff or DualNumbers
- **On a GPU**: ForwardDiff, or Mooncake in reverse mode

ForwardDiff works in all these cases, so start with it.

ReverseDiff and TaylorSeries work too, but are much slower. Zygote does not support code that changes arrays, so it cannot differentiate a simulation. It does differentiate the constructors of the models, [`with_parameters`](@ref) and the curves, which is what a calibration with another pricing method needs.

These are the times for four derivatives of a small simulation. All three packages take a few times the price:

![Time of a price and of its gradient in four inputs with ForwardDiff, Enzyme and Mooncake, for three models](../assets/figures/gradient-light.svg)![Time of a price and of its gradient in four inputs with ForwardDiff, Enzyme and Mooncake, for three models](../assets/figures/gradient-dark.svg)

```@example autodiff
Main.DocumentationFigures.gradient_note()  # hide
```

Enzyme and Mooncake also need one or two minutes to compile the first derivative, and ForwardDiff some seconds.

## Dual numbers

Put a dual number with derivative one in the input. The result has the price and its derivative:

```@example autodiff
pricer(BlackScholesProcess(0.2), Underlying(dual(100.0, 1.0), 0.01), rate, mc, call)
```

## ForwardDiff

Write the price as a function of a vector. These are the derivatives in the volatility, the spot and the rate:

```julia
using ForwardDiff
function price(x)
    return pricer(BlackScholesProcess(x[1]), Underlying(x[2], 0.01), ZeroRate(x[3]), mc, call)
end
ForwardDiff.gradient(price, [0.2, 100.0, 0.02])
```

## Mooncake

```julia
using Mooncake
x = [0.2, 100.0, 0.02]
cache = Mooncake.prepare_gradient_cache(price, x)   # slow, once
value, (_, gradient) = Mooncake.value_and_gradient!!(cache, price, x)
```

The next call with the same `cache` writes over `gradient`. Use `copy(gradient)` to keep it.

## [Enzyme](@id enzyme)

```julia
using Enzyme
gradient = Enzyme.gradient(Enzyme.Reverse, Enzyme.Const(price), x)[1]
```

If you get an `EnzymeRuntimeActivityError`, use `Enzyme.set_runtime_activity(Enzyme.Reverse)` in place of `Enzyme.Reverse`. It happens with `SobolMC` and the default generator, and with Julia 1.10.

Enzyme cannot differentiate a [combination](payoffs.md#Combinations) of contracts of different types, such as a European and an Asian option. Price them one by one and add the prices, or use ForwardDiff.

## [The random time of Variance Gamma and NIG](@id subordinator_derivatives)

In these two models the parameter `κ` and the maturity change the law of a random time. The derivative of its draws is not that of the code that draws them, so the package computes it from the law ([theorem](../theory/schemes.md#Derivatives-through-a-random-increment)). What this means for you:

- ForwardDiff, ReverseDiff, Mooncake and Enzyme give the right derivative in `κ` and in the maturity
- DualNumbers and HyperDualNumbers give a `MethodError` for these two inputs, and work for the others
- The derivative takes longer than the draw, mostly for Variance Gamma
- ForwardDiff goes up to the second derivative

For a [`FinancialMonteCarlo.SubordinatedBrownianMotion`](@ref) with a law of your own, forward mode and dual numbers work if the code that draws from the law is smooth in its parameters, as for `Exponential`, `LogNormal` and `Weibull`. For other laws the derivative in these parameters is an `ArgumentError`, or `NaN` in reverse mode. Do not use the reverse mode of Enzyme for the parameters of `LogNormal`: it is not reliable.
