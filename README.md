# FinancialMonteCarlo.jl <img src="etc/logo.png" width="40">

[![](https://img.shields.io/badge/docs-stable-blue.svg)](https://rcalxrc08.github.io/FinancialMonteCarlo.jl/stable/)
[![](https://img.shields.io/badge/docs-dev-blue.svg)](https://rcalxrc08.github.io/FinancialMonteCarlo.jl/)
[![CI](https://github.com/rcalxrc08/FinancialMonteCarlo.jl/actions/workflows/CI.yml/badge.svg?branch=master)](https://github.com/rcalxrc08/FinancialMonteCarlo.jl/actions/workflows/CI.yml)
[![codecov](https://codecov.io/gh/rcalxrc08/FinancialMonteCarlo.jl/branch/master/graph/badge.svg)](https://codecov.io/gh/rcalxrc08/FinancialMonteCarlo.jl)
[![Aqua QA](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)

FinancialMonteCarlo.jl prices equity derivatives by Monte Carlo. It has models from Black–Scholes to Heston and jumps, and contracts from a forward to an American option. Every model works with every contract, and every price can be differentiated.

```julia
using FinancialMonteCarlo

model = HestonProcess(0.3, 0.2, 0.0, 1.5, -0.7, 0.04)   # random volatility
und = Underlying(100.0, 0.01)                           # spot, dividend yield
rate = ZeroRate(0.02)
option = BarrierOptionDownOut(1.0, 100.0, 85.0)         # a call, lost below 85
mc = MonteCarloConfiguration(50_000, 250)               # paths, time steps

pricer(model, und, rate, mc, option)
confinter(model, und, rate, mc, option)                 # its 99% interval
```

To change the model, the contract or the method, change its argument.

## Install

You need Julia 1.10 or later:

```julia-repl
pkg> add FinancialMonteCarlo
```

## What it does

- **Models:** Black–Scholes, Bachelier, Heston, Merton, Kou, Variance Gamma, Normal Inverse Gaussian, lognormal mixtures, any of these shifted, correlated Black–Scholes, and any SDE of StochasticDiffEq.jl. [Choose a model](https://rcalxrc08.github.io/FinancialMonteCarlo.jl/stable/manual/models/)
- **Contracts:** European, binary, barrier, Asian, Bermudan, American, baskets, smiles and surfaces, and any combination of them. [Choose a payoff](https://rcalxrc08.github.io/FinancialMonteCarlo.jl/stable/manual/payoffs/)
- **Derivatives:** in any input, through the simulation, with DualNumbers, ForwardDiff, Enzyme or Mooncake. [Differentiate a price](https://rcalxrc08.github.io/FinancialMonteCarlo.jl/stable/manual/autodiff/)
- **Smaller errors in the same time:** antithetic and Sobol sampling, control variates, threads, processes and GPUs
- **Your own models and contracts**, with a type and a function. [Extend the package](https://rcalxrc08.github.io/FinancialMonteCarlo.jl/stable/extending/)

The derivative of a simulated price is wrong for barrier and binary options, and in the intensity of the jumps of Merton and Kou. The documentation says what to use instead.

## Other packages with the same `pricer`

- [FinancialFFT.jl](https://github.com/rcalxrc08/FinancialFFT.jl): European options by Fourier methods, without simulation error
- [FinancialClosedForms.jl](https://github.com/rcalxrc08/FinancialClosedForms.jl): European options in the models that have a formula
- [VibratoMonteCarlo.jl](https://github.com/rcalxrc08/VibratoMonteCarlo.jl): Monte Carlo sensitivities that stay right when the payoff jumps
- [FinancialChebyshev.jl](https://github.com/rcalxrc08/FinancialChebyshev.jl): a polynomial in place of a slow pricer
- [FinancialCalibrator.jl](https://github.com/rcalxrc08/FinancialCalibrator.jl): fits a model to implied volatilities

The [documentation](https://rcalxrc08.github.io/FinancialMonteCarlo.jl/stable/) starts with a [tutorial](https://rcalxrc08.github.io/FinancialMonteCarlo.jl/stable/tutorials/getting_started/).
