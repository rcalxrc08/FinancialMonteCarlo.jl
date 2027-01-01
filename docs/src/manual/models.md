# Choose a model

Start from what the model must reproduce. You can change it later: the contracts and the rest of the code stay the same.

- **One volatility for every strike**: [Black–Scholes](#Black–Scholes). Start here to test a contract
- **Implied volatility that changes with the strike and the maturity**: [Heston](#Heston), where the volatility is random
- **Sudden falls, or a strong smile at short maturities**: [Merton](#Merton) or [Kou](#Kou), which add jumps to Black–Scholes
- **A smile with only three parameters and an exact simulation**: [Variance Gamma](#Variance-Gamma) or [Normal Inverse Gaussian](#Normal-Inverse-Gaussian)
- **A smile whose European options have a formula**: a [lognormal mixture](#Lognormal-mixture), [shifted](#Shifted-models) to give it a slope
- **Prices that can be negative**: [Bachelier](#Bachelier)
- **Several assets together**: [Correlated Black–Scholes](#Correlated-Black–Scholes)
- **A model that is not here**: [Use an SDE as a model](diffeq.md) or [Extend the package](../extending.md)

Each panel has the implied volatility of a model at one year, with the parameters of its card. The grey line is Black–Scholes with a volatility of 20%.

![Implied volatility by strike in six models: Heston, Merton, Kou, Variance Gamma, Normal Inverse Gaussian and the shifted lognormal mixture](../assets/figures/smiles-light.svg)![Implied volatility by strike in six models: Heston, Merton, Kou, Variance Gamma, Normal Inverse Gaussian and the shifted lognormal mixture](../assets/figures/smiles-dark.svg)

To get the parameters from market quotes, use [FinancialCalibrator.jl](https://rcalxrc08.github.io/FinancialCalibrator.jl/). Every example here uses this asset and this rate:

```@example models
using FinancialMonteCarlo
und, rate = Underlying(100.0, 0.01), ZeroRate(0.02)
mc = MonteCarloConfiguration(100_000, 50; sampling = AntitheticMC())
call = EuropeanOption(1.0, 110.0)
nothing # hide
```

## How to read the cards

The formulas are for the log-return ``X_t = \log(S_t / S_0)``, with ``μ_t = r_t - d_t`` the rate minus the dividend yield. The drift is always the one that makes the forward right, and the package computes it ([proof](../theory/pricing.md)). A parameter outside its limits is a `DomainError`.

**Exact simulation** means that the paths have the law of the model at every time step, so a European option needs one step. The other models use an Euler scheme and need more steps ([From a model to its paths](../theory/schemes.md)).

## Black–Scholes

```math
dX_t = \left(μ_t - \frac{σ^2}{2}\right) dt + σ\,dW_t
```

```@example models
pricer(BlackScholesProcess(0.2), und, rate, mc, call)
```

| `BlackScholesProcess(σ)` | Meaning | Limits |
|:--|:--|:--|
| `σ` | volatility | ``σ > 0`` |

Exact simulation. European, binary and barrier options have formulas in [FinancialToolbox.jl](https://rcalxrc08.github.io/FinancialToolbox.jl/).

## Heston

The variance ``v`` is random. It goes back to its long-term level, and moves together with the price:

```math
dX_t = \left(μ_t - \frac{v_t}{2}\right) dt + \sqrt{v_t}\,dW_t, \qquad
dv_t = κ^*(θ^* - v_t)\,dt + σ \sqrt{v_t}\,dZ_t, \qquad
d\langle W, Z\rangle_t = ρ\,dt
```

with ``v_0 = σ_0^2``, ``κ^* = κ + λ`` and ``θ^* = κθ / (κ + λ)``.

```@example models
pricer(HestonProcess(0.3, 0.2, 0.0, 1.5, -0.7, 0.04), und, rate, mc, call)
```

| `HestonProcess(σ, σ₀, λ, κ, ρ, θ)` | Meaning | Limits |
|:--|:--|:--|
| `σ` | volatility of the variance | ``σ > 0`` |
| `σ₀` | volatility today | ``σ_0 > 0`` |
| `λ` | market price of volatility risk; 0 if the parameters come from option prices | ``κ + λ ≠ 0`` |
| `κ` | speed of return to the long-term variance | |
| `ρ` | correlation of price and variance; below zero, low strikes have a higher volatility | ``-1 ≤ ρ ≤ 1`` |
| `θ` | long-term variance, a squared volatility | |

!!! warning "When 2κθ is much smaller than σ²"
    The variance then often reaches zero, and the Euler scheme is wrong by up to 10% of the price. The derivative in `σ` can have the wrong sign. Models fitted to an equity index are often in this case. Compare the price of a European option with FinancialFFT.jl before you trust an exotic, and add time steps.

## Merton

Black–Scholes plus normal jumps of the log-price, at random times:

```math
dX_t = \left(μ_t - \frac{σ^2}{2} - λ\left(e^{μ_J + σ_J^2/2} - 1\right)\right) dt + σ\,dW_t + dJ_t, \qquad
J_t = \sum_{i=1}^{N_t} Y_i, \quad Y_i \sim \mathcal{N}(μ_J, σ_J^2)
```

with ``N_t`` a Poisson process of intensity ``λ``.

```@example models
pricer(MertonProcess(0.2, 1.0, -0.1, 0.15), und, rate, mc, call)
```

| `MertonProcess(σ, λ, μ_jump, σ_jump)` | Meaning | Limits |
|:--|:--|:--|
| `σ` | volatility between the jumps | ``σ > 0`` |
| `λ` | average number of jumps in a year | ``λ > 0`` |
| `μ_jump` | mean of a jump of the log-price | |
| `σ_jump` | standard deviation of a jump | ``σ_J > 0`` |

Exact simulation, jumps included. The derivative of a simulated price in `λ` and in the maturity is wrong, see [Differentiate a price](autodiff.md#When-the-derivatives-are-wrong).

## Kou

As Merton, with a size of its own for the jumps up and for the jumps down, both exponential:

```math
dX_t = \left(μ_t - \frac{σ^2}{2} - λ\left(\frac{p λ_+}{λ_+ - 1} + \frac{(1 - p) λ_-}{λ_- + 1} - 1\right)\right) dt + σ\,dW_t + dJ_t
```

```math
J_t = \sum_{i=1}^{N_t} Y_i, \qquad Y_i = \begin{cases} +\text{Exp}(λ_+) & \text{with probability } p \\ -\text{Exp}(λ_-) & \text{with probability } 1 - p \end{cases}
```

with ``N_t`` a Poisson process of intensity ``λ``.

```@example models
pricer(KouProcess(0.2, 1.0, 0.4, 10.0, 8.0), und, rate, mc, call)
```

| `KouProcess(σ, λ, p, λ₊, λ₋)` | Meaning | Limits |
|:--|:--|:--|
| `σ` | volatility between the jumps | ``σ > 0`` |
| `λ` | average number of jumps in a year | ``λ > 0`` |
| `p` | probability that a jump is up | ``0 ≤ p ≤ 1`` |
| `λ₊` | the mean jump up is ``1/λ_+`` | ``λ_+ > 1`` |
| `λ₋` | the mean jump down is ``1/λ_-`` | ``λ_- > 0`` |

Exact simulation. The derivative in `λ` and in the maturity is wrong, as for Merton.

## Variance Gamma

A Brownian motion with drift ``θ`` and volatility ``σ``, read at a random time ``G`` that moves on average as the calendar:

```math
dX_t = (μ_t + ω)\,dt + θ\,dG_t + σ\,dW_{G_t}
```

```math
G_{t + h} - G_t \sim \text{Gamma}\left(\frac{h}{κ}, κ\right), \qquad
ω = \frac{1}{κ} \log\left(1 - \frac{σ^2 κ}{2} - θκ\right)
```

```@example models
pricer(VarianceGammaProcess(0.2, -0.1, 0.2), und, rate, mc, call)
```

| `VarianceGammaProcess(σ, θ, κ)` | Meaning | Limits |
|:--|:--|:--|
| `σ` | volatility in the random time | ``σ > 0`` |
| `θ` | slope of the smile; below zero, low strikes have a higher volatility | ``1 - σ^2 κ / 2 - θ κ > 0`` |
| `κ` | variance of the random time; a larger value bends the smile more | ``κ > 0`` |

Exact simulation.

## Normal Inverse Gaussian

The same construction, with an inverse Gaussian random time ``I``:

```math
dX_t = (μ_t + ω)\,dt + θ\,dI_t + σ\,dW_{I_t}
```

```math
I_{t + h} - I_t \sim \text{InverseGaussian}\left(h, \frac{h^2}{κ}\right), \qquad
ω = \frac{1}{κ}\left(\sqrt{1 - σ^2 κ - 2θκ} - 1\right)
```

```@example models
pricer(NormalInverseGaussianProcess(0.2, -0.1, 0.2), und, rate, mc, call)
```

| `NormalInverseGaussianProcess(σ, θ, κ)` | Meaning | Limits |
|:--|:--|:--|
| `σ` | volatility in the random time | ``σ > 0`` |
| `θ` | slope of the smile | ``1 - σ^2 κ - 2θκ > 0`` |
| `κ` | variance of the random time | ``κ > 0`` |

Exact simulation. It is faster than Variance Gamma, and much faster when you differentiate in `κ`.

## Lognormal mixture

The model of Brigo and Mercurio: at every date the law of the price is a weighted average of Black–Scholes laws with volatilities ``η_i``.

```math
dX_t = \left(μ_t - \frac{σ^2(t, X_t)}{2}\right) dt + σ(t, X_t)\,dW_t, \qquad
σ^2(t, x) = \frac{\sum_{i=1}^n λ_i η_i^2\, p_i(t, x)}{\sum_{i=1}^n λ_i\, p_i(t, x)}
```

where ``p_i(t, \cdot)`` is the density of ``X_t`` in Black–Scholes with volatility ``η_i``.

```@example models
mixture = LogNormalMixture((0.15, 0.3), (0.6,))   # weights 0.6 and 0.4
pricer(mixture, und, rate, mc, call)
```

| `LogNormalMixture(η, λ)` | Meaning | Limits |
|:--|:--|:--|
| `η` | tuple of the volatilities | all positive |
| `λ` | tuple of the weights, without the last one, which is the rest to 1 | positive, sum at most 1 |

A European option is worth the same weighted average of Black–Scholes prices ([proof](../theory/pricing.md#Stochastic-and-local-volatility)), and [FinancialClosedForms.jl](https://rcalxrc08.github.io/FinancialClosedForms.jl/) computes it. The simulation uses an Euler scheme: the further the volatilities are from each other, the more steps it needs. With 50 steps the error of a European option on a spot of 100 is about 0.01 for volatilities of 15% and 30%, and some tenths for 10% and 50%.

## Shifted models

Any model for one asset, plus a fixed part that grows with the forward:

```math
\frac{S_t}{S_0} = (1 - α)\, e^{Y_t} + α\, e^{\int_0^t μ_s\,ds}
```

where ``Y`` is the log-return of `model`.

```@example models
pricer(ShiftedProcess(mixture, -0.3), und, rate, mc, call)
```

| `ShiftedProcess(model, α)` | Meaning | Limits |
|:--|:--|:--|
| `model` | the model to shift | |
| `α` | the shift, a fraction of the spot | ``α < 1`` |

A negative `α` gives low strikes a higher volatility, as in equities, and the price can go below zero. A positive one does the opposite. The forward does not change. A call on the shifted model is a call on `model` with another strike ([proof](../theory/pricing.md#Shifted-models)), so if `model` has a formula, the shifted one has it too.

## Bachelier

The price itself moves like a Brownian motion, so it can be negative:

```math
S_t = e^{\int_0^t μ_s\,ds} \left(S_0 + σ W_t\right)
```

```@example models
pricer(BachelierProcess(20.0), und, rate, mc, call)
```

| `BachelierProcess(σ)` | Meaning | Limits |
|:--|:--|:--|
| `σ` | volatility in units of the price: 20 for a spot of 100 is close to 20% | ``σ > 0`` |

Exact simulation. ``S_T`` is normal, with mean the forward ``F = S_0 e^{\int_0^T μ}`` and standard deviation ``v = σ \sqrt{T} e^{\int_0^T μ}``. So a call is worth

```math
e^{-\int_0^T r} \left[(F - K)\,Φ\!\left(\frac{F - K}{v}\right) + v\,φ\!\left(\frac{F - K}{v}\right)\right] .
```

## Correlated Black–Scholes

One Black–Scholes model for each asset, with correlated Brownian motions:

```math
dX^i_t = \left(μ^i_t - \frac{σ_i^2}{2}\right) dt + σ_i\,dW^i_t, \qquad d⟨W^i, W^j⟩_t = ρ_{ij}\,dt
```

```@example models
basket_model = MultivariateBlackScholesProcess(
    BlackScholesProcess(0.2), BlackScholesProcess(0.3), 0.5)
both = (und, Underlying(50.0))
pricer(basket_model, both, rate, mc, EuropeanOptionND(1.0, 150.0))
```

For more than two assets, give the matrix of the correlations first, `MultivariateBlackScholesProcess(ρ, model_1, model_2, model_3)`, or only numbers, `MultivariateBlackScholesProcess((σ_1, σ_2, σ_3), (ρ_12, ρ_13, ρ_23))`. The matrix must be positive definite.

Exact simulation, so barriers and early exercise are right too, on one asset or on the basket. [Price a portfolio](../tutorials/portfolios.md#Several-assets-together) shows how to use it. An option to exchange one asset for another has a formula ([proof](../theory/pricing.md#Two-assets)).

## Look at the paths

[`simulate`](@ref) gives the paths themselves, one for each row. The first column is the spot today:

```@example models
paths = simulate(BlackScholesProcess(0.2), und, rate, MonteCarloConfiguration(4, 3), 1.0)
```

## Read and change the parameters

[`get_parameters`](@ref) gives the parameters by name, and [`with_parameters`](@ref) a new model with some of them changed. Code written with these two works for every model:

```@example models
heston = HestonProcess(0.3, 0.2, 0.0, 1.5, -0.7, 0.04)
with_parameters(heston, (ρ = -0.5, κ = 2.0))
```

An optimizer wants a vector. [`FinancialMonteCarlo.parameter_vector`](@ref) makes it, and `with_parameters` also takes one:

```@example models
x = FinancialMonteCarlo.parameter_vector(get_parameters(heston))
```

[Models](@ref api-models) in the API has every constructor.
