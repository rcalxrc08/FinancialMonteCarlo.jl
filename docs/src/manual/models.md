```@raw html
<div class="fc-page-head">
<p class="fc-kicker"><span>Guide</span> Every model, one card each</p>
```

# Models

Every model the package simulates: its dynamics under the risk neutral measure, its constructor and parameters, how it is
simulated and what it supports. After the cards, how the models are put together: processes and engines, `simulate`,
reading and changing the parameters.

```@raw html
</div>
```

## At a glance

The models are written for the log return ``X_t = \log(S_t / S_0)``, with ``μ_t = r_t - d_t``: ``r_t`` is the zero
rate and ``d_t`` the dividend yield of the [`Underlying`](@ref), both constants or curves (see [Market data](@ref)).
In every model the drift makes the discounted price, with dividends, a martingale
([Models and martingales](@ref) has the proofs). Every single name model works
with the three samplings (standard, antithetic, Sobol), with rate and dividend curves and in the batched modes
(`MultiThreading`, `MultiProcess`).

| Model | Family | Parameters | Scheme | GPU | Enzyme | Closed form |
|:--|:--|:--|:--|:--:|:--:|:--|
| [`BlackScholesProcess`](@ref) | diffusion | 1 | exact | tested | yes | FinancialToolbox, FinancialClosedForms, FinancialFFT |
| [`BachelierProcess`](@ref) | normal diffusion | 1 | exact | tested | yes | Bachelier formula |
| [`HestonProcess`](@ref) | stochastic volatility | 6 | Euler | | yes | FinancialFFT |
| [`MertonProcess`](@ref) | jump diffusion | 4 | exact | tested | yes | FinancialFFT |
| [`KouProcess`](@ref) | jump diffusion | 5 | exact | tested | yes | FinancialFFT |
| [`VarianceGammaProcess`](@ref) | infinite activity Lévy | 3 | exact | tested | no | FinancialFFT |
| [`NormalInverseGaussianProcess`](@ref) | infinite activity Lévy | 3 | exact | tested | yes | FinancialFFT |
| [`LogNormalMixture`](@ref) | local volatility | ``2n - 1`` | Euler | tested | yes | FinancialClosedForms |
| [`ShiftedProcess`](@ref) | any of the above, shifted | model + 1 | the model's | tested | yes | FinancialClosedForms (Black-Scholes, mixture), else a strike shift |
| [`MultivariateBlackScholesProcess`](@ref) | multivariate diffusion | ``n (n + 1) / 2`` | exact | tested | yes | Margrabe (exchange option) |

- **Scheme**: *exact* means the law of the paths at the time steps is the one of the model, so a European payoff
  needs one step; *Euler* converges as the steps grow ([From a model to its paths](@ref)).
- **GPU**: covered by the suite in `test/cuda/` (run by hand, it needs a GPU; `ShiftedProcess` around
  Black-Scholes, the lognormal mixture, Kou and Variance Gamma); the other models may work in `CudaMode` but are not
  tested there. See [Performance](@ref).
- **Enzyme**: forward and reverse mode agree with ForwardDiff, see [Automatic differentiation](@ref autodiff).
- **Closed form**: a reference for the European prices of the Monte Carlo:
  [FinancialToolbox.jl](https://github.com/rcalxrc08/FinancialToolbox.jl) (`blsprice`),
  [FinancialFFT.jl](https://github.com/rcalxrc08/FinancialFFT.jl) (from the characteristic function),
  [FinancialClosedForms.jl](https://github.com/rcalxrc08/FinancialClosedForms.jl) (`AnalyticMethod`), or the formula
  given in the card.

## Black-Scholes

```math
dX_t = \left(μ_t - \frac{σ^2}{2}\right) dt + σ\,dW_t
```

```julia
BlackScholesProcess(σ)
BlackScholesProcess(0.2)
```

| Parameter | Meaning | Constraint |
|:--|:--|:--|
| `σ` | volatility | ``σ > 0`` |

Simulated exactly (a [`FinancialMonteCarlo.GeometricBrownianMotion`](@ref) with the risk neutral drift). The reference for everything
else: its European, binary and implied volatility formulas are in FinancialToolbox (`blsprice`, `blsbin`, `blsimpv`).

## Bachelier

The normal model. Prices can be negative, so it is written for the price itself:

```math
dS_t = μ_t S_t\,dt + σ\, e^{\int_0^t μ_s\,ds}\,dW_t, \qquad\text{that is}\qquad
S_t = e^{\int_0^t μ_s\,ds} \left(S_0 + σ W_t\right).
```

The price discounted with the carry, ``S_0 + σ W_t``, is an arithmetic Brownian motion and a martingale.

```julia
BachelierProcess(σ)
BachelierProcess(20.0)
```

| Parameter | Meaning | Constraint |
|:--|:--|:--|
| `σ` | normal volatility, in units of the price | ``σ > 0`` |

``S_T`` is normal with mean the forward ``F = S_0 e^{\int_0^T μ}`` and standard deviation
``v = σ \sqrt{T} e^{\int_0^T μ}``, so a call is worth
``e^{-\int_0^T r} \left[(F - K)\,Φ\!\left(\frac{F - K}{v}\right) + v\,φ\!\left(\frac{F - K}{v}\right)\right]``:
the normal volatility at maturity ``T`` is ``σ e^{\int_0^T μ}``, ``σ`` itself when ``r = d`` (a future).
Simulated exactly, as a [`FinancialMonteCarlo.BrownianMotion`](@ref) times the carry.

## Heston

```math
dX_t = \left(μ_t - \frac{v_t}{2}\right) dt + \sqrt{v_t}\,dW_t, \qquad
dv_t = κ^*(θ^* - v_t)\,dt + σ \sqrt{v_t}\,dZ_t, \qquad
d\langle W, Z\rangle_t = ρ\,dt
```

with ``v_0 = σ_0^2``, ``κ^* = κ + λ`` and ``θ^* = κθ / (κ + λ)``.

```julia
HestonProcess(σ, σ₀, λ, κ, ρ, θ)
HestonProcess(0.5, 0.2, 0.0, 2.0, -0.7, 0.04)
```

| Parameter | Meaning | Constraint |
|:--|:--|:--|
| `σ` | volatility of the variance | ``σ > 0`` |
| `σ₀` | initial volatility | ``σ_0 > 0`` |
| `λ` | market price of volatility risk | ``κ + λ ≠ 0`` |
| `κ` | speed of mean reversion | |
| `ρ` | correlation of the two Brownian motions | ``-1 ≤ ρ ≤ 1`` |
| `θ` | long term variance | |

Euler scheme on ``X`` and on the variance, which is floored at a tiny positive value
(``\sqrt{\text{floatmin}}`` of its number type) instead of zero. A smile with ``ρ < 0`` slopes down.
When the Feller condition ``2κθ ≥ σ^2`` is badly violated the Euler scheme is biased: see
[#55](https://github.com/rcalxrc08/FinancialMonteCarlo.jl/issues/55), and use more time steps.

## Merton

```math
dX_t = \left(μ_t - \frac{σ^2}{2} - λ\left(e^{μ_J + σ_J^2/2} - 1\right)\right) dt + σ\,dW_t + dJ_t, \qquad
J_t = \sum_{i=1}^{N_t} Y_i, \quad Y_i \sim \mathcal{N}(μ_J, σ_J^2)
```

with ``N_t`` a Poisson process of intensity ``λ``.

```julia
MertonProcess(σ, λ, μ_jump, σ_jump)
MertonProcess(0.2, 3.0, -0.05, 0.1)
```

| Parameter | Meaning | Constraint |
|:--|:--|:--|
| `σ` | volatility of the diffusion | ``σ > 0`` |
| `λ` | jump intensity (jumps per year) | ``λ > 0`` |
| `μ_jump` | mean of the jumps of ``X`` | |
| `σ_jump` | standard deviation of the jumps of ``X`` | ``σ_J > 0`` |

A finite activity Lévy process: a Brownian motion plus a compound Poisson process
(`FiniteActivityProcess`, [fa_levy.jl](https://github.com/rcalxrc08/FinancialMonteCarlo.jl/blob/master/src/02_models/models/fa_levy.jl)).
The jumps are simulated exactly, not discretised. Their sizes are drawn from uniforms by inversion
with every sampling, so they are continuous in the parameters of the jump law; with antithetic and
Sobol sampling the counts and times are drawn by inversion too, so that the paths of a pair mirror
each other and the Sobol points cover the jumps.

## Kou

```math
dX_t = \left(μ_t - \frac{σ^2}{2} - λ\left(\frac{p λ_+}{λ_+ - 1} + \frac{(1 - p) λ_-}{λ_- + 1} - 1\right)\right) dt + σ\,dW_t + dJ_t, \qquad
Y_i = \begin{cases} +\text{Exp}(λ_+) & \text{with probability } p \\ -\text{Exp}(λ_-) & \text{with probability } 1 - p \end{cases}
```

with ``J_t = \sum_{i=1}^{N_t} Y_i`` and ``N_t`` a Poisson process of intensity ``λ``.

```julia
KouProcess(σ, λ, p, λ₊, λ₋)
KouProcess(0.2, 5.0, 0.3, 30.0, 20.0)
```

| Parameter | Meaning | Constraint |
|:--|:--|:--|
| `σ` | volatility of the diffusion | ``σ > 0`` |
| `λ` | jump intensity | ``λ > 0`` |
| `p` | probability of an up jump | ``0 ≤ p ≤ 1`` |
| `λ₊` | rate of the exponential up jumps | ``λ_+ > 1`` (finite forward) |
| `λ₋` | rate of the exponential down jumps | ``λ_- > 0`` |

Simulated like Merton, by the same finite activity code: only the law of the jump sizes differs.

## Variance Gamma

```math
dX_t = (μ_t + ω)\,dt + θ\,dG_t + σ\,dW_{G_t}, \qquad
G_{t + h} - G_t \sim \text{Gamma}\left(\frac{h}{κ}, κ\right), \qquad
ω = \frac{1}{κ} \log\left(1 - \frac{σ^2 κ}{2} - θκ\right)
```

a Brownian motion with drift ``θ`` and volatility ``σ`` evaluated at a gamma subordinator ``G`` of unit mean rate
and variance rate ``κ``.

```julia
VarianceGammaProcess(σ, θ, κ)
VarianceGammaProcess(0.2, -0.1, 0.2)
```

| Parameter | Meaning | Constraint |
|:--|:--|:--|
| `σ` | volatility of the subordinated Brownian motion | ``σ > 0`` |
| `θ` | drift of the subordinated Brownian motion (skew) | ``1 - σ^2 κ / 2 - θ κ > 0`` |
| `κ` | variance rate of the subordinator (kurtosis) | ``κ > 0`` |

An infinite activity Lévy process (`InfiniteActivityProcess`,
[ia_levy.jl](https://github.com/rcalxrc08/FinancialMonteCarlo.jl/blob/master/src/02_models/models/ia_levy.jl)),
exact at the time steps: a [`FinancialMonteCarlo.SubordinatedBrownianMotion`](@ref) whose subordinator increments are
gamma draws (on the GPU, by a Marsaglia-Tsang kernel). Enzyme cannot differentiate it, because the
gamma sampler of Distributions.jl draws scalar exponentials.

## Normal Inverse Gaussian

```math
dX_t = (μ_t + ω)\,dt + θ\,dI_t + σ\,dW_{I_t}, \qquad
I_{t + h} - I_t \sim \text{InverseGaussian}\left(h, \frac{h^2}{κ}\right), \qquad
ω = \frac{1}{κ}\left(\sqrt{1 - σ^2 κ - 2θκ} - 1\right)
```

the same construction as Variance Gamma with an inverse Gaussian subordinator ``I``.

```julia
NormalInverseGaussianProcess(σ, θ, κ)
NormalInverseGaussianProcess(0.2, -0.1, 0.2)
```

| Parameter | Meaning | Constraint |
|:--|:--|:--|
| `σ` | volatility of the subordinated Brownian motion | ``σ > 0`` |
| `θ` | drift of the subordinated Brownian motion | ``1 - σ^2 κ - 2θκ > 0`` |
| `κ` | variance rate of the subordinator | ``κ > 0`` |

On the GPU the subordinator is drawn by a Michael-Schucany-Haas kernel. The derivatives in `κ` and in the maturity are in
[The parameters of a subordinator](@ref subordinator_derivatives).

## LogNormal mixture

The local volatility model of Brigo and Mercurio:

```math
dX_t = \left(μ_t - \frac{σ^2(t, X_t)}{2}\right) dt + σ(t, X_t)\,dW_t, \qquad
σ^2(t, x) = \frac{\sum_{i=1}^n λ_i η_i^2\, p_i(t, x)}{\sum_{i=1}^n λ_i\, p_i(t, x)}
```

where ``p_i(t, \cdot)`` is the density of ``X_t`` under Black-Scholes with volatility ``η_i``. The law of ``S_t`` is
the mixture ``\sum_i λ_i \text{Law}(S^i_t)`` at every time ([proof](../theory/pricing.md#Stochastic-and-local-volatility)), so a European price is ``\sum_i λ_i`` times the
Black-Scholes price with volatility ``η_i`` (the closed form of FinancialClosedForms' `AnalyticMethod`).

```julia
LogNormalMixture(η, λ)
LogNormalMixture((0.2, 0.3), (0.4,))   # weights 0.4 and 0.6
```

| Parameter | Meaning | Constraint |
|:--|:--|:--|
| `η` | tuple of the ``n`` volatilities | all positive |
| `λ` | tuple of the first ``n - 1`` weights; the last is ``1 - \sum λ`` | positive, ``\sum λ ≤ 1`` |

Euler scheme on ``X``, the local volatility at the start of each step; at ``t = 0`` it is its limit
``\sum_i λ_i η_i / \sum_i λ_i / η_i``. The weights are computed with the largest exponent factored out, so the far
tails do not underflow. European prices converge to the closed form as the steps grow: with 50 steps the error is
about a cent for volatilities such as 15% and 30%, but tens of cents when they are far apart (10% and 50%), where
the local volatility jumps sharply with ``X``. The parameters are tuples, so the number of components is in the type
and a model can enter a GPU kernel.

## Shifted models

Any single name model of this page, displaced by a deterministic amount that grows like the forward:

```math
\frac{S_t}{S_0} = (1 - α)\, e^{Y_t} + α\, e^{\int_0^t μ_s\,ds}, \qquad\text{that is}\qquad
X_t = \log\left((1 - α)\, e^{Y_t} + α\, e^{\int_0^t μ_s\,ds}\right)
```

where ``Y`` is the log return of `model` (for a shifted Bachelier, ``(1 - α) S_0`` plus the arithmetic part).

```julia
ShiftedProcess(model, α)
ShiftedProcess(BlackScholesProcess(0.2), 0.3)   # displaced diffusion
ShiftedProcess(HestonProcess(0.5, 0.2, 0.0, 2.0, -0.7, 0.04), 0.2)
ShiftedProcess(LogNormalMixture((0.2, 0.3), (0.4,)), 0.1)   # shifted lognormal mixture
```

| Parameter | Meaning | Constraint |
|:--|:--|:--|
| `model` | the model of ``Y``: its parameters, then `α`, are those of [`get_parameters`](@ref) | |
| `α` | shift, as a fraction of the spot | ``α < 1`` |

The forward is the one of `model`. With ``0 < α < 1`` the price stays above ``α`` times the forward, and the shift
adds a skew that rises with the strike; with ``α < 0`` the skew falls with the strike, as in equities, and the price can
go below zero. The spot and the dividends are those of the underlying passed with the
shifted process, so [`delta`](@ref) bumps the shift too; `model` is simulated from `Underlying((1 - α) S0, d)`. `model` is simulated by its own code,
so every sampling, mode and automatic differentiation backend it supports works shifted.

A call of strike ``K`` on ``S_T`` is a call of strike ``K - α F`` on the unshifted model started from
``(1 - α) S_0``, ``F`` the forward: any closed form of `model` prices the shifted one. For Black-Scholes it is
`blsprice((1 - α) * S0, K - α * F, r, T, σ, d)` when ``K > α F``. A shifted Bachelier is the Bachelier itself.

## Correlated Black-Scholes

Black-Scholes components driven by correlated Brownian motions:

```math
dX^i_t = \left(μ^i_t - \frac{σ_i^2}{2}\right) dt + σ_i\,dW^i_t, \qquad d⟨W^i, W^j⟩_t = ρ_{ij}\,dt
```

```julia
MultivariateBlackScholesProcess(ρ, model_1, model_2, model_3)   # ρ: correlation matrix
MultivariateBlackScholesProcess(model_1, model_2, ρ₁₂)          # bivariate shortcut
MultivariateBlackScholesProcess((σ_1, σ_2, σ_3), (ρ_12, ρ_13, ρ_23))
```

| Parameter | Meaning | Constraint |
|:--|:--|:--|
| `σ` | tuple of the ``n`` volatilities | all positive |
| `ρ` | tuple of the ``n (n - 1) / 2`` correlations of the pairs ``i < j``, row by row | the correlation matrix is positive definite |

Simulated exactly, with one normal per component and step, correlated by the Cholesky factor of ``ρ``: a European or
a basket payoff needs one step. The paths have the joint law of the model at every date, so path-dependent and early
exercise payoffs are priced correctly, on a component and on a basket. One component alone is
[`BlackScholesProcess`](@ref), path for path. The parameters are tuples, so the model can be rebuilt by an optimizer
([`with_parameters`](@ref)) and differentiated in the volatilities and in the correlations.

An exchange option, ``(S^1_T - S^2_T)^+``, has a closed form (Margrabe): with the second asset as the numeraire it is the
Black-Scholes call `blsprice(S1, S2, d2, T, sqrt(σ1^2 + σ2^2 - 2ρ * σ1 * σ2), d1)` ([proof](../theory/pricing.md#Two-assets)). The test suite checks the prices and their
derivatives in ``σ_1``, ``σ_2`` and ``ρ`` against it.

## Any SDE

With StochasticDiffEq.jl loaded, `FinancialMonteCarlo.MonteCarloDiffEqModel` turns an
`EnsembleProblem` (an SDE, or a jump diffusion) into a model priced like the others: see
[StochasticDiffEq.jl](@ref). It is the quickest way to try a model that is not here, at the
cost of the speed, of the GPU and of the samplings of the native models. The engines the models above are built
on, which new models can reuse, are [below](#Engines).

## Processes and engines

Models come in two flavours:

- **processes** (subtypes of `BaseProcess`) describe how a financial asset moves: they hold
  only their parameters and, given an [`Underlying`](@ref) (spot and dividends) and a zero rate curve,
  simulate the asset under the risk neutral measure. They are what you pass to the metrics, next to the
  underlying;
- **engines** (subtypes of `AbstractMonteCarloEngine`) are plain stochastic processes, with no
  notion of rates or dividends. Processes are built on top of them: e.g. a
  [`KouProcess`](@ref) computes its risk neutral drift, simulates a [`FinancialMonteCarlo.BrownianMotion`](@ref),
  adds the jumps and exponentiates.

```@raw html
<pre>
BaseProcess
├── SingleNameProcess               BachelierProcess, HestonProcess, LogNormalMixture, ShiftedProcess, MonteCarloDiffEqModel
│   └── LevyProcess                 BlackScholesProcess
│       ├── FiniteActivityProcess   KouProcess, MertonProcess
│       └── InfiniteActivityProcess VarianceGammaProcess, NormalInverseGaussianProcess
└── MultivariateProcess             MultivariateBlackScholesProcess

AbstractMonteCarloEngine            BrownianMotion, GeometricBrownianMotion, SubordinatedBrownianMotion
</pre>
```

A [`FinancialMonteCarlo.LevyProcess`](@ref) promises increments of the log price that are independent, with the same law in every step
of the same length: a pricing method can dispatch on it (the characteristic exponent at `T` is `T` times the one at 1). Heston and the
mixture have continuous paths, but their volatility changes along the path, so they are a `SingleNameProcess` only. Whether prices scale with the
forward is not a matter of family: [`FinancialMonteCarlo.scales_with_forward`](@ref)`(model)` tells.

## Constructors

All single name processes take only their parameters, e.g. `HestonProcess(σ, σ₀, λ, κ, ρ, θ)`: the spot and
the dividends are those of the [`Underlying`](@ref) passed to the metrics next to the model, so one model prices
any underlying. A wrapper such as [`ShiftedProcess`](@ref) takes a model instead.

Constructors check the parameters (positive volatilities and intensities, valid probabilities
and correlations, existence of the risk neutral drift, ...) and throw a `DomainError` when they
are not admissible (a `DimensionMismatch` for a wrong number of parameters or mismatched sizes, an `ArgumentError`
for the other invalid inputs), so a caller can catch exactly these and let a bug propagate. They are fully parametric in the number type of each parameter, so a model holds dual numbers,
`Float32` or any other number type, and the paths and prices follow it: the number type of a model is read from the types
of its fields.

## Engines

The engines are plain stochastic processes, with no rates or dividends: [`simulate`](@ref) takes no
zero rate curve for them. The models are built on top of them, and so can new ones.

| Engine | Dynamics | Used by |
|:--|:--|:--|
| [`FinancialMonteCarlo.BrownianMotion`](@ref)`(σ, μ)` | ``X_t = μ t + σ W_t`` | Bachelier; Merton, Kou (plus their jumps) |
| [`FinancialMonteCarlo.GeometricBrownianMotion`](@ref)`(σ, μ, x0)` | ``dX_t = μ X_t\,dt + σ X_t\,dW_t`` | Black-Scholes |
| [`FinancialMonteCarlo.SubordinatedBrownianMotion`](@ref)`(σ, μ, θ, subordinator)` | ``X_{t+Δt} = X_t + μ\,Δt + θ\,Δτ + σ\sqrt{Δτ}\,Z`` | Variance Gamma, Normal Inverse Gaussian |

The drift `μ` is a number or a curve, see [Market data](@ref). The `subordinator` of a [`FinancialMonteCarlo.SubordinatedBrownianMotion`](@ref)
is any continuous univariate `Distribution` of the increment over one step, so other time changed Lévy models need
only their law and their martingale drift. Heston and the lognormal mixture have Euler schemes of their own, on the
hooks of the package (antithetic sides, draws on the device of the mode), see [Extending the package](@ref).

## Simulation

[`simulate`](@ref) returns the simulated paths, one per row:

```julia
S = simulate(model, underlying, rfCurve, mcConfig, T)   # Nsim × (Nstep + 1) matrix
# an engine needs no underlying and no zero rate
X = simulate(FinancialMonteCarlo.BrownianMotion(0.2, 0.0), mcConfig, T)
```

Multivariate processes take a tuple of underlyings, one per component, and return a vector of such matrices. How to price
contracts on them is in [Portfolios and multivariate models](@ref).

## Parameters

[`get_parameters`](@ref) returns the parameters of a model (or of a payoff) as
a `NamedTuple`, and [`with_parameters`](@ref) builds a new model with the given
parameters, by name or from a flat vector. Together they make calibration loops independent of the
model. The parameters are the fields of the model in their order;
those of a [`ShiftedProcess`](@ref) are the ones of its model followed by `α`:

```julia
model = ShiftedProcess(HestonProcess(0.2, 0.2, 0.1, 1.5, -0.5, 0.04), 0.1)
params = get_parameters(model)   # (σ = 0.2, σ₀ = 0.2, λ = 0.1, κ = 1.5, ρ = -0.5, θ = 0.04, α = 0.1)
params.ρ                                             # read by name, no allocation
with_parameters(model, (ρ = -0.7, α = 0.2))   # the other parameters keep their values
x0 = FinancialMonteCarlo.parameter_vector(params)    # the flat vector of an optimizer
with_parameters(model, x0)       # and back
```

All of them are type stable: their result is inferred from the type of the model, also when the
parameters are dual numbers, so the code that follows them in a loss function is inferred too.

## Not yet here

SABR, CEV, Bates and the other models that the current building blocks make easy to add are collected in
[#103](https://github.com/rcalxrc08/FinancialMonteCarlo.jl/issues/103). To write one yourself, see
[Extending the package](@ref).

See [Models](@ref api-models) in the API reference.
