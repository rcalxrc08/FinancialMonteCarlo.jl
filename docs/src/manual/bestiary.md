```@raw html
<div class="fc-page-head">
<p class="fc-kicker"><span>Manual 05</span> Every model, one card each</p>
```

# Model bestiary

Every model the package simulates: its dynamics under the risk neutral measure, its constructor and
parameters, how it is simulated and what it supports. How models are built and simulated (processes, engines,
`simulate`, parameters) is in [Models](@ref); this page is the catalogue.

```@raw html
<div class="fc-meta"><span>diffusions</span><span>normal</span><span>stochastic volatility</span><span>jumps</span><span>Lévy</span><span>local volatility</span><span>multivariate</span></div>
<nav class="fc-toc">
<a href="#At-a-glance"><b>01</b>At a glance</a>
<a href="#Black-Scholes"><b>02</b>Black-Scholes</a>
<a href="#Bachelier"><b>03</b>Bachelier</a>
<a href="#Heston"><b>04</b>Heston</a>
<a href="#Merton"><b>05</b>Merton</a>
<a href="#Kou"><b>06</b>Kou</a>
<a href="#Variance-Gamma"><b>07</b>Variance Gamma</a>
<a href="#Normal-Inverse-Gaussian"><b>08</b>Normal Inverse Gaussian</a>
<a href="#LogNormal-mixture"><b>09</b>LogNormal mixture</a>
<a href="#Shifted-models"><b>10</b>Shifted models</a>
<a href="#Correlated-Black-Scholes"><b>11</b>Correlated Black-Scholes</a>
<a href="#Gaussian-copulas"><b>12</b>Gaussian copulas</a>
<a href="#Any-SDE"><b>13</b>Any SDE</a>
<a href="#Not-yet-here"><b>14</b>Not yet here</a>
</nav>
</div>
```

## At a glance

The models are written for the log return ``X_t = \log(S_t / S_0)``, with ``μ_t = r_t - d_t``: ``r_t`` is the zero
rate and ``d_t`` the dividend yield of the [`Underlying`](@ref), both constants or curves (see [Market data](@ref)).
In every model the drift makes the discounted price, with dividends, a martingale. Every single name model works
with the three samplings (standard, antithetic, Sobol), with rate and dividend curves and in the batched modes
(`MultiThreading`, `MultiProcess`).

| Model | Family | Parameters | Scheme | GPU | Enzyme | Closed form |
|:--|:--|:--|:--|:--:|:--:|:--|
| [`BlackScholesProcess`](@ref) | diffusion | 1 | exact | tested | yes | FinancialToolbox, FinancialFFT |
| [`BachelierProcess`](@ref) | normal diffusion | 1 | exact | tested | yes | Bachelier formula |
| [`HestonProcess`](@ref) | stochastic volatility | 6 | Euler | | yes | FinancialFFT |
| [`MertonProcess`](@ref) | jump diffusion | 4 | exact | tested | yes | FinancialFFT |
| [`KouProcess`](@ref) | jump diffusion | 5 | exact | tested | yes | FinancialFFT |
| [`VarianceGammaProcess`](@ref) | infinite activity Lévy | 3 | exact | tested | no | FinancialFFT |
| [`NormalInverseGaussianProcess`](@ref) | infinite activity Lévy | 3 | exact | tested | yes | FinancialFFT |
| [`LogNormalMixture`](@ref) | local volatility | ``2n - 1`` | Euler | tested | yes | FinancialCalibrator |
| [`ShiftedProcess`](@ref) | any of the above, shifted | model + 1 | the model's | tested | yes | strike shift |
| [`MultivariateBlackScholesProcess`](@ref) | multivariate diffusion | ``n (n + 1) / 2`` | exact | tested | yes | Margrabe (exchange option) |
| [`GaussianCopulaNVariateProcess`](@ref) | one date, multivariate | ``ρ`` + marginals | the models' | | | |
| [`GaussianCopulaNVariateLogProcess`](@ref) | one date, multivariate | ``ρ`` + marginals | the models' | | | |

- **Scheme**: *exact* means the law of the paths at the time steps is the one of the model, so a European payoff
  needs one step; *Euler* converges as the steps grow.
- **GPU**: covered by the suite in `test/cuda/` (run by hand, it needs a GPU; `ShiftedProcess` around
  Black-Scholes, the lognormal mixture, Kou and Variance Gamma); the other models may work in `CudaMode` but are not
  tested there. See [Performance](@ref).
- **Enzyme**: forward and reverse mode agree with ForwardDiff, see [Automatic differentiation](@ref autodiff).
- **Closed form**: a reference for the European prices of the Monte Carlo:
  [FinancialToolbox.jl](https://github.com/rcalxrc08/FinancialToolbox.jl) (`blsprice`),
  [FinancialFFT.jl](https://github.com/rcalxrc08/FinancialFFT.jl) (from the characteristic function),
  [FinancialCalibrator.jl](https://github.com/rcalxrc08/FinancialCalibrator.jl) (`AnalyticMethod`), or the formula
  given in the card.
- **Martingale drift**: the drift of each Lévy card (Black-Scholes, Merton, Kou, Variance Gamma, Normal Inverse
  Gaussian) is ``-ψ(1)``, the characteristic exponent at ``u = 1``. The documentation of FinancialFFT.jl derives
  ``ψ(1)`` with Symbolics and checks at build time that it equals the drift these simulations use
  ([Martingale correction](https://rcalxrc08.github.io/FinancialFFT.jl/models/#Martingale-correction)), so the
  Monte Carlo and the Fourier prices of a model are prices of the same model.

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

Simulated exactly (a [`GeometricBrownianMotion`](@ref) with the risk neutral drift). The reference for everything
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
Simulated exactly, as a [`BrownianMotion`](@ref) times the carry.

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
exact at the time steps: a [`SubordinatedBrownianMotion`](@ref) whose subordinator increments are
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

On the GPU the subordinator is drawn by a Michael-Schucany-Haas kernel.

## LogNormal mixture

The local volatility model of Brigo and Mercurio:

```math
dX_t = \left(μ_t - \frac{σ^2(t, X_t)}{2}\right) dt + σ(t, X_t)\,dW_t, \qquad
σ^2(t, x) = \frac{\sum_{i=1}^n λ_i η_i^2\, p_i(t, x)}{\sum_{i=1}^n λ_i\, p_i(t, x)}
```

where ``p_i(t, \cdot)`` is the density of ``X_t`` under Black-Scholes with volatility ``η_i``. The law of ``S_t`` is
the mixture ``\sum_i λ_i \text{Law}(S^i_t)`` at every time, so a European price is ``\sum_i λ_i`` times the
Black-Scholes price with volatility ``η_i`` (the closed form of FinancialCalibrator's `AnalyticMethod`).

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
| `model` | the model of ``Y``: its parameters, then `α`, are those of [`FinancialMonteCarlo.get_parameters`](@ref) | |
| `α` | shift, as a fraction of the spot | ``α < 1`` |

The forward is the one of `model`. With ``0 ≤ α < 1`` the price stays above ``α`` times the forward and the
smile flattens (a displaced diffusion has a skew of its own: lower strikes, higher implied volatility); with
``α < 0`` the price can go below zero. The spot and the dividends are those of the underlying passed with the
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
([`FinancialMonteCarlo.set_parameters!`](@ref)) and differentiated in the volatilities and in the correlations.

An exchange option, ``(S^1_T - S^2_T)^+``, has a closed form (Margrabe): with the second asset as the numeraire it is the
Black-Scholes call `blsprice(S1, S2, d2, T, sqrt(σ1^2 + σ2^2 - 2ρ * σ1 * σ2), d1)`. The test suite checks the prices and their
derivatives in ``σ_1``, ``σ_2`` and ``ρ`` against it.

## Gaussian copulas

```julia
GaussianCopulaNVariateProcess(ρ, model_1, model_2, model_3)
GaussianCopulaNVariateProcess(model_1, model_2, ρ₁₂)     # bivariate shortcut
GaussianCopulaNVariateLogProcess(ρ, model_1, model_2)    # copula on the log returns
```

| Parameter | Meaning | Constraint |
|:--|:--|:--|
| `ρ` | correlation matrix, one row per component | symmetric positive definite |
| `models` | any single name models above, also different ones | |

A **static** model: it describes the joint law of the prices at one date, not of the paths. At each date of the grid the
values of each component are replaced by their empirical quantiles at the uniforms of a Gaussian copula with correlation
``ρ``, drawn again at each date. Hence:

- **At each date** each component has the distribution of its own model, and the dependence is a Gaussian copula with
  correlation ``ρ``. Payoffs that depend on the prices at maturity only are meaningful: baskets
  ([`EuropeanOptionND`](@ref)) and European payoffs on a component.
- **Across dates** there is no joint law: the values of a path at two dates are unrelated
  ([#23](https://github.com/rcalxrc08/FinancialMonteCarlo.jl/issues/23)). Asian, barrier, lookback, American and
  Bermudan payoffs are wrong, also on a single component.
- **It is not a dynamic model.** With Black-Scholes components, the law of each date is the one of
  [`MultivariateBlackScholesProcess`](@ref), which has valid paths too: prefer it. With other components, no
  market model is known to have these laws at every date.

The error on a component, volatility 0.3, spot 90, one year, 12 steps, 50 000 paths, coupled with ``ρ = 0.5``:

| Payoff on the component | Single name (standard error) | Correlated Black-Scholes | Copula |
|:--|--:|--:|--:|
| Asian call, strike 90 | 6.39 (0.05) | 6.39 | 2.50 |
| Down-and-out call, strike 90, barrier 75 | 10.68 (0.09) | 10.72 | 0.98 |
| American put, strike 90 | 9.88 (0.05) | 9.92 | 23.5 |

- **Few paths.** The values are interpolated between order statistics, which cuts the tails: a basket call of 17.5 was
  low by 0.8 with 100 paths and by 0.2 with 1000, and unbiased within the noise (0.02) with 10 000. The standard
  deviation of its price was 1.3 times the one of the correlated Black-Scholes model.
- **Samplings.** The copula draws ignore the sampling: with antithetic variates the standard deviation of the basket went
  from 0.79 to 0.72 with 2000 paths, against 0.68 to 0.53 for the correlated Black-Scholes model.
- **Derivatives.** Automatic differentiation goes through the quantiles. In the spot and the volatility of a component it equals
  a finite difference on the same random numbers. In ``ρ`` the derivative is right too, within the Monte Carlo error, but
  a dual ``ρ`` changes the random numbers, so the price next to it is not the one of a plain ``ρ``
  ([#130](https://github.com/rcalxrc08/FinancialMonteCarlo.jl/issues/130)).
- **The two variants** agree within 1e-4 on that basket: the copula does not change under increasing maps, only the
  interpolation differs.
- **Cost.** Every column is sorted at every step
  ([#46](https://github.com/rcalxrc08/FinancialMonteCarlo.jl/issues/46)).

## Any SDE

With StochasticDiffEq.jl loaded, `FinancialMonteCarlo.MonteCarloDiffEqModel` turns an
`EnsembleProblem` (an SDE, or a jump diffusion) into a model priced like the others: see
[StochasticDiffEq.jl](@ref). It is the quickest way to try a model that is not here, at the
cost of the speed, of the GPU and of the samplings of the native models. The engines the models above are built
on, which new models can reuse, are in [Models](@ref).

## Not yet here

SABR, CEV, Bates and the other models that the current building blocks make easy to add are collected in
[#62](https://github.com/rcalxrc08/FinancialMonteCarlo.jl/issues/62). To write one yourself, see
[Extending the package](@ref).
