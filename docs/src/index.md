```@raw html
<div class="fc-hero">
<div class="fc-hero-text">
<p class="fc-eyebrow"><img src="assets/logo.png" alt="" width="28" height="28"> FinancialMonteCarlo.jl</p>
```

# Monte Carlo Pricing and Risk for Equity Derivatives

```@raw html
<p class="fc-lede">Simulate Black–Scholes, Heston and Lévy models, price anything from forwards to American options, and get sensitivities by automatic differentiation, on threads, processes or a GPU.</p>
<nav class="fc-cta">
<a class="fc-btn fc-btn-primary" href="#Quick-start">Get Started <span aria-hidden="true">→</span></a>
<a class="fc-btn" href="https://github.com/rcalxrc08/FinancialMonteCarlo.jl"><svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/></svg> View on GitHub</a>
</nav>
<pre class="fc-hero-code"><code><span class="k">model</span> = HestonProcess(0.4, 0.2, 0.0, 1.5, -0.7, 0.04)
<span class="k">mc</span> = MonteCarloConfiguration(100_000, 50)
<span class="k">und, rate</span> = Underlying(100.0), ZeroRate(0.02)
<span class="k">put</span> = AmericanOption(1.0, 100.0, false)
pricer(model, und, rate, mc, put)</code></pre>
</div>
<figure class="fc-hero-figure">
<img src="assets/figures/hero-paths-dark.svg" alt="Simulated paths of a Heston model, coloured by their final value">
<img src="assets/figures/hero-paths-light.svg" alt="Simulated paths of a Heston model, coloured by their final value">
<figcaption><span class="fc-legend"><i class="fc-ramp"></i>coloured by the spot at one year</span>
160 paths of a Heston model over one year, simulated with FinancialMonteCarlo.jl when this site was built.</figcaption>
</figure>
</div>
```


```@raw html
<div class="fc-stats"><div class="fc-stat is-teal"><div class="fc-stat-value">6.2<span> ms</span></div><div class="fc-stat-label">100 000 paths × 50 steps on a laptop GPU, Float32</div></div><div class="fc-stat is-amber"><div class="fc-stat-value">39<span>×</span></div><div class="fc-stat-label">GPU in Float32 against one CPU thread, at a million paths</div></div><div class="fc-stat "><div class="fc-stat-value">9<span> models</span></div><div class="fc-stat-label">Black–Scholes, Heston, Kou, Merton, VG, NIG, mixtures</div></div><div class="fc-stat "><div class="fc-stat-value">7<span></span></div><div class="fc-stat-label">AD backends through the simulation, Enzyme and Mooncake included</div></div></div>
<p class="fc-machine">European call under Black–Scholes, Intel Core i7-8550U and NVIDIA MX150, see <a href="manual/performance/">Performance</a>.</p>
```

## Quick start

```@raw html
<p class="fc-section-lede">Every output is computed when this site is built.</p>
```

```@raw html
<div class="fc-step"><span class="fc-step-n">1</span><div><h3>Install the package</h3><p>From the General registry.</p></div></div>
```

```julia
] add FinancialMonteCarlo
```

```@raw html
<div class="fc-step"><span class="fc-step-n">2</span><div><h3>Describe the market and the model</h3><p>σ = 20%, S₀ = 100, a dividend yield of 1%, a flat rate of 2%.</p></div></div>
```

```@example quickstart
using FinancialMonteCarlo

model = BlackScholesProcess(0.2)
underlying = Underlying(100.0, 0.01)
rfCurve = ZeroRate(0.02)
nothing # hide
```

```@raw html
<div class="fc-step"><span class="fc-step-n">3</span><div><h3>Configure the simulation</h3><p>10 000 paths of 30 steps.</p></div></div>
```

```@example quickstart
mcConfig = MonteCarloConfiguration(10_000, 30)
nothing # hide
```

```@raw html
<div class="fc-step"><span class="fc-step-n">4</span><div><h3>Price an option</h3><p>And its 95% confidence interval.</p></div></div>
```

```@example quickstart
option = EuropeanOption(1.0, 100.0)
price = pricer(model, underlying, rfCurve, mcConfig, option)
interval = confinter(model, underlying, rfCurve, mcConfig, option, 0.95)
(price = price, interval = interval)
```

```@raw html
<div class="fc-step"><span class="fc-step-n">5</span><div><h3>Price a position</h3><p>Payoffs on the same underlying combine into one contract.</p></div></div>
```

```@example quickstart
position = EuropeanOption(1.0, 100.0) - 2 * BinaryEuropeanOption(1.0, 110.0)
pricer(model, underlying, rfCurve, mcConfig, position)
```

## The mathematics in short

Under the risk neutral measure the price of a contract is an expectation over the paths of the underlying, and the estimate is its average over ``N`` simulated ones:

```math
V_0 = \mathbb{E}\left(e^{-\int_0^T r_t\,dt}\, Φ(S)\right) , \qquad P_N = \frac1N \sum_{i=1}^{N} e^{-\int_0^T r_t\,dt}\, Φ(S^i) , \qquad P_N - V_0 \approx \frac{s}{\sqrt N}\, \mathcal{N}(0, 1) .
```

Every model is written for the log return, with the drift that makes the discounted price, with its dividends, a martingale. For a Lévy process ``L`` with ``\mathbb{E}(e^{u L_t}) = e^{t ψ(u)}`` this is

```math
S_t = S_0 \exp\left(\int_0^t (r_s - d_s)\,ds - ψ(1)\, t + L_t\right) ,
```

and its increments over a time step are drawn from their exact law. The theory pages prove these statements and what follows from them: [Models and martingales](@ref), [From a model to its paths](@ref),
[The Monte Carlo estimator](@ref), [Early exercise by regression](@ref).

## Results

```@raw html
<p class="fc-section-lede">Simulated with the package when this site is built.</p>
<div class="fc-tabs">
<input type="radio" name="fc-results" id="fc-results-1" checked><label for="fc-results-1">Paths</label>
<input type="radio" name="fc-results" id="fc-results-2"><label for="fc-results-2">Convergence</label>
<input type="radio" name="fc-results" id="fc-results-3"><label for="fc-results-3">Distributions</label>
<div class="fc-tab-panels">
<figure class="fc-tab-panel"><img src="assets/figures/paths-dark.svg" alt="Simulated paths of three models"><img src="assets/figures/paths-light.svg" alt="Simulated paths of three models"><figcaption><b>Paths.</b> Twenty-four paths of Heston, Kou and Variance Gamma over one year.</figcaption></figure>
<figure class="fc-tab-panel"><img src="assets/figures/convergence-dark.svg" alt="Monte Carlo price and confidence interval against the formula"><img src="assets/figures/convergence-light.svg" alt="Monte Carlo price and confidence interval against the formula"><figcaption><b>Convergence.</b> A Black–Scholes call against the number of paths, with its 95% confidence interval from <code>confinter</code>.</figcaption></figure>
<figure class="fc-tab-panel"><img src="assets/figures/distributions-dark.svg" alt="Density of the log-return at maturity for three models"><img src="assets/figures/distributions-light.svg" alt="Density of the log-return at maturity for three models"><figcaption><b>Distributions.</b> The density of the log-return at one year, from 20 000 paths of each model.</figcaption></figure>
</div>
</div>
```

## What it does

- **Single name models**: Black–Scholes, Bachelier, Heston, Merton, Kou, Variance Gamma, Normal Inverse Gaussian, lognormal mixtures, and any of them shifted ([Models](@ref)).
- **Correlated Black–Scholes**, with paths valid at every date for any payoff, on a component or on a basket.
- **Payoffs**: forwards, European, binary, barrier, Asian, Bermudan and American options, baskets, smiles and surfaces ([Payoffs](@ref)).
- **Positions and portfolios**: payoffs combine with `+` and `*`, and a book on many underlyings is priced in one call ([Portfolios and multivariate models](@ref)).
- **Sampling**: standard, antithetic, control variates, Sobol sequences, and any `AbstractRNG` ([Monte Carlo configuration](@ref)).
- **Threads, processes, GPU**: `MultiThreading`, `MultiProcess` and `CudaMode` are part of the configuration, and the results do not depend on the number of threads or workers.
- **Automatic differentiation** through the simulation, with DualNumbers, HyperDualNumbers, TaylorSeries, ForwardDiff, ReverseDiff, Mooncake and Enzyme ([Automatic differentiation](@ref autodiff)).
- **Any SDE** written with StochasticDiffEq.jl, priced like the built-in models ([StochasticDiffEq.jl](@ref)).

## How it fits together

```@raw html
<p class="fc-section-lede">Every metric reduces to one pipeline: simulate the paths, evaluate the payoff on them, average.</p>
<div class="fc-arch">
<ol class="fc-flow" style="--fc-steps: 6">
<li><span class="fc-node-k">01</span><b>Market data</b><span><code>Underlying</code>, <code>ZeroRate</code>, curves</span></li>
<li><span class="fc-node-k">02</span><b>Model</b><span><code>HestonProcess</code>, <code>KouProcess</code>, …</span></li>
<li class="fc-core"><span class="fc-node-k">03</span><b>Configuration</b><span>paths, steps, sampling, mode<br><code>MonteCarloConfiguration</code></span></li>
<li><span class="fc-node-k">04</span><b>Paths</b><span><code>simulate</code>: N × (steps + 1)</span></li>
<li><span class="fc-node-k">05</span><b>Payoff</b><span>discounted, path by path</span></li>
<li class="fc-out"><span class="fc-node-k">06</span><b>Metrics</b><span><code>pricer</code>, <code>variance</code>, <code>confinter</code>, <code>delta</code>; AD</span></li>
</ol>
<div class="fc-backflow">FinancialFFT.jl, VibratoMonteCarlo.jl and FinancialCalibrator.jl add their own <span>methods</span> to the same <span>pricer</span> <em>← one interface for simulation, Fourier and calibration</em></div>
</div>
```

## Keep in mind

!!! note "Keep in mind"
    First order automatic differentiation works with every payoff, including those for which the
    derivative of the Monte Carlo estimator is meaningless (e.g. binary and barrier options).
    Second order automatic differentiation works too, but the results are seldom useful.
    Multi-currency is not supported.

## The ecosystem

[FinancialFFT.jl](https://github.com/rcalxrc08/FinancialFFT.jl) (Fourier methods),
[FinancialClosedForms.jl](https://github.com/rcalxrc08/FinancialClosedForms.jl) (closed forms),
[FinancialChebyshev.jl](https://github.com/rcalxrc08/FinancialChebyshev.jl) (Chebyshev interpolants of a slow method),
[VibratoMonteCarlo.jl](https://github.com/rcalxrc08/VibratoMonteCarlo.jl) (smooth Greeks) and
[FinancialCalibrator.jl](https://github.com/rcalxrc08/FinancialCalibrator.jl) (calibration) extend the `pricer` of this
package with methods of their own, on the same models and payoffs. The test suite runs with `] test FinancialMonteCarlo`.
More projects at [rcalxrc08.github.io](https://rcalxrc08.github.io/).

```@raw html
<div class="fc-next">
<a href="tutorials/getting_started/"><b>Getting started</b><span>A first tour, with plots.</span></a>
<a href="manual/models/"><b>Models</b><span>Every model, its dynamics and what it supports.</span></a>
<a href="manual/payoffs/"><b>Payoffs</b><span>Every contract and what it pays.</span></a>
<a href="theory/pricing/"><b>Theory</b><span>The mathematics, with proofs.</span></a>
<a href="extending/"><b>Extending the package</b><span>Your own models and payoffs.</span></a>
<a href="api/"><b>API reference</b><span>Every documented name.</span></a>
</div>
```
