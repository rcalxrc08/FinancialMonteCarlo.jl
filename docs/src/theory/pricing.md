```@raw html
<div class="fc-page-head">
<p class="fc-kicker"><span>Theory</span> The law under which every model is simulated</p>
```

# Models and martingales

A model is simulated under the risk neutral measure: the price of the asset, with its dividends reinvested and discounted, has to be a martingale. This page derives the drift that makes it one in every model of the package, and the closed forms that
follow for the mixture, the shifted models and the exchange option.

```@raw html
</div>
```

## The price as an expectation

The zero rate ``r_t`` and the dividend yield ``d_t`` are deterministic, a number or a curve, and ``μ_t = r_t - d_t``. Write ``D_T = e^{-\int_0^T r_s\,ds}`` for the discount factor and ``F_t = S_0\, e^{\int_0^t μ_s\,ds}`` for the forward.

!!! definition "Risk neutral model"
    A model is risk neutral when

    ```math
    M_t = \frac{S_t}{F_t}
    ```

    is a martingale. The price of a contract that pays ``Φ``, a function of the path up to ``T``, is ``V_0 = D_T\, \mathbb{E}(Φ)``.

In particular ``\mathbb{E}(S_T) = F_T`` in every model: a [`Forward`](@ref) is worth ``D_T F_T = S_0 e^{-\int_0^T d_s\,ds}`` whatever the volatility, the jumps and the correlation. It is the first check of a new model:

```@example pricing
using FinancialMonteCarlo
underlying, zero_rate = Underlying(100.0, 0.01), ZeroRate(0.02)
mc = MonteCarloConfiguration(200_000, 10; sampling = AntitheticMC())
models = (
    BlackScholesProcess(0.2),
    HestonProcess(0.5, 0.2, 0.0, 2.0, -0.7, 0.04),
    MertonProcess(0.2, 3.0, -0.05, 0.1),
    KouProcess(0.2, 5.0, 0.3, 30.0, 20.0),
    VarianceGammaProcess(0.2, -0.1, 0.2),
    NormalInverseGaussianProcess(0.2, -0.1, 0.2),
    LogNormalMixture((0.2, 0.3), (0.4,)),
)
exact = 100 * exp(-0.01)
forward_error(m) = pricer(m, underlying, zero_rate, mc, Forward(1.0)) - exact
[nameof(typeof(m)) => forward_error(m) for m in models]
```

The differences are of a few cents at most on a forward of 99: the error of the simulation with 200 000 paths.

## The drift of a Lévy model

In the models of this family the log return is a drift plus a Lévy process ``L``: independent increments, whose law depends only on the length of the interval. Its characteristic exponent ``ψ`` is defined by

```math
\mathbb{E}\left(e^{u L_t}\right) = e^{t\, ψ(u)} .
```

!!! theorem "Martingale drift"
    Let ``ψ(1)`` be finite. The price

    ```math
    S_t = S_0 \exp\left(\int_0^t μ_s\,ds - ψ(1)\, t + L_t\right)
    ```

    is risk neutral, and no other constant in place of ``ψ(1)`` makes it so.

!!! details "Proof"
    ``M_t = e^{L_t - ψ(1) t}``. For ``s < t`` the increment ``L_t - L_s`` is independent of the path up to ``s`` and has the law of ``L_{t-s}``, so

    ```math
    \mathbb{E}(M_t \,|\, \mathcal{F}_s) = M_s\, e^{-ψ(1)(t - s)}\, \mathbb{E}\left(e^{L_t - L_s}\right) = M_s .
    ```

    With a constant ``c`` in place of ``ψ(1)`` the same computation gives ``M_s\, e^{(ψ(1) - c)(t - s)}``, which is ``M_s`` only for ``c = ψ(1)``.

The exponents of the models of the package:

| Model | ``L_t`` | ``ψ(1)`` | Finite when |
|:--|:--|:--|:--|
| Black-Scholes | ``σ W_t`` | ``\frac{σ^2}{2}`` | always |
| Merton | ``σ W_t + \sum_{i \le N_t} Y_i``, ``Y`` normal | ``\frac{σ^2}{2} + λ\left(e^{μ_J + σ_J^2/2} - 1\right)`` | always |
| Kou | ``σ W_t + \sum_{i \le N_t} Y_i``, ``Y`` double exponential | ``\frac{σ^2}{2} + λ\left(\frac{p}{λ_+ - 1} - \frac{1 - p}{λ_- + 1}\right)`` | ``λ_+ > 1`` |
| Variance Gamma | ``θ G_t + σ W_{G_t}``, ``G`` gamma | ``-\frac{1}{κ} \log\left(1 - θκ - \frac{σ^2 κ}{2}\right)`` | ``θκ + \frac{σ^2 κ}{2} < 1`` |
| Normal Inverse Gaussian | ``θ I_t + σ W_{I_t}``, ``I`` inverse Gaussian | ``\frac{1}{κ}\left(1 - \sqrt{1 - 2θκ - σ^2 κ}\right)`` | ``2θκ + σ^2 κ \le 1`` |

The last column is what the constructors check, with a `DomainError` when it fails: without it the forward is infinite and there is no risk neutral drift.

!!! details "Derivation of the exponents"
    *Diffusion.* ``σ W_t`` is normal with variance ``σ^2 t``, so ``ψ(u) = σ^2 u^2 / 2``. The exponents of independent terms add up.

    *Jumps.* Let ``N`` be a Poisson process of intensity ``λ``, independent of the sizes ``Y_i``, and ``φ_Y(u) = \mathbb{E}(e^{uY})``. Conditioning on the number of jumps,

    ```math
    \mathbb{E}\left(e^{u \sum_{i \le N_t} Y_i}\right) = \sum_{n=0}^{\infty} e^{-λt} \frac{(λt)^n}{n!}\, φ_Y(u)^n = e^{λ t (φ_Y(u) - 1)} ,
    ```

    so the jumps add ``λ(φ_Y(u) - 1)`` to the exponent. For Merton ``φ_Y(1) = e^{μ_J + σ_J^2/2}``. For Kou

    ```math
    φ_Y(1) - 1 = p\, \frac{λ_+}{λ_+ - 1} + (1 - p)\, \frac{λ_-}{λ_- + 1} - 1 = \frac{p}{λ_+ - 1} - \frac{1 - p}{λ_- + 1} ,
    ```

    where the integral of the up jumps, ``\int_0^\infty λ_+ e^{y - λ_+ y}\,dy``, converges only for ``λ_+ > 1``.

    *Time change.* Let ``L_t = θ G_t + σ W_{G_t}``, with a subordinator ``G`` independent of ``W`` and of exponent ``ψ_G``. Given ``G_t`` the variable is normal with mean ``θ G_t`` and variance ``σ^2 G_t``, so

    ```math
    \mathbb{E}\left(e^{u L_t}\right) = \mathbb{E}\left(e^{(θu + σ^2 u^2 / 2)\, G_t}\right) = e^{t\, ψ_G(θu + σ^2 u^2 / 2)} .
    ```

    A gamma subordinator of mean ``t`` and variance ``κt`` has ``ψ_G(v) = -\frac1κ \log(1 - κv)``, an inverse Gaussian one of the same mean and variance ``ψ_G(v) = \frac1κ (1 - \sqrt{1 - 2κv})``. In both, ``v = θ + σ^2/2`` gives ``ψ(1)``.

The Fourier methods of FinancialFFT.jl use the same exponents, at every ``u``: its documentation derives ``ψ(1)`` with Symbolics and checks at build time that it equals the drift of these simulations
([Martingale correction](https://rcalxrc08.github.io/FinancialFFT.jl/models/#Martingale-correction)). So the Monte Carlo and the Fourier prices of a model are prices of the same model.

## Stochastic and local volatility

In [Heston](@ref) and in the [LogNormal mixture](@ref) the log return is a diffusion whose variance ``v_t`` changes along the path,

```math
dX_t = \left(μ_t - \frac{v_t}{2}\right) dt + \sqrt{v_t}\, dW_t .
```

By Itô's formula ``dM_t = M_t \sqrt{v_t}\, dW_t``: the term ``-v_t/2`` is the exact counterpart of ``ψ(1)``, step by step in time. ``M`` is then a local martingale, and a martingale when ``v`` is bounded, as in the mixture, where
``\min_i η_i^2 \le σ^2(t, x) \le \max_i η_i^2``. In Heston ``v`` is not bounded, and ``M`` is a martingale for every value of the parameters by a result of its own (Andersen and Piterbarg,
[Moment explosions in stochastic volatility models](https://doi.org/10.1007/s00780-006-0011-7), 2007).

!!! theorem "The law of the lognormal mixture"
    Let ``p_i(t, \cdot)`` be the density of ``X_t`` under Black-Scholes with volatility ``η_i``, let the weights ``λ_i`` be positive with sum one, and

    ```math
    σ^2(t, x) = \frac{\sum_i λ_i η_i^2\, p_i(t, x)}{\sum_i λ_i\, p_i(t, x)} .
    ```

    The diffusion with local volatility ``σ(t, x)`` has density ``p(t, x) = \sum_i λ_i\, p_i(t, x)`` at every time. So the price of a European payoff is ``\sum_i λ_i`` times its Black-Scholes price with volatility ``η_i``.

!!! details "Proof"
    Each ``p_i`` solves the Fokker-Planck equation of its own model,

    ```math
    \partial_t p_i = -\partial_x\left[\left(μ_t - \frac{η_i^2}{2}\right) p_i\right] + \frac12\, \partial_{xx}\left[η_i^2\, p_i\right] .
    ```

    Multiply by ``λ_i`` and sum. The volatilities enter only through ``\sum_i λ_i η_i^2 p_i``, which is ``σ^2 p`` by the definition of ``σ^2``:

    ```math
    \partial_t p = -\partial_x\left[\left(μ_t - \frac{σ^2}{2}\right) p\right] + \frac12\, \partial_{xx}\left[σ^2\, p\right] .
    ```

    This is the Fokker-Planck equation of the diffusion with local volatility ``σ``, with the same initial condition, a point mass at zero. Its solution is unique (Brigo and Mercurio,
    [Lognormal-mixture dynamics](https://doi.org/10.1142/S0219024902001511), 2002), so ``p`` is the density of ``X_t``.

    A European price is linear in the density at maturity, which gives the second statement.

The theorem is about the law at one time. The joint law at two times is not a mixture of the Black-Scholes ones, so a barrier or an American option has no such formula and needs the paths.

## Shifted models

!!! theorem "A shift of the model is a shift of the strike"
    Let ``\tilde S`` be a risk neutral model started from ``S_0``, ``α < 1`` and ``S_t = (1 - α)\, \tilde S_t + α F_t``. Then ``S`` is risk neutral, and

    ```math
    (S_T - K)^+ = \left((1 - α)\, \tilde S_T - (K - α F_T)\right)^+ .
    ```

!!! details "Proof"
    ``S_t / F_t = (1 - α)\, \tilde S_t / F_t + α`` is a martingale plus a constant, and ``S_0 = (1 - α) S_0 + α S_0``. The second statement is the definition of ``S_T``, with the deterministic term moved next to the strike.

So any closed form of the model prices the shifted one, with the spot ``(1 - α) S_0`` and the strike ``K - α F_T``, when this is positive. The implied volatility has a skew even when ``\tilde S`` is Black-Scholes: with ``0 < α < 1`` the instantaneous volatility
of ``S`` is ``σ (S_t - α F_t) / S_t``, which grows with the price, and with ``α < 0`` it falls.

## Two assets

[`MultivariateBlackScholesProcess`](@ref) correlates the Brownian motions of ``n`` Black-Scholes models. Each component is a Black-Scholes model by itself, and one contract on two of them has a closed form.

!!! theorem "Exchange option (Margrabe)"
    Let ``S^1`` and ``S^2`` be Black-Scholes with constant volatilities ``σ_1``, ``σ_2``, dividends ``d_1``, ``d_2`` and correlation ``ρ``. The contract that pays ``(S^1_T - S^2_T)^+`` is worth the Black-Scholes call with spot ``S^1_0``, strike ``S^2_0``, rate
    ``d_2``, dividend ``d_1`` and volatility

    ```math
    σ = \sqrt{σ_1^2 + σ_2^2 - 2ρσ_1σ_2} .
    ```

!!! details "Proof"
    Take the second asset, with its dividends reinvested, as the numeraire: the measure ``\mathbb{Q}^2`` has density ``M^2_T`` with respect to the risk neutral one. Then

    ```math
    V_0 = D_T\, \mathbb{E}\left((S^1_T - S^2_T)^+\right) = S^2_0\, e^{-d_2 T}\, \mathbb{E}^{2}\left((R_T - 1)^+\right) , \qquad R_t = \frac{S^1_t}{S^2_t} .
    ```

    By Girsanov ``W^1_t - ρσ_2 t`` and ``W^2_t - σ_2 t`` are Brownian motions under ``\mathbb{Q}^2``. So ``\log R_t`` has the Brownian part ``σ_1 W^1 - σ_2 W^2``, whose variance is ``σ^2 t``, and ``R_t\, e^{-(d_2 - d_1) t}`` is a martingale. The expectation is
    then the undiscounted Black-Scholes call on ``R``, with drift ``d_2 - d_1``, spot ``S^1_0/S^2_0`` and strike 1. Multiplying by ``S^2_0`` rescales spot and strike.

```@example pricing
using FinancialToolbox: blsprice
σ1, σ2, ρ, d1, d2, T = 0.2, 0.3, 0.5, 0.01, 0.02, 1.0
model = MultivariateBlackScholesProcess(BlackScholesProcess(σ1), BlackScholesProcess(σ2), ρ)
underlyings = (Underlying(100.0, d1), Underlying(95.0, d2))
S1, S2 = simulate(model, underlyings, ZeroRate(0.02), MonteCarloConfiguration(400_000, 1), T)
simulated = exp(-0.02 * T) * sum(max.(S1[:, end] .- S2[:, end], 0)) / 400_000
σ = sqrt(σ1^2 + σ2^2 - 2ρ * σ1 * σ2)
(simulated = simulated, exact = blsprice(100.0, 95.0, d2, T, σ, d1))
```

How each of these models is turned into paths is in [From a model to its paths](@ref).
