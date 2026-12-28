```@raw html
<div class="fc-page-head">
<p class="fc-kicker"><span>Theory</span> What is exact, and what depends on the time step</p>
```

# From a model to its paths

The paths live on the grid ``t_k = k\,T/n``, ``k = 0, \dots, n``. For most models of the package their law on the grid is exactly the one of the model, for any ``n``, so a European payoff needs one step. Two models need an Euler scheme, whose error
goes to zero as the steps grow. And a payoff that looks at the whole path sees only the grid.

```@raw html
</div>
```

## Exact simulation

!!! theorem "Lévy models are exact on the grid"
    Let ``X_t = \int_0^t μ_s\,ds - ψ(1)\,t + L_t`` with ``L`` a Lévy process, and let ``ξ_1, \dots, ξ_n`` be independent draws with the law of ``L_{T/n}``. Then

    ```math
    X_{t_k} = X_{t_{k-1}} + \int_{t_{k-1}}^{t_k} μ_s\,ds - ψ(1)\,\frac{T}{n} + ξ_k , \qquad k = 1, \dots, n ,
    ```

    has the joint law of the model at ``t_1, \dots, t_n``.

!!! details "Proof"
    The increments ``L_{t_k} - L_{t_{k-1}}`` are independent and all have the law of ``L_{T/n}``, by the definition of a Lévy process. The vector ``(L_{t_1}, \dots, L_{t_n})`` is a function of them, their partial sums, and the drift is deterministic.

The rates and the dividends enter through their integral over the step, which is exact for a [`RateCurve`](@ref), linear between its nodes, and for an [`ImpliedCurve`](@ref), constant between them. What is left is to draw ``L_{T/n}``.

- **Black-Scholes**: ``σ\sqrt{T/n}\, Z``, with ``Z`` a standard normal.
- **Bachelier**: the price itself is ``S_{t_k} = e^{\int_0^{t_k} μ_s\,ds} (S_0 + σ W_{t_k})``, with ``W`` drawn in the same way.
- **Merton and Kou**: the normal of the diffusion plus the jumps of the step ([Jumps](@ref)).
- **Variance Gamma and Normal Inverse Gaussian**: ``θ\,Δτ + σ\sqrt{Δτ}\,Z``, with ``Δτ`` the increment of the subordinator over the step, gamma or inverse Gaussian, and ``Z`` independent of it. Given ``Δτ`` this is the law of ``θ\,Δτ + σ W_{Δτ}``.
- **Correlated Black-Scholes**: the vector ``C Z``, with ``C C^\top = ρ`` the Cholesky factorisation and ``Z`` a vector of independent normals: its covariance is ``C\, \mathbb{E}(Z Z^\top)\, C^\top = ρ``.

## Jumps

The jumps of Merton and Kou are not discretised: each has its own time and size, and it moves all the points of the grid after it.

!!! theorem "The times of the jumps"
    Let ``N`` be a Poisson process of intensity ``λ``. Then

    1. the times between jumps are independent, exponential with rate ``λ``;
    2. given ``N_T = m``, the times of the jumps have the law of ``m`` independent uniforms on ``[0, T]``, sorted.

!!! details "Proof"
    The first statement: ``\mathbb{P}(τ_1 > t) = \mathbb{P}(N_t = 0) = e^{-λt}``, and after each jump the process starts afresh, because its increments are independent and stationary.

    The second: the times ``t_1 < \dots < t_m`` with no other jump before ``T`` have density

    ```math
    \left(\prod_{i=1}^{m} λ e^{-λ(t_i - t_{i-1})}\right) e^{-λ(T - t_m)} = λ^m e^{-λT} , \qquad t_0 = 0 .
    ```

    Divided by ``\mathbb{P}(N_T = m) = e^{-λT} (λT)^m / m!`` it is ``m!/T^m``, a constant: the density of ``m`` sorted uniforms.

Plain Monte Carlo draws the times with the first statement. Antithetic and Sobol sampling use the second: one uniform gives the number of jumps, by inversion of the Poisson distribution, and each jump then takes one uniform for its time and one for its size. So
the antithetic path mirrors the jumps too, with ``1 - u`` for every uniform ``u``, and a path is a point of a unit cube, which is what a Sobol sequence needs.

The size of a jump is always drawn by inversion, ``Y = Q(U)`` with ``Q`` the quantile function of its law:

```math
Q(u) = μ_J + σ_J\, Φ^{-1}(u) \quad \text{(Merton)}, \qquad
Q(u) = \begin{cases} \frac{1}{λ_-} \log \frac{u}{1 - p} & u < 1 - p \\[4pt] -\frac{1}{λ_+} \log \frac{1 - u}{p} & u \ge 1 - p \end{cases} \quad \text{(Kou)} .
```

For Kou one could draw the sign first, up with probability ``p``, and then the size. The law is the same, but the path would jump when ``p`` moves. ``Q`` is continuous in ``p``, even at ``u = 1 - p`` where both branches are zero, so the derivative of the simulated
price with respect to ``p`` is complete ([Automatic differentiation](@ref autodiff)).

## Euler schemes

In Heston and in the lognormal mixture the variance depends on the path. Over a step of length ``h = T/n`` it is kept at its value ``v_k`` at the start of the step:

```math
X_{k+1} = X_k + \int_{t_k}^{t_{k+1}} μ_s\,ds - \frac{v_k}{2}\, h + \sqrt{v_k h}\, Z_{k+1} .
```

In the mixture ``v_k = σ^2(t_k, X_k)``. In Heston the variance has its own step, with a normal correlated to ``Z`` and a floor ``ε``, a tiny positive number:

```math
v_{k+1} = \max\left(v_k + κ^*(θ^* - v_k)\, h + σ\sqrt{v_k h}\, \left(ρ Z_{k+1} + \sqrt{1 - ρ^2}\, Z'_{k+1}\right),\; ε\right) .
```

!!! theorem "The Euler scheme keeps the forward"
    Whatever the step ``h``, the scheme above has ``\mathbb{E}(S_{t_k}) = F_{t_k}`` at every point of the grid, in both models.

!!! details "Proof"
    ``v_k`` is a function of the normals up to the step ``k``, and ``Z_{k+1}`` is independent of them. Given the past,

    ```math
    \mathbb{E}\left(e^{-\frac{v_k}{2} h + \sqrt{v_k h}\, Z_{k+1}}\right) = e^{-\frac{v_k}{2} h}\, e^{\frac{v_k h}{2}} = 1 ,
    ```

    so ``S_{t_k} / F_{t_k}`` is a martingale on the grid. The proof uses nothing of how ``v_{k+1}`` is computed: the floor does not matter.

This is why the scheme is written for the logarithm of the price: an Euler step on ``S`` could give a negative one. The variance of ``X_T``, and with it the smile, still depends on ``h``. For smooth coefficients the error of a European price is proportional to ``h``. Two
cases are worse:

- **Heston when ``2κθ < σ^2``** (the Feller condition fails): the variance reaches zero, where ``\sqrt v`` is not smooth, and the floor lifts its mean. The bias fades slowly with ``h``, see [#55](https://github.com/rcalxrc08/FinancialMonteCarlo.jl/issues/55).
- **A mixture of very different volatilities**: ``σ(t, x)`` changes sharply with ``x`` near ``t = 0``, over a distance that shrinks with ``\sqrt t``.

The remedy in both is more steps. The price of a call against the closed form of the mixture:

```@example schemes
using FinancialMonteCarlo
using FinancialToolbox: blsprice
mixture = LogNormalMixture((0.15, 0.3), (0.4,))
component(σ) = blsprice(100.0, 110.0, 0.02, 1.0, σ, 0.01)
exact = 0.4 * component(0.15) + 0.6 * component(0.3)
call = EuropeanOption(1.0, 110.0)
errors = map((5, 20, 80)) do n
    mc = MonteCarloConfiguration(200_000, n; sampling = AntitheticMC())
    n => pricer(mixture, Underlying(100.0, 0.01), ZeroRate(0.02), mc, call) - exact
end
```

Four times as many steps divide the error by about 2.4, and not by 4 as an error proportional to ``h`` would: the volatilities of this mixture are 15% and 30%, the second case above. The error of the simulation, about 0.02 here, is of the size of the last value.

## What a payoff sees of the path

A barrier, an average or an exercise right defined at every instant is evaluated at the points of the grid only. This error is there also when the paths are exact.

**Barriers.** A path that crosses the barrier between two points and comes back is counted as alive: a knock-out is worth more than with continuous monitoring, a knock-in less, by an amount of order ``\sqrt{h}``. The first term of the error is a shift of the
barrier.

!!! theorem "Continuity correction (Broadie, Glasserman and Kou)"
    Under Black-Scholes let ``V(H)`` be the price of a single barrier option monitored continuously at ``H``, and ``V_n(H)`` its price when monitored at ``n`` equally spaced dates. Then

    ```math
    V_n(H) = V\left(H\, e^{\pm β σ \sqrt{T/n}}\right) + o\left(\frac{1}{\sqrt n}\right) , \qquad β = -\frac{ζ(1/2)}{\sqrt{2π}} \approx 0.5826 ,
    ```

    with ``+`` for a barrier above the spot and ``-`` for one below.

The proof is in [A continuity correction for discrete barrier options](https://doi.org/10.1111/1467-9965.00035) (1997). The constant is the mean overshoot of a random walk of standard normal steps over a high level: when a walk is first seen beyond the barrier, it is beyond by
``β σ\sqrt{h}`` on average. The formula goes both ways: it gives the closed form for a contract monitored on dates, and the barrier to simulate for one monitored continuously.

```@example schemes
using FinancialToolbox: blsdownout
S0, K, H, r, T, σ, d, n = 100.0, 100.0, 90.0, 0.02, 1.0, 0.2, 0.01, 50
mc = MonteCarloConfiguration(200_000, n; sampling = AntitheticMC())
option = BarrierOptionDownOut(T, K, H)
simulated = pricer(BlackScholesProcess(σ), Underlying(S0, d), ZeroRate(r), mc, option)
continuous = blsdownout(S0, K, r, T, σ, d, H)
corrected = blsdownout(S0, K, r, T, σ, d, H * exp(-0.5826 * σ * sqrt(T / n)))
(; simulated, continuous, corrected)
```

**Averages.** ``A_T = \frac{1}{n+1} \sum_k S_{t_k}`` is the contract itself when the fixings are on the grid, and an approximation of ``\frac1T \int_0^T S_t\,dt`` otherwise.

**Early exercise.** An American option is priced as a Bermudan with an exercise date at every step, see [Early exercise by regression](@ref).
