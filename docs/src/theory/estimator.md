```@raw html
<div class="fc-page-head">
<p class="fc-kicker"><span>Theory</span> The error, and how to make it smaller</p>
```

# The Monte Carlo estimator

The price is an expectation, and the estimate is an average over ``N`` simulated paths. This page gives its error, the variance that each sampling leaves, and the variance of a sensitivity computed by bumping an input.

```@raw html
</div>
```

## The error of an average

Let ``Y = D_T\, Φ(\text{path})`` be the discounted payoff of one path, with variance ``s^2 = \operatorname{Var}(Y)``, and let ``Y_1, \dots, Y_N`` be independent copies of it.

!!! theorem "Monte Carlo estimate"
    ``P_N = \frac1N \sum_{i=1}^{N} Y_i`` has mean ``V_0`` and variance ``s^2/N``, and

    ```math
    \sqrt N\, \frac{P_N - V_0}{\hat s_N} \longrightarrow \mathcal{N}(0, 1) , \qquad \hat s_N^2 = \frac{1}{N - 1} \sum_{i=1}^{N} (Y_i - P_N)^2 .
    ```

!!! details "Proof"
    Mean and variance follow from linearity and independence. The central limit theorem gives the limit with ``s`` in place of ``\hat s_N``. By the law of large numbers ``\hat s_N \to s``, and Slutsky's theorem allows the exchange.

[`variance`](@ref) returns ``\hat s_N^2``, the variance per path, and [`confinter`](@ref) the interval ``P_N \pm q\, \hat s_N / \sqrt N``, with ``q`` the quantile of the Student distribution with ``N - 1`` degrees of freedom, which is the normal one for all
practical ``N``. The error does not depend on the number of time steps or of assets, and halving it takes four times the paths. The samplings below work on ``s`` instead.

The interval measures the statistical error only. The error of an Euler scheme or of a barrier seen on a grid stays the same when ``N`` grows ([From a model to its paths](@ref)).

## Antithetic variates

The payoff is a function ``Y = f(Z)`` of the normals ``Z`` of the path. `AntitheticMC` prices the path of ``Z`` and the path of ``-Z``, which has the same law. Split ``f`` in its even and odd parts,

```math
f_e(z) = \frac{f(z) + f(-z)}{2} , \qquad f_o(z) = \frac{f(z) - f(-z)}{2} .
```

!!! theorem "What the pairs remove"
    ``\operatorname{Var}(f(Z)) = \operatorname{Var}(f_e(Z)) + \operatorname{Var}(f_o(Z))``. The average over ``N/2`` antithetic pairs has mean ``V_0`` and variance

    ```math
    \frac{2 \operatorname{Var}(f_e(Z))}{N} .
    ```

    So the pairs beat ``N`` independent paths exactly when ``\operatorname{Var}(f_e) < \operatorname{Var}(f_o)``. This holds, at worst with equality, when ``f`` is monotone in each of its arguments.

!!! details "Proof"
    ``f_e f_o`` is odd and ``Z`` is symmetric, so ``\mathbb{E}(f_e(Z) f_o(Z)) = 0``. Also ``\mathbb{E}(f_o(Z)) = 0``. The two parts are uncorrelated and their variances add up.

    The average of a pair is ``f_e(Z)``, and there are ``N/2`` independent pairs: this gives the mean and the variance. Independent paths have ``(\operatorname{Var}(f_e) + \operatorname{Var}(f_o))/N``.

    For the last statement, ``\operatorname{Cov}(f(Z), f(-Z)) = \operatorname{Var}(f_e) - \operatorname{Var}(f_o)``, so it is enough that ``\operatorname{Cov}(f(Z), g(Z)) \ge 0`` for two increasing functions ``f`` and ``g``, applied to ``g(z) = -f(-z)`` (where ``f`` is decreasing in an argument,
    change the sign of that argument first). In dimension one take an independent copy ``Z'``: ``(f(Z) - f(Z'))(g(Z) - g(Z')) \ge 0``, and its expectation is ``2 \operatorname{Cov}(f(Z), g(Z))``. In more dimensions condition on the first argument,

    ```math
    \operatorname{Cov}(f, g) = \mathbb{E}\left(\operatorname{Cov}(f, g \,|\, Z_1)\right) + \operatorname{Cov}\left(\mathbb{E}(f | Z_1),\, \mathbb{E}(g | Z_1)\right) .
    ```

    The first term is positive by induction. In the second both conditional expectations are increasing in ``Z_1``, and the case of dimension one applies.

A call and a put under Black-Scholes are monotone in every normal, and the pairs help. A straddle is almost even in ``Z``, and the pairs make it worse, up to twice the variance:

```@example estimator
using FinancialMonteCarlo
model, underlying, zero_rate = BlackScholesProcess(0.2), Underlying(100.0, 0.01), ZeroRate(0.02)
plain = MonteCarloConfiguration(100_000, 1)
pairs = MonteCarloConfiguration(100_000, 1; sampling = AntitheticMC())
call, put = EuropeanOption(1.0, 100.0), EuropeanOption(1.0, 100.0, false)
ratio(payoff) = variance(model, underlying, zero_rate, pairs, payoff) / variance(model, underlying, zero_rate, plain, payoff)
(call = ratio(call), put = ratio(put), straddle = ratio(call + put))
```

[`variance`](@ref) and [`confinter`](@ref) are computed from the averages of the pairs, which are the independent samples: with the paths taken one by one the interval of the call would be too wide, and the one of the straddle too narrow.

## Control variates

A control is a contract ``X`` whose exact price ``\mathbb{E}(X)`` is known, priced on the same paths. `ControlVariates` corrects each payoff by the error made on the control,

```math
Y_i + c\, (X_i - \mathbb{E}(X)) .
```

!!! theorem "The optimal coefficient"
    The corrected average has mean ``V_0`` for every ``c``, and its variance is smallest for

    ```math
    c^* = -\frac{\operatorname{Cov}(X, Y)}{\operatorname{Var}(X)} , \qquad \text{where it is} \qquad (1 - ρ^2)\, \frac{\operatorname{Var}(Y)}{N} ,
    ```

    with ``ρ`` the correlation of ``X`` and ``Y``. If ``\mathbb{E}(X)`` is replaced by its average over an independent run of ``M`` paths, the variance with ``c^*`` is

    ```math
    (1 - ρ^2)\, \frac{\operatorname{Var}(Y)}{N} + ρ^2\, \frac{\operatorname{Var}(Y)}{M} .
    ```

!!! details "Proof"
    The correction has mean zero. The variance of ``Y + cX`` is ``\operatorname{Var}(Y) + 2c \operatorname{Cov}(X, Y) + c^2 \operatorname{Var}(X)``, a parabola in ``c`` with minimum at ``c^*``, where it is ``\operatorname{Var}(Y) - \operatorname{Cov}(X, Y)^2 / \operatorname{Var}(X)``.

    With the average ``\bar X_M`` of an independent run, the estimate is ``\bar Y_N + c \bar X_N - c \bar X_M``. The last term is independent of the others and adds ``c^2 \operatorname{Var}(X)/M``, which for ``c = c^*`` is ``ρ^2 \operatorname{Var}(Y)/M``.

The coefficient is estimated on a pilot run, whose seed and paths are its own: given the pilot, ``c`` is a constant and the estimate has no bias. The second formula says why the exact price of the control matters. A pilot is short, ``M \ll N``, and with the mean of
the pilot in place of ``\mathbb{E}(X)`` the second term is larger than the variance one started from. Pass the exact price with `price`; for a [`Forward`](@ref) it is known.

```@example estimator
control = ControlVariates(Forward(1.0), MonteCarloConfiguration(5_000, 1; seed = 1))
controlled = MonteCarloConfiguration(100_000, 1; sampling = control)
in_the_money = EuropeanOption(1.0, 80.0)
reduction(payoff) = variance(model, underlying, zero_rate, controlled, payoff) / variance(model, underlying, zero_rate, plain, payoff)
(strike_100 = reduction(call), strike_80 = reduction(in_the_money))
```

## Sobol sequences

`SobolMC` replaces the random points of the unit cube ``[0,1]^m``, one per path, with a sequence that fills it evenly. The error is then not random. For an integrand ``g`` of bounded variation ``V(g)`` in the sense of Hardy and Krause, the Koksma-Hlawka inequality is

```math
\left|\frac1N \sum_{i=1}^{N} g(u_i) - \int_{[0,1]^m} g(u)\,du\right| \le V(g)\, D^*_N , \qquad D^*_N = O\left(\frac{(\log N)^m}{N}\right) ,
```

where ``D^*_N`` is the star discrepancy of the points. The rate is close to ``1/N`` in place of ``1/\sqrt N``. The dimension ``m`` is the number of normals of a path, one per time step (two for Heston, and the uniforms of the jumps for Kou and Merton), so the gain is
largest with few steps: a European option on a model that is exact on the grid needs one. The payoffs of finance are not always of bounded variation, so the bound is a guide: the plot in [Getting started](@ref) measures the rate for a call.

The points depend on each other, so ``\hat s_N^2`` says nothing on the error: with `SobolMC`, [`variance`](@ref) and [`confinter`](@ref) are not error estimates.

## Bump and reprice

[`delta`](@ref) and [`rho`](@ref) are differences of two prices, ``(P_N(θ + h) - P_N(θ))/h``, computed with the same seed. Let ``Y(θ)`` be the discounted payoff as a function of the input, for fixed random numbers.

!!! theorem "Common random numbers"
    1. With independent paths for the two prices the variance of the difference is ``\frac{1}{N h^2}\left(\operatorname{Var} Y(θ + h) + \operatorname{Var} Y(θ)\right)``: it explodes as ``h \to 0``.
    2. With the same paths, if ``|Y(θ_1) - Y(θ_2)| \le L\, |θ_1 - θ_2|`` with ``\mathbb{E}(L^2) < \infty``, the variance is at most ``\mathbb{E}(L^2)/N`` for every ``h``.
    3. With the same paths, if ``Y`` is constant but for a jump of size ``J`` on the paths that cross a level between ``θ`` and ``θ + h``, an event of probability ``p(h) \approx q h``, the variance is ``\frac{J^2}{N h^2}\, p(h)(1 - p(h)) \approx \frac{J^2 q}{N h}``.

!!! details "Proof"
    The estimate is the average of ``N`` independent copies of ``Δ = (Y(θ + h) - Y(θ))/h``, or of the difference of two independent variables in the first case, where the variances add up. In the second ``Δ^2 \le L^2``. In the third ``Δ = J/h`` on an event of probability ``p(h)``,
    and zero otherwise.

A call is in the second case, with ``L = D_T S_T / S_0`` for the delta. The bump can be tiny, the default is ``10^{-7}``, and the result is the derivative along the paths.

A binary or a barrier option is in the third. All its sensitivity to the crossing comes from about ``N q h`` paths. **With a bump of ``10^{-7}`` there is no such path**, and the result is the derivative along the paths again, which misses that term:
it is zero for a binary, and wrong for a barrier. The bump has to be wide enough for many paths to cross, and small enough for the difference to be close to the derivative. The best compromise between ``J^2 q/(Nh)`` and the square of a bias proportional to ``h`` is
``h \propto N^{-1/3}``; for a price of 100 and ``10^5`` paths, about 1.

```@example estimator
using FinancialToolbox: blsbin
using DualNumbers
binary = BinaryEuropeanOption(1.0, 100.0)
exact = blsbin(dual(100.0, 1.0), 100.0, 0.02, 1.0, 0.2, 0.01).epsilon
(default = delta(model, underlying, zero_rate, pairs, binary), bump_of_1 = delta(model, underlying, zero_rate, pairs, binary, 1.0), exact = exact)
```

For these payoffs a smooth estimator does better than any bump. The conditional expectation given the last step is smooth, and it is what [VibratoMonteCarlo.jl](https://rcalxrc08.github.io/VibratoMonteCarlo.jl/) differentiates.
