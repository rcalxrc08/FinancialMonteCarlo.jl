```@raw html
<div class="fc-page-head">
<p class="fc-kicker"><span>Theory</span> The method of Longstaff and Schwartz</p>
```

# Early exercise by regression

An American option leaves a choice to its holder at every date, and its price is the value of the best choice. A simulation moves forward in time, while the best choice is computed backwards from maturity: the regression of Longstaff and Schwartz joins the two.

```@raw html
</div>
```

## The price as an optimal stopping problem

The option can be exercised at the dates ``t_1 < \dots < t_n = T`` and pays ``φ(S_{t_k})`` at the date ``t_k``. For [`BermudanOption`](@ref) these are the dates of the contract. For [`AmericanOption`](@ref) and [`BinaryAmericanOption`](@ref) they are the points of
the simulation grid after today. Write ``Z_k = D_{t_k} φ(S_{t_k})`` for the discounted payoff and ``\mathcal{F}_k`` for the path up to ``t_k``. A strategy is a stopping time ``τ``: the decision to stop at ``t_k`` can use the path up to ``t_k`` and nothing after it.

```math
V_0 = \sup_{τ}\, \mathbb{E}(Z_τ) .
```

!!! theorem "Dynamic programming"
    Let ``U_n = Z_n`` and ``U_k = \max\left(Z_k,\, \mathbb{E}(U_{k+1} | \mathcal{F}_k)\right)`` for ``k < n``. Then ``V_0 = \mathbb{E}(U_1)``, and the strategy that stops at the first date where ``U_k = Z_k`` attains it.

!!! details "Proof"
    By construction ``U_k \ge Z_k`` and ``U_k \ge \mathbb{E}(U_{k+1} | \mathcal{F}_k)``: ``U`` is a supermartingale above ``Z``. For any stopping time ``τ``, by optional stopping,

    ```math
    \mathbb{E}(Z_τ) \le \mathbb{E}(U_τ) \le \mathbb{E}(U_1) .
    ```

    Let ``τ^* = \min\{k : U_k = Z_k\}``, which exists because ``U_n = Z_n``. Before ``τ^*`` the maximum is the second term, ``U_k = \mathbb{E}(U_{k+1} | \mathcal{F}_k)``, so ``U`` stopped at ``τ^*`` is a martingale and ``\mathbb{E}(U_1) = \mathbb{E}(U_{τ^*}) = \mathbb{E}(Z_{τ^*})``.

So the holder compares, at each date, the payoff now with the continuation value ``C_k = \mathbb{E}(U_{k+1} | \mathcal{F}_k)``. When the price is a Markov process, as in all the models of the package but Heston, ``C_k`` is a function of ``S_{t_k}`` alone. In Heston it depends on the variance too.

## The regression

A conditional expectation is a projection: among all the functions ``g`` of ``S_{t_k}``, ``\mathbb{E}(Y | S_{t_k})`` is the one that minimises ``\mathbb{E}\left((Y - g(S_{t_k}))^2\right)``. Least squares over the simulated paths, on a few basis functions, approximates it. The algorithm
goes backwards from maturity, and keeps for each path the value ``V_i`` of its exercise and its date ``τ_i``:

1. at maturity ``V_i = φ(S^i_T)`` and ``τ_i = T``;
2. at the date ``t_k``, on the paths where ``φ(S^i_{t_k}) > 0``, regress ``V_i\, D_{τ_i} / D_{t_k}`` on ``1, x_i, x_i^2``, with ``x_i = (S^i_{t_k} - S_0)/S_0``;
3. where ``φ(S^i_{t_k})`` is above the fitted value, exercise: ``V_i = φ(S^i_{t_k})`` and ``τ_i = t_k``;
4. after the first date, the price is ``\frac1N \sum_i D_{τ_i} V_i``.

The fitted value is used only for the decision. What is averaged is always a payoff of the simulated path, so an error of the regression changes the date of an exercise, not the amount.

!!! theorem "A lower bound"
    Let ``\hat τ`` be the strategy that a regression defines, whatever its basis and its coefficients. On paths that are independent of those of the regression, ``\mathbb{E}(Z_{\hat τ}) \le V_0``.

!!! details "Proof"
    Given the coefficients, the decision at ``t_k`` is a function of ``S_{t_k}``, so ``\hat τ`` is a stopping time and ``\mathbb{E}(Z_{\hat τ})`` is one of the values whose supremum is ``V_0``.

The package fits and prices on the same paths, as in the original paper: the strategy then knows something of the future of the paths it was fitted on, which adds a small upward bias of order ``1/N``. As the paths and then the basis grow, the price converges to ``V_0``
(Clément, Lamberton and Protter, [An analysis of a least squares regression method for American option pricing](https://doi.org/10.1007/s007800200071), 2002). With the basis fixed at three functions what remains is the lower bound, close to the price near the
money and in one dimension.

!!! details "Why the return and not the price"
    The coefficients solve the normal equations, a system of three equations whose matrix has the sums of ``1, x, \dots, x^4``. With prices around 100 in place of ``x`` its entries would go from the number of paths to ``10^8`` times it, and the fit would lose digits to rounding. The return from the
    spot is of order ``10^{-1}``, and spans the same functions: the parabola is the same, only its rounding changes.

## A check

Without dividends an American call is never exercised early, and it is worth the European one. A put is worth more than the European put:

```@example early
using FinancialMonteCarlo
model, underlying, zero_rate = BlackScholesProcess(0.2), Underlying(100.0), ZeroRate(0.05)
mc = MonteCarloConfiguration(100_000, 50; sampling = AntitheticMC())
pair(is_call) = [EuropeanOption(1.0, 100.0, is_call), AmericanOption(1.0, 100.0, is_call)]
call, put = [pricer(model, underlying, zero_rate, mc, pair(is_call)) for is_call in (true, false)]
(european = (; call = call[1], put = put[1]), american = (; call = call[2], put = put[2]))
```

The American call comes out about 0.4% below the European one on the same paths, although the two are worth the same: this is the lower bound at work. A parabola is not the continuation value, so the fitted strategy exercises on some paths where waiting is worth more.
The put is above the European put by the value of the early exercise.

!!! details "Why the call is not exercised"
    Let ``r \ge 0`` and no dividends. By Jensen's inequality, and since the discounted price is a martingale,

    ```math
    \mathbb{E}\left(\frac{D_T}{D_t}\,(S_T - K)^+ \,\Big|\, \mathcal{F}_t\right) \ge \left(S_t - \frac{D_T}{D_t}\, K\right)^+ \ge (S_t - K)^+ .
    ```

    Waiting is worth at least as much as the exercise at every date.

The paths of an American or Bermudan option are collected on the host, also in `CudaMode`: each regression needs all of them. The computation is differentiable by every back-end: the decisions are constant under a small move of the inputs, and by the theorem of
dynamic programming a small change of the best strategy does not change the price at first order.
