```@raw html
<div class="fc-page-head">
<p class="fc-kicker"><span>Guide</span> Every contract, from European to American</p>
```

# Payoffs

Every contract the package prices: what it pays, its constructor, and the engine that evaluates it. A payoff holds the
terms of the contract: the maturity `T` and, depending on the contract, the strike `K`, the barriers and whether it is a
call (`isCall = true`, the default) or a put. Constructors check that maturities, strikes and barriers are positive.

```@raw html
</div>
```

```julia
EuropeanOption(1.0, 100.0)                # 1y ATM call
EuropeanOption(1.0, 100.0, false)         # 1y ATM put
BarrierOptionDownOut(1.0, 100.0, 90.0)    # down and out call, barrier at 90
DoubleBarrierOption(1.0, 100.0, 80.0, 120.0)
BermudanOption([0.25, 0.5, 0.75, 1.0], 100.0)  # exercise dates
```

## At a glance

The paths are simulated on the grid ``t_k = k\,T / n``, ``k = 0, \dots, n``, with ``S_{t_0} = S_0``. A payoff of
maturity ``T`` pays at ``T`` and is discounted with ``D_T = e^{-\int_0^T r_s\,ds}``; ``ω = 1`` for a call
(`isCall = true`, the default) and ``ω = -1`` for a put, and ``(x)^+ = \max(x, 0)``. Barriers and averages are
monitored on the grid, so they converge to their continuous counterparts as the steps grow
([What a payoff sees of the path](../theory/schemes.md#What-a-payoff-sees-of-the-path)). Several payoffs priced
together share the paths, up to the longest maturity; maturities should fall on the grid.

| Payoff | Pays | Engine | Closed form under Black-Scholes |
|:--|:--|:--|:--|
| [`Spot`](@ref) | ``S_0`` today | none | ``S_0`` |
| [`Forward`](@ref) | ``S_T`` | European | ``S_0 e^{-\int_0^T d}`` |
| [`EuropeanOption`](@ref) | ``(ω (S_T - K))^+`` | European | `blsprice` |
| [`BinaryEuropeanOption`](@ref) | ``1_{ω (S_T - K) > 0}`` | European | `blsbin` |
| [`BarrierOptionDownOut`](@ref) | ``(ω (S_T - K))^+ 1_{\min_k S_{t_k} ≥ D}`` | path dependent | `blsdownout` (continuous monitoring) |
| [`BarrierOptionDownIn`](@ref) | ``(ω (S_T - K))^+ 1_{\min_k S_{t_k} < D}`` | path dependent | `blsdownin` (continuous monitoring) |
| [`BarrierOptionUpOut`](@ref) | ``(ω (S_T - K))^+ 1_{\max_k S_{t_k} ≤ U}`` | path dependent | `blsupout` (continuous monitoring) |
| [`BarrierOptionUpIn`](@ref) | ``(ω (S_T - K))^+ 1_{\max_k S_{t_k} > U}`` | path dependent | `blsupin` (continuous monitoring) |
| [`DoubleBarrierOption`](@ref) | ``(ω (S_T - K))^+ 1_{D ≤ \min_k S_{t_k},\ \max_k S_{t_k} ≤ U}`` | path dependent | |
| [`AsianFixedStrikeOption`](@ref) | ``(ω (A_T - K))^+`` | path dependent | geometric average only |
| [`AsianFloatingStrikeOption`](@ref) | ``(ω (S_T - A_T))^+`` | path dependent | |
| [`AmericanOption`](@ref) | ``(ω (S_τ - K))^+`` at the exercise ``τ ≤ T`` | Longstaff-Schwartz | |
| [`BinaryAmericanOption`](@ref) | ``1_{ω (S_τ - K) > 0}`` at the exercise ``τ ≤ T`` | Longstaff-Schwartz | |
| [`BermudanOption`](@ref) | ``(ω (S_τ - K))^+``, ``τ`` one of the dates | Longstaff-Schwartz | |
| [`EuropeanOptionND`](@ref) | ``(ω (\sum_i S^i_T - K))^+`` | basket | |

with ``A_T = \frac{1}{n + 1} \sum_{k=0}^n S_{t_k}`` the arithmetic average on the grid, the spot included.

## How payoffs are evaluated

The generic [`payoff`](@ref) function maps the matrix of simulated paths to the vector of
discounted payouts, one per path. Each family has a generic *engine* implementing it, so a concrete
payoff only needs to describe its payout:

- **European** payoffs look at the column of the paths at maturity and call `payout(S_T, payoff)`;
- **path dependent** payoffs (barriers, Asians) receive the whole path of each simulation;
- **American** and **Bermudan** payoffs are priced with the Longstaff-Schwartz regression, using
  the exercise value `payout(S_t, payoff)` at every step (or exercise date): see
  [Early exercise by regression](@ref).

Because the paths are shared, several payoffs with different maturities can be priced on the same
simulation: the paths go up to the largest maturity and each payoff picks the time steps it needs.
For this to be exact, maturities should fall on the time grid `0:T/Nstep:T`.

## Linear

```julia
Spot()
Forward(T)
```

[`Spot`](@ref) is the underlying itself, worth ``S_0`` whatever the model and the method: in a position it is the
hedge leg (`EuropeanOption(T, K) - Δ * Spot()`). [`Forward`](@ref) pays ``S_T``, worth ``S_0 e^{-\int_0^T d}`` in every
model of the [Models](@ref): it checks the risk neutral drift of a model.

## European

```julia
EuropeanOption(T, K, isCall = true)
BinaryEuropeanOption(T, K, isCall = true)    # cash or nothing: pays 1
```

| Parameter | Meaning | Constraint |
|:--|:--|:--|
| `T` | maturity | ``T > 0`` |
| `K` | strike | ``K > 0`` |
| `isCall` | call (`true`) or put | |

Evaluated on the column of the paths at maturity only. The delta of a binary option needs a wide bump, or
[VibratoMonteCarlo.jl](https://rcalxrc08.github.io/VibratoMonteCarlo.jl/) ([Bump and reprice](../theory/estimator.md#Bump-and-reprice)). Every model has a reference price for them (see the
**Closed form** column of the [Models](@ref)).

## Barrier

```julia
BarrierOptionDownOut(T, K, D, isCall = true)   # knocked out below D
BarrierOptionDownIn(T, K, D, isCall = true)    # knocked in below D
BarrierOptionUpOut(T, K, U, isCall = true)     # knocked out above U
BarrierOptionUpIn(T, K, U, isCall = true)      # knocked in above U
DoubleBarrierOption(T, K, D, U, isCall = true) # knocked out below D or above U
```

| Parameter | Meaning | Constraint |
|:--|:--|:--|
| `T`, `K`, `isCall` | as for the European option | |
| `D`, `U` (`barrier`) | lower and upper barrier | positive; ``D < U`` |

A European payout times whether the path is alive, from its minimum and maximum on the grid (spot and maturity
included). An in and the matching out option add up to the European one, path by path. Discrete monitoring
overprices a knock-out against the continuous barrier; the usual correction moves the barrier away from the spot
by a factor ``e^{0.5826\, σ \sqrt{T/n}}`` (Broadie, Glasserman and Kou): with it, the closed forms of FinancialToolbox
(`blsdownout`, `blsdownin`, `blsupout`, `blsupin`) match the Monte Carlo prices of the four options under Black-Scholes
within 2% (`test/models/barrier_closed_form.jl`). Their pathwise Greeks (any AD backend) are biased: the indicator
does not see the paths that cross the barrier when the spot or the volatility moves
([#74](https://github.com/rcalxrc08/FinancialMonteCarlo.jl/issues/74)). [`delta`](@ref) with its default bump of ``10^{-7}`` has the same bias, because no path crosses the
barrier for so small a move: pass a wider one, about 1% of the spot ([Bump and reprice](../theory/estimator.md#Bump-and-reprice)). On the GPU the minimum and maximum are row reductions,
so no path leaves the device.

## Asian

```julia
AsianFixedStrikeOption(T, K, isCall = true)    # pays (ω (A_T - K))⁺
AsianFloatingStrikeOption(T, isCall = true)    # pays (ω (S_T - A_T))⁺
```

The average ``A_T`` is arithmetic, on the ``n + 1`` points of the grid up to maturity, the spot included. On the
GPU it is a row reduction.

## Early exercise

```julia
AmericanOption(T, K, isCall = true)
BinaryAmericanOption(T, K, isCall = true)
BermudanOption(dates, K, isCall = true)        # dates: sorted vector, the last one the maturity
```

Exercisable at every step of the grid (American) or at the given dates (Bermudan, which should fall on the grid). The
exercise policy is estimated by the Longstaff-Schwartz regression of the continuation value on ``1, x, x^2``, with
``x = (S_t - S_0) / S_0``, over the paths in the money; the price is the mean discounted payout at the estimated exercise
([Early exercise by regression](@ref)). A Bermudan with every step of the grid as a date is the
American on the same paths, and one with the maturity only is the European. American and Bermudan payoffs collect
the paths on the host, also in `CudaMode`.

## Basket

```julia
EuropeanOptionND(T, K, isCall = true)          # pays (ω (Σᵢ Sⁱ_T - K))⁺
```

On a multivariate model ([`MultivariateBlackScholesProcess`](@ref)), whose components it sums at maturity; see [Portfolios and multivariate models](@ref).

## Smiles and surfaces

A smile groups European (or binary European) options with the same maturity and different strikes, priced on the same
paths:

```julia
EuropeanOptionSmile(T, K, isCall)         # K, isCall: vectors
BinaryEuropeanOptionSmile(T, K, isCall)
EuropeanOptionSurface(T, K, isCall)       # T: a vector; K, isCall: a vector per maturity
BinaryEuropeanOptionSurface(T, K, isCall)
EuropeanOptionSmile(1.0, [90.0, 100.0, 110.0], [false, true, true])
```

`pricer`, `variance`, `confinter`, `delta` and `rho` return one value per strike, in the order of
`K`. `payoff` returns a matrix with one row per path and one column per strike, and
`FinancialMonteCarlo.payout(ST, smile)` the undiscounted payouts for one value of the underlying.

In `CudaMode`, `pricer`, `variance`, `delta`, `rho` and `payoff` return a `CuArray`, so what follows
can run on the GPU too; use `Array(prices)` to read them on the CPU. `confinter` returns a `Vector`
of tuples. The mode decides where a smile is priced: its strikes are moved to the device of the
mode once per metric, whichever device they are on. With the strikes on the GPU already, implied
volatilities need no transfer:

```julia
smile = EuropeanOptionSmile(T, CuArray(K), CuArray(isCall))
mcConfig = MonteCarloConfiguration(Nsim, Nstep; mode = CudaMode())
prices = pricer(model, underlying, rfCurve, mcConfig, smile)
volatilities = blsimpv.(S0, smile.K, r, T, prices, d, smile.isCall) # FinancialToolbox
```

The smiles of several maturities make a surface, [`EuropeanOptionSurface`](@ref) or
[`BinaryEuropeanOptionSurface`](@ref), from the maturities, the strikes and the flags of each one, or from a vector of
smiles. The metrics return one value per quote in one vector, maturity by maturity:

```julia
strikes = [[95.0, 105.0], [90.0, 100.0, 110.0]]
flags = [[false, true], [false, true, true]]
surface = EuropeanOptionSurface([0.5, 1.0], strikes, flags)
pricer(model, underlying, rfCurve, mcConfig, surface)   # 5 prices
```

## Combinations

Payoffs on the same underlying add, subtract and scale into a [`FinancialMonteCarlo.Position`](@ref) (a straddle is
`EuropeanOption(T, K) + EuropeanOption(T, K, false)`), and positions on several underlyings form a
[`FinancialMonteCarlo.Portfolio`](@ref): see [Portfolios and multivariate models](@ref). A new payoff needs only its
struct and its payout, see [Extending the package](@ref).

See [Payoffs](@ref api-payoffs) in the API reference.
