# Choose a payoff

A payoff holds the terms of the contract: the maturity in years, and the strike or the barriers if it has them. Options are calls. For a put add `false` as the last argument.

- **Pays on the price at maturity**: [European options](#European-options)
- **Lost or started when the price reaches a level**: [Barrier options](#Barrier-options)
- **Pays on an average**: [Asian options](#Asian-options)
- **Can be exercised before maturity**: [American and Bermudan options](#American-and-Bermudan-options)
- **Pays on several assets**: [Basket options](#Basket-options)
- **Many strikes, or many maturities**: [Smiles and surfaces](#Smiles-and-surfaces)
- **A combination of these**: [add them](#Combinations)
- **Something else**: [write it](../extending.md#A-new-payoff), with a type and the amount it pays

```@example payoffs
using FinancialMonteCarlo
model, und, rate = BlackScholesProcess(0.2), Underlying(100.0, 0.01), ZeroRate(0.02)
mc = MonteCarloConfiguration(100_000, 52; sampling = AntitheticMC())
price(payoff) = pricer(model, und, rate, mc, payoff)
nothing # hide
```

## What the simulation sees

A path has values only at the time steps ``t_k = k\,T / n``, ``k = 0, \dots, n``. So:

- a barrier is checked on these dates only, today and maturity included
- an average is the mean of these values, the spot included
- an American option can be exercised on these dates, from the first after today
- a maturity or an exercise date between two steps is moved to the nearest one. Choose the steps so that [every date is on the grid](configuration.md#How-many-time-steps)

In the formulas ``ω = 1`` for a call and ``ω = -1`` for a put, and ``(x)^+ = \max(x, 0)``. Every payment is discounted from its date.

## European options

```@example payoffs
price.([EuropeanOption(1.0, 100.0), EuropeanOption(1.0, 100.0, false)])
```

[`EuropeanOption`](@ref)`(T, K)` pays ``(ω (S_T - K))^+``. A binary option, [`BinaryEuropeanOption`](@ref)`(T, K)`, pays 1 if ``ω (S_T - K) > 0``:

```@example payoffs
price(BinaryEuropeanOption(1.0, 100.0))
```

The [`Forward`](@ref)`(T)` pays ``S_T``. Its price is the same in every model, so it is the first check of a new one. [`Spot`](@ref)`()` is the asset itself, for a hedge in a [combination](#Combinations).

The derivative of a simulated binary option is zero, which is wrong. Use [`delta`](@ref) with [a move of about 1%](metrics.md#Delta-and-rho), or [VibratoMonteCarlo.jl](https://rcalxrc08.github.io/VibratoMonteCarlo.jl/).

## Barrier options

A call or a put that is lost (out) or starts to exist (in) when the price passes a level:

- [`BarrierOptionDownOut`](@ref)`(T, K, D)`: lost below `D`
- [`BarrierOptionDownIn`](@ref)`(T, K, D)`: starts below `D`
- [`BarrierOptionUpOut`](@ref)`(T, K, U)`: lost above `U`
- [`BarrierOptionUpIn`](@ref)`(T, K, U)`: starts above `U`
- [`DoubleBarrierOption`](@ref)`(T, K, D, U)`: lost below `D` or above `U`

An “in” and an “out” with the same terms add up to the European option, on every path:

```@example payoffs
out_in = price.([BarrierOptionDownOut(1.0, 100.0, 90.0), BarrierOptionDownIn(1.0, 100.0, 90.0)])
(sum(out_in), price(EuropeanOption(1.0, 100.0)))
```

If your contract is checked on fixed dates, use one step for each date. If it is checked at every moment, the simulation misses the paths that cross and come back between two steps, and an “out” option comes out too expensive. Moving the barrier towards the spot corrects most of it in Black–Scholes, by the factor ``e^{\pm 0.5826\, σ \sqrt{T/n}}`` ([theorem](../theory/schemes.md#What-a-payoff-sees-of-the-path)):

```@example payoffs
using FinancialToolbox: blsdownout
D, n = 90.0, 52
moved = D * exp(0.5826 * 0.2 * sqrt(1.0 / n))   # a lower barrier moves up
(simulated = price(BarrierOptionDownOut(1.0, 100.0, D)),
    simulated_moved = price(BarrierOptionDownOut(1.0, 100.0, moved)),
    formula = blsdownout(100.0, 100.0, 0.02, 1.0, 0.2, 0.01, D))
```

!!! warning "Derivatives of a barrier option are wrong"
    A derivative along the paths does not see the paths that cross the barrier when the spot or the volatility moves. Use [`delta`](@ref) with [a move of about 1%](metrics.md#Delta-and-rho).

## Asian options

They pay on the arithmetic average ``A_T`` of the values of the path:

- [`AsianFixedStrikeOption`](@ref)`(T, K)` pays ``(ω (A_T - K))^+``
- [`AsianFloatingStrikeOption`](@ref)`(T)` pays ``(ω (S_T - A_T))^+``

```@example payoffs
price.([AsianFixedStrikeOption(1.0, 100.0), AsianFloatingStrikeOption(1.0)])
```

## American and Bermudan options

An [`AmericanOption`](@ref)`(T, K)` can be exercised at every time step, a [`BermudanOption`](@ref)`(dates, K)` at the dates of a sorted vector, whose last is the maturity. A [`BinaryAmericanOption`](@ref)`(T, K)` pays 1 when it is exercised in the money. These are puts, next to the European one:

```@example payoffs
quarters = [0.25, 0.5, 0.75, 1.0]
(european = price(EuropeanOption(1.0, 100.0, false)),
    bermudan = price(BermudanOption(quarters, 100.0, false)),
    american = price(AmericanOption(1.0, 100.0, false)))
```

The holder decides with a regression on the simulated paths, the method of Longstaff and Schwartz. Its decisions are close to the best ones but not the best, so the price is a little low. [Early exercise by regression](../theory/early_exercise.md) has the theorem.

## Basket options

[`EuropeanOptionND`](@ref)`(T, K)` pays ``(ω (\sum_i S^i_T - K))^+`` on the sum of the assets of [`MultivariateBlackScholesProcess`](@ref). See [Price a portfolio](../tutorials/portfolios.md#Several-assets-together).

## Smiles and surfaces

A smile has one maturity and many strikes, each a call (`true`) or a put (`false`). All of them use the same paths:

```@example payoffs
strikes = [80.0, 90.0, 100.0, 110.0]
is_call = [false, false, true, true]
smile = EuropeanOptionSmile(1.0, strikes, is_call)
price(smile)
```

A surface has a smile for each maturity, and gives the prices in one vector, maturity after maturity:

```@example payoffs
surface = EuropeanOptionSurface([0.5, 1.0], [[95.0, 105.0], strikes], [[false, true], is_call])
price(surface)
```

[`BinaryEuropeanOptionSmile`](@ref) and [`BinaryEuropeanOptionSurface`](@ref) do the same for binary options.

## Combinations

Contracts on the same asset can be added, subtracted and multiplied by a number. The result is priced like one contract:

```@example payoffs
butterfly = EuropeanOption(1.0, 90.0) - 2 * EuropeanOption(1.0, 100.0) + EuropeanOption(1.0, 110.0)
price(butterfly)
```

[Price a portfolio](../tutorials/portfolios.md) continues with several assets. [Payoffs](@ref api-payoffs) in the API has every constructor.
