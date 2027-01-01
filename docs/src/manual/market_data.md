# Describe the market

A price needs the spot and the dividends of the asset, and the zero rates. Each is a number or a curve. The model does not contain them, so one model prices any asset.

## Constant rates and dividends

```@example market
using FinancialMonteCarlo
und = Underlying(100.0, 0.01)   # spot, dividend yield
rate = ZeroRate(0.02)
```

`Underlying(100.0)` is an asset without dividends. All the rates are continuously compounded, for one year.

## Rates from market quotes

With zero rates quoted at some maturities, use an [`ImpliedCurve`](@ref). The first argument has the rates, the second the maturities:

```@example market
curve = ImpliedCurve([0.02, 0.022, 0.018], [0.5, 1.0, 2.0])
rate = ZeroRate(curve)
```

A dividend curve works in the same way:

```@example market
und = Underlying(100.0, ImpliedCurve([0.01, 0.015], [1.0, 2.0]))
mc = MonteCarloConfiguration(10_000, 50)
pricer(BlackScholesProcess(0.2), und, rate, mc, AsianFixedStrikeOption(2.0, 100.0))
```

Between two quotes the instantaneous rate is constant. So each quote moves only the two intervals next to it. A quote ``z_i`` at ``T_i`` fixes the integral of the rate ``r`` up to ``T_i``:

```math
\int_0^{T_i} r(s)\,ds = z_i T_i, \qquad
r(t) = \frac{z_i T_i - z_{i-1} T_{i-1}}{T_i - T_{i-1}} \quad \text{for } T_{i-1} < t \le T_i .
```

## Instantaneous rates

If you have the instantaneous rate itself, use a [`RateCurve`](@ref). It takes the values on equally spaced dates, from today to the maturity in the second argument, and is linear between them:

```@example market
rate = ZeroRate(RateCurve([0.00, 0.01, 0.02], 1.0))   # at 0, 6 months and 1 year
```

## Curves inside a loop

Build a curve once, outside the code that you repeat or differentiate. The number of its points is part of its type, and with vectors Julia finds it only when the code runs. In a function that must build its curve, pass tuples: `ImpliedCurve((0.02, 0.022), (0.5, 1.0))`.

Curves and numbers can be added, subtracted and scaled, as in `curve + 0.001`. The product of two curves is not defined.

[Market data](@ref api-market-data) in the API has every signature.
