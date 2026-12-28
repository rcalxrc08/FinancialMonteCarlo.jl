```@raw html
<div class="fc-page-head">
<p class="fc-kicker"><span>Guide</span> Underlyings and curves</p>
```

# Market data

```@raw html
</div>
```

## Underlying

The spot price and the dividend yield of an asset are stored in an [`Underlying`](@ref), passed to the
metrics next to the model (the models hold only their parameters). The dividend yield is a number or a curve,
a type parameter of the one `Underlying` type:

```julia
Underlying(100.0)          # no dividends
Underlying(100.0, 0.01)    # 1% continuous dividend yield
Underlying(100.0, RateCurve([0.01, 0.015, 0.02], 1.0))  # time dependent dividends
```

## Zero rates

Discounting and the risk neutral drift come from a [`ZeroRate`](@ref), of a constant rate or of a curve (again
one type, the rate a type parameter):

```julia
ZeroRate(0.02)                                     # constant rate
ZeroRate(RateCurve([0.00, 0.01, 0.02], 1.0))       # instantaneous rates, uniform grid up to 1.0
ZeroRate(ImpliedCurve([0.01, 0.015], [0.5, 1.0]))  # zero rates quoted at given maturities
```

## Curves

Time dependent quantities are represented as curves. Models never need the instantaneous rate itself, only its integral
between two times, which is what is used both for the drift of each simulation step and for discounting.

- [`RateCurve`](@ref) holds *instantaneous* rates, linearly interpolated between the nodes;
- [`ImpliedCurve`](@ref) holds *zero* rates ``z_i`` quoted at maturities ``T_i``. This is what you want when you
  have market quoted zero rates or dividend yields.

The quotes fix the integral at the maturities, and an [`ImpliedCurve`](@ref) takes it linear in between:

```math
\int_0^{T_i} r(s)\,ds = z_i T_i, \qquad
r(t) = \frac{z_i T_i - z_{i-1} T_{i-1}}{T_i - T_{i-1}} \quad \text{for } T_{i-1} < t \le T_i .
```

The rate is constant between two maturities (log-linear discount factors). Equal quotes ``z_i = z`` give ``r(t) = z``, a quote moves only the two
intervals next to it, and ``r`` is positive as long as the discount factors ``e^{-z_i T_i}`` decrease. A curve that is
continuous and piecewise linear has none of the three: each node is twice the mean of the interval minus the node before, so an error in
one quote comes back in every later node, with alternating sign.

```@example curves
using FinancialMonteCarlo
curve = ImpliedCurve([0.02, 0.022, 0.018], [0.5, 1.0, 2.0])
[FinancialMonteCarlo.value_at(curve, t) for t in (0.25, 0.75, 1.5)] # the rate in each interval
```

Both take two vectors or two tuples. The nodes are stored as static vectors (StaticArrays), so a curve,
an underlying and a zero rate holding one are `isbits` values: Enzyme differentiates them
without runtime activity and a GPU kernel can capture them. The number of nodes is part of the type,
so a curve built from vectors has a type known only at run time: build it once, outside the code that
is differentiated or run in a loop, or from tuples, which give an inferred constructor.

Curves combine with numbers through `+`, `-`, `*` and `/`, applied to the values. Two curves can only
be added or subtracted: the result is a [`FinancialMonteCarlo.CurveDifference`](@ref), whose integral
is the difference of the integrals of the two curves, exact and without new nodes. This is how the
drift ``r - d`` is formed when both the rate and the dividend are curves. Curves are not multiplied or
divided by each other.

There is no support for multi-currency.

See [Market data](@ref api-market-data) in the API reference for the full signatures.
