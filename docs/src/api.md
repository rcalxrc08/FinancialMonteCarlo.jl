```@raw html
<div class="fc-page-head">
<p class="fc-kicker"><span>Reference</span> Every documented name</p>
```

# API reference

```@raw html
</div>
```

```@contents
Pages = ["api.md"]
Depth = 2:2
```

## [Metrics](@id api-metrics)

```@docs
pricer
variance
confinter
delta
rho
FinancialMonteCarlo.distribution
```

### [Pricing plans](@id api-plans)

See [Pricing plans](@ref pricing-plans) in the manual; the unexported names are for the packages that add a method.

```@docs
init
solve
with_model
with_market
FinancialMonteCarlo.PricingPlan
FinancialMonteCarlo.AbstractPlanStructure
FinancialMonteCarlo.plan_structure
FinancialMonteCarlo.plan_values
FinancialMonteCarlo.plan_price
FinancialMonteCarlo.widen!
```

## [Market data](@id api-market-data)

```@docs
Underlying
ZeroRate
RateCurve
ImpliedCurve
FinancialMonteCarlo.CurveDifference
```

## [Monte Carlo configuration](@id api-configuration)

```@docs
MonteCarloConfiguration
FinancialMonteCarlo.AbstractMethod
FinancialMonteCarlo.AbstractMonteCarloConfiguration
FinancialMonteCarlo.execution_mode
FinancialMonteCarlo.with_mode
FinancialMonteCarlo.AbstractSampling
FinancialMonteCarlo.StandardMC
AntitheticMC
SobolMC
ControlVariates
FinancialMonteCarlo.AbstractMode
FinancialMonteCarlo.SerialMode
MultiThreading
MultiProcess
CudaMode
```

## [Models](@id api-models)

```@docs
simulate
BlackScholesProcess
BachelierProcess
HestonProcess
KouProcess
MertonProcess
VarianceGammaProcess
NormalInverseGaussianProcess
LogNormalMixture
ShiftedProcess
MultivariateBlackScholesProcess
```

### Families and properties

What the type of a model, or a function of it, promises to a pricing method.

```@docs
FinancialMonteCarlo.BaseProcess
FinancialMonteCarlo.LevyProcess
FinancialMonteCarlo.AbstractMonteCarloEngine
FinancialMonteCarlo.scales_with_forward
```

### Engines

```@docs
FinancialMonteCarlo.BrownianMotion
FinancialMonteCarlo.GeometricBrownianMotion
FinancialMonteCarlo.SubordinatedBrownianMotion
```

### Jumps from uniforms

What `AntitheticMC` and `SobolMC` use to draw the jumps of `KouProcess` and `MertonProcess` from a
fixed number of uniforms per path (also used by VibratoMonteCarlo.jl).

```@docs
FinancialMonteCarlo.JumpUniforms
FinancialMonteCarlo.jump_count
FinancialMonteCarlo.jump_quantile
```

### Parameters

```@docs
get_parameters
with_parameters
FinancialMonteCarlo.parameter_vector
FinancialMonteCarlo.parameter_count
FinancialMonteCarlo.price_type
FinancialMonteCarlo.subordinator_type
```

## [Payoffs](@id api-payoffs)

```@docs
payoff
Spot
Forward
EuropeanOption
BinaryEuropeanOption
BarrierOptionDownOut
BarrierOptionDownIn
BarrierOptionUpOut
BarrierOptionUpIn
DoubleBarrierOption
AsianFixedStrikeOption
AsianFloatingStrikeOption
AmericanOption
BinaryAmericanOption
BermudanOption
EuropeanOptionND
EuropeanOptionSmile
BinaryEuropeanOptionSmile
EuropeanOptionSurface
BinaryEuropeanOptionSurface
```

## [Portfolios](@id api-portfolios)

```@docs
MarketDataSet
FinancialMonteCarlo.underlying
FinancialMonteCarlo.Position
FinancialMonteCarlo.Portfolio
→
```

## Index

```@index
Pages = ["api.md"]
```
