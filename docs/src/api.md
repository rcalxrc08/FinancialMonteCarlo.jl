# API reference

Every exported name, and the public ones, written with `FinancialMonteCarlo.` in front.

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

[Many models on the same contract](@ref pricing-plans) shows how to use the first four. The others are for a [new pricing method](extending.md#A-new-pricing-method).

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

What a model promises to a pricing method, see [A new model](extending.md#A-new-model).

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

For a pricing method that draws the jumps of Merton and Kou itself, as VibratoMonteCarlo.jl does.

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
