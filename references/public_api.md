# Public API

_The interface shared with the other packages and the main exports._ (Layer 3 reference; `docs/src/api.md` lists every
exported or documented name.)

## Interface shared with FinancialFFT, VibratoMonteCarlo, FinancialCalibrator

`pricer(model, underlying, zeroCurve, method, payoff)` with five arguments (since 0.10, D-014: the models hold only
their parameters; a multivariate model takes a tuple of underlyings; `pricer(market, zeroCurve, method, portfolio)`
for a `MarketDataSet`, which holds the underlyings by name), the mode inside the method (read with `execution_mode`,
changed with `with_mode`), device placement through `to_mode`/`mode_adaptor` and dispatch on `CudaMode`. A
change of these names is a breaking change for those packages too. VibratoMonteCarlo also reuses the jump helpers
(`JumpList`, `add_jump!`, `jump_quantile`, `on_sobol_paths`) and `smile_to_options`; FinancialCalibrator the curves,
`with_parameters`/`get_parameters` (a `NamedTuple` since 0.12, #117), `parameter_vector` and the Zygote rule of
`with_parameters`. FinancialChebyshev reads the parameters by name.

The plans (since 0.12.2, #94): `init`/`solve` of CommonSolve, `with_model`, `with_market`, and the functions a method
package overloads, `plan_structure`, `plan_values`, `plan_price`, `widen!`, `AbstractPlanStructure`. Their signatures are
part of this interface.

## Exports (D-032, #138)

| Group | Names |
|:--|:--|
| metrics | `pricer`, `variance`, `confinter`, `delta`, `rho`, `simulate`, `payoff`, `→` |
| pricing plans | `init`, `solve` (CommonSolve's), `with_model`, `with_market` |
| configuration | `MonteCarloConfiguration`, the modes `CudaMode`, `MultiThreading`, `MultiProcess`, the samplings `AntitheticMC`, `SobolMC`, `ControlVariates` |
| market | `ZeroRate`, `Underlying`, `RateCurve` (`Curve` before 0.13, deprecated), `ImpliedCurve` |
| models | `BlackScholesProcess`, `BachelierProcess`, `HestonProcess`, `KouProcess`, `MertonProcess`, `VarianceGammaProcess`, `NormalInverseGaussianProcess`, `LogNormalMixture`, `ShiftedProcess`, `MultivariateBlackScholesProcess`, `MonteCarloDiffEqModel` |
| parameters | `get_parameters`, `with_parameters` (`set_parameters!` before 0.13, deprecated, #139) |
| payoffs | `Spot`, `Forward`, `EuropeanOption`, `BinaryEuropeanOption`, `BarrierOptionDownIn`, `BarrierOptionDownOut`, `BarrierOptionUpIn`, `BarrierOptionUpOut`, `DoubleBarrierOption`, `AmericanOption`, `BinaryAmericanOption`, `BermudanOption`, `AsianFixedStrikeOption`, `AsianFloatingStrikeOption`, `EuropeanOptionND`, the smiles and surfaces `EuropeanOptionSmile`, `BinaryEuropeanOptionSmile`, `EuropeanOptionSurface`, `BinaryEuropeanOptionSurface` |
| portfolios | `MarketDataSet` |

The other documented names are `public` (the list at the end of `src/FinancialMonteCarlo.jl`, Julia 1.11 or later) and used qualified, `FinancialMonteCarlo.X`: the defaults
`SerialMode` and `StandardMC`, the engines, `execution_mode`, `with_mode`, `distribution`, `Position`, `Portfolio`, `underlying(market, key)`, `parameter_vector`,
`parameter_count`, and what a package with its own methods or models extends. `to_mode` and `integral` are shared with the other packages and not documented.
`test/context.jl` checks the names of the API page. `docs/src/api.md` lists every exported or documented name.
