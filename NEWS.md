# News

Release notes of FinancialMonteCarlo.jl (sections: Breaking changes, New features, Performance, Bug fixes). Older
releases: the GitHub releases page.

## 0.13.6 (2027-01-02)

- **Fixed:** a stochastic differential equation with jumps (`MonteCarloDiffEqModel` with a `JumpProblem` or a callback) was priced too low: the paths were read by position, and the
  solver adds points at every jump (#181). They are now read at the dates of the grid. Without jumps nothing changes.
- The documentation is new: a page for each task, the models with their parameters, and the theory with its references.

## 0.13.5 (2027-01-01)

### Performance

- `Float32` simulations are faster than `Float64` ones (rcalxrc08/FinancialCalibrator.jl#141). On a laptop, against 0.13.4, a price takes 0.35 to 0.86 of the time in `Float32` and 0.67 to 0.94 in `Float64`: the exponential of the paths, half of a Black-Scholes simulation, now
  computes several numbers at a time (#174), and the normals of a `Float32` simulation are drawn by blocks (#176). The gradients of Black-Scholes with Enzyme take 0.48 to 0.79 of the time. GPU arrays and dual numbers keep the old exponential.

### Changed results

- The prices of a `Float64` simulation move by the last digits. A `Float32` simulation draws other normals with the same seed: its prices change within the error of the simulation.

### Bug fixes

- Dual numbers on `Float32` draw `Float32` normals: a `Float64` normal turned the whole simulation into `Float64` (#175).

## 0.13.4 (2026-12-31)

### Performance

- Zygote on an `ImpliedCurve`: the partials of its integral are static vectors, no longer four arrays for each maturity and curve, which were most of the allocations of the gradient of a calibration with closed forms
  (rcalxrc08/FinancialClosedForms.jl#27). The values do not change.

## 0.13.3 (2026-12-31)

### Performance

- Zygote on a surface priced on the plan of a method, as those of FinancialFFT: one reverse rule for all the maturities (#168). The gradient of a surface of DAX options with FinancialFFT's COS method is 22% faster
  (Heston, 1.07 to 0.84 ms). The prices and the other backends do not change.

## 0.13.2 (2026-12-29)

### Bug fixes

- With `set_runtime_activity`, the Enzyme rules gave a wrong gradient when an array was constant only at run time: the reverse rules added their adjoint to the array itself, and in the Heston simulation a constant
  variance stopped the derivative of the paths.
- The derivative of the integral of a curve at 0 was lost with DualNumbers, and with Zygote on a curve that starts at 0.

The prices do not change.

## 0.13.1 (2026-12-28)

### Performance

- The functions with no derivative are constants for Zygote, Enzyme and Mooncake alike, from one list (#155). The reverse mode gradients of American and Bermudan options no longer go
  through the Longstaff-Schwartz regressions. The prices and the gradients do not change.

### Bug fixes

- The derivatives of `NormalInverseGaussianProcess` and `VarianceGammaProcess` in `κ` and in the maturity were wrong, without an error, with every AD back-end (#159). They are now those of the subordinator increments at a fixed
  probability, not those of their sampler. ForwardDiff in `κ` and in the maturity of `VarianceGammaProcess` works (#99), and so does Enzyme with the default generator. The prices do not change. The gradients take
  longer, because they include the term that was missing: 1.1 to 1.5 times for the normal inverse Gaussian, about twice for variance gamma.
- Dual numbers in the law of a `FinancialMonteCarlo.SubordinatedBrownianMotion` whose derivative is not known are an `ArgumentError`, and Mooncake returns `NaN` for its parameters, not zero.
- `ImpliedCurve` has a constant rate between the quoted maturities (#161). It was linear from zero, so it swung around the quotes: for equal quotes of 5% an Asian option was 2% off, an up and out
  option 3%. The integral up to each maturity is the same, and so are European prices at those maturities; payoffs on the path, and those that expire between two maturities, change.
  An `ImpliedCurve` is now a type of its own that holds the quotes, not a `RateCurve`.
- Mooncake differentiates a function that builds an `EuropeanOptionSurface` or a `BinaryEuropeanOptionSurface` (#155).

### Documentation

- A new structure, with tutorials, guides and four pages of theory with proofs.

## 0.13.0 (2026-12-26)

### Breaking changes

- The Gaussian copulas `GaussianCopulaNVariateProcess` and `GaussianCopulaNVariateLogProcess` are removed (#23, #46, #130, #149). They gave the
  prices of each date a joint law, but not the paths, so Asian, barrier, American and Bermudan payoffs had wrong prices. With Black-Scholes components
  use `MultivariateBlackScholesProcess(ρ, model_1, …, model_n)`, which has the same law at each date and valid paths. There
  is no replacement for components of other models.
- The types of the models (#147). They have no number type any more: a model of your own is a `<: FinancialMonteCarlo.LevyProcess`, not
  `<: FinancialMonteCarlo.LevyProcess{num}`, and needs no parameter for it. The number type of the paths and the prices is read from the types of the fields.
  `ScalarMonteCarloProcess` is now `SingleNameProcess`, `VectorialMonteCarloProcess` and `NDimensionalMonteCarloProcess` are
  `MultivariateProcess`, `AbstractMonteCarloProcess` is `BaseProcess`, and `ItoProcess` is removed: its models are a `SingleNameProcess`. The engines
  (`BrownianMotion`, …) are an `AbstractMonteCarloEngine`, no longer a `BaseProcess`.
- One type per engine (#140): the drift of `BrownianMotion`, `GeometricBrownianMotion` and `SubordinatedBrownianMotion` is a number or a curve.
  `BrownianMotionVec`, `GeometricBrownianMotionVec` (it was exported) and `SubordinatedBrownianMotionVec` are removed: call the engine with the curve,
  as before. The fields of `SubordinatedBrownianMotion` are `σ, μ, θ, subordinator` (they were `sigma, drift, θ, subordinator_`).
- `FinancialMonteCarlo.with_parameters(model, params)` is the new name of `set_parameters!` (#139), which returns a copy of the model and never changed it.
  The old name works for this release, with a deprecation warning. A model of your own with a method of `set_parameters!` moves it to `with_parameters`.
- `FinancialMonteCarlo.RateCurve` is the new name of `FinancialMonteCarlo.Curve` (#138), and it is exported. The old name works for this release, deprecated.
- The engines `BrownianMotion`, `GeometricBrownianMotion` and `SubordinatedBrownianMotion` are not exported any more (#138): write `FinancialMonteCarlo.BrownianMotion`, or
  `using FinancialMonteCarlo: BrownianMotion`.
- Other abstract types removed, which told no methods apart: `ParallelMode`, `AbstractCudaMode` (use `CudaMode`), `AbstractMultiThreading` (`MultiThreading`),
  `AbstractMultiProcess` (`MultiProcess`), `AbstractGeometricBrownianMotion`, `AmericanBasketPayoff`, `BarrierBasketPayoff`, `AsianBasketPayoff`.

### New features

- Exported (#138): the smiles and surfaces (`EuropeanOptionSmile`, `BinaryEuropeanOptionSmile`, `EuropeanOptionSurface`, `BinaryEuropeanOptionSurface`), the modes
  `CudaMode`, `MultiThreading` and `MultiProcess`, the samplings `AntitheticMC`, `SobolMC` and `ControlVariates`, the curves `RateCurve` and `ImpliedCurve`,
  `get_parameters` and `with_parameters`. The other documented names are marked `public` on Julia 1.11 and later.

## 0.12.4 (2026-12-25)

### Changes

- The abstract types of the models say what they promise (#145). `FinancialMonteCarlo.LevyProcess` holds only the models with independent and
  stationary increments of the log price: Black-Scholes, Merton, Kou, Variance Gamma, NIG. `FinancialMonteCarlo.ItoProcess`, for Bachelier, Heston and
  the lognormal mixture, is no longer a subtype of it. Only code that dispatches on one of the two sees a difference: `BlackScholesProcess` was an
  `ItoProcess`, and the other three were a `LevyProcess`.

### New features

- `FinancialMonteCarlo.scales_with_forward(model)` (#145): whether the prices of a model are the forward times a factor that does not depend on the market.
  A new model that is not a `LevyProcess` adds a method if they are ("Extending the package").

## 0.12.3 (2026-12-24)

### Bug fixes

- `delta` and `rho` were wrong with `Float32` inputs and the default bump, without an error (#134): the bump, a `Float64` of `1e-7`, moved
  the second price to another precision, and the difference was rounding (Black-Scholes at the money: a delta of -2.46 instead of
  0.55, a rho of 4971 instead of 47). Both prices are now computed in the float type of the price, a given bump is
  converted to it, and the default bump of a type `T` other than `Float64` is `S0 * sqrt(eps(T))`, or `sqrt(eps(T))` for a rate.
  `Float64` results do not change.

## 0.12.2 (2026-12-23)

### New features

- Pricing plans (#94): `plan = init(method, model, underlying, zero_rate)`, `solve(plan, payoffs)`,
  `with_model(plan, model)`, `with_market(plan, underlying, zero_rate)`. `init` and `solve` are the functions of
  CommonSolve.jl (a new dependency). `solve` gives the prices of `pricer`, which is unchanged. The Monte Carlo methods keep
  nothing in their plans yet; a package with its own methods says what to keep with `FinancialMonteCarlo.plan_structure`,
  `plan_values`, `plan_price` and `widen!`.

## 0.12.1 (2026-12-22)

### New features

- `MultivariateBlackScholesProcess(ρ, models...)`: correlated Black-Scholes, the first multivariate model whose paths are
  paths (#86). Every payoff can be priced on it, path-dependent and early exercise ones included, on a component or on a
  basket, with every sampling, rate and dividend curves, the parallel modes and every AD back-end.

### Bug fixes

- `GaussianCopulaNVariateLogProcess` left the first column of the correlated paths at 0 instead of the spot: a barrier or
  an Asian payoff on them was wrong for this reason too.
- In `CudaMode` a payoff on a component of a multivariate model was a `MethodError`.

### Documentation

- The Gaussian copulas are models of one date, not of the paths (#23): what they guarantee and what they do not, with
  measurements, is in the bestiary.

## 0.12.0 (2026-12-17)

### Breaking changes

- `get_parameters(x)` returns a `NamedTuple` named and ordered as the fields, `(σ = 0.2,)` for a `BlackScholesProcess`,
  instead of a flat `Vector` (#117, D-023). A tuple field stays a tuple (`(η = (0.2, 0.3), λ = (0.4,))` for a
  `LogNormalMixture`); a `ShiftedProcess` gives the flat merge of its model's parameters and `α`. Code that indexed the
  vector or handed it to an optimizer calls `FinancialMonteCarlo.parameter_vector(get_parameters(x))`.

### New features

- `set_parameters!(model, params::NamedTuple)`: rebuild a model by name; parameters not named keep their values.
  `set_parameters!(model, ::AbstractVector)` stays, with its reverse rule.
- `FinancialMonteCarlo.parameter_vector(params)`: the parameters flattened into one vector of their promoted type, in
  order (the start of an optimizer).

### Performance

- `get_parameters` allocates nothing (was 2-8 allocations); the NamedTuple round trip `set_parameters!(m,
  get_parameters(m))` allocates nothing for every model (was up to 9 allocations for a shifted mixture).
