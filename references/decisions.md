# Decisions

_Architecture decisions, oldest first. Append; a reversed decision gets a new entry that says "supersedes D-NNN"._
(Layer 3 reference.) Read before a refactor: a structure that looks accidental may be an entry here.

## D-001 (0.6, FinancialFFT#55) The execution mode is a field of the method

- **Decision:** methods carry their mode (`execution_mode`, `with_mode`); no trailing `mode` argument.
- **Why:** one dispatch path for every package extending `pricer`.
- **Consequences:** the shared interface of `public_api.md`.
- **Status:** active

## D-002 One `simulate!` body per model

- **Decision:** antithetic, curves, CPU and GPU through the hooks of `paths.jl`; Sobol is the only separate body.
- **Why:** copies per variant drifted; the hooks keep flat simulations allocation-free.
- **Consequences:** `models.md`.
- **Status:** active

## D-003 (#71) Explicit exceptions, never `@assert`

- **Decision:** `check_domain`, `check_dimension`, `check_argument`.
- **Why:** FinancialCalibrator's loss catches invalid parameters without swallowing bugs.
- **Status:** active

## D-004 Kernels with closed-form adjoints and Mooncake/Enzyme rules

- **Decision:** inner loops as kernels (`bm_step!`, `heston_step!`, …) with adjoints in `adjoints.jl` and rules in the
  extensions; jumps recorded before their sizes.
- **Why:** without them Mooncake reverse on Heston and the mixture was 3-7 times the price.
- **Consequences:** a new model needs a kernel, an adjoint, two rules and AD tests (`autodiff.md`).
- **Status:** active

## D-005 (#35) Longstaff–Schwartz on the return, `solve_3x3`

- **Decision:** regress on `(S - S0) / S0`; solve the 3×3 system on scalars.
- **Why:** two digits lost on prices around 100; LAPACK has no Enzyme rule and allocates.
- **Status:** active

## D-006 (#40) `Position` as two vectors

- **Decision:** legs as `payoffs::Vector{P}`, `weights::Vector{W}`, not an `OrderedDict`.
- **Why:** the dictionary was untypable for Enzyme.
- **Status:** active

## D-007 (#76) Variance of independent samples

- **Decision:** antithetic pairs are one sample; `variance` per path.
- **Why:** treating correlated pairs as independent gave intervals 30% too narrow.
- **Status:** active

## D-008 (#79, #81; 0.9.0) `SVector` curves, no curve products

- **Decision:** curve nodes are `SVector`s (StaticArrays hard dependency); between curves only `+`/`-` (lazy
  `CurveDifference`).
- **Why:** isbits curves and models (Enzyme without runtime activity, GPU capture); the union of times had a length
  known only from the data.
- **Consequences:** FinancialFFT and FinancialCalibrator call `integral` per curve.
- **Status:** active

## D-009 (#77; 0.9.0) Removal of the 0.5 names

- **Decision:** `SobolMode`, `BaseMode`, `AbstractMonteCarloMethod`, positional constructors removed;
  `MonteCarloConfiguration` keyword constructor only.
- **Status:** active

## D-010 (2026-11-19, user) Zygote scope: the structs, not the simulations

- **Decision:** constructors, `set_parameters!`, curves, `integral`, underlyings are Zygote-differentiable (rrules for `integral`, `set_parameters!`, `to_mode` and the curve nodes `static_nodes`);
  simulations are not targeted.
- **Why:** FinancialCalibrator differentiates `vol_errors` through them (#80).
- **Status:** active

## D-011 (2026-11-22) Layered context (ICM)

- **Decision:** the repository context follows the Interpretable Context Methodology: `CLAUDE.md` (L0), `CONTEXT.md`
  routing (L1), stage contracts (L2), `references/` (L3), `state/` (L4); `test/context.jl` keeps it in sync (#84).
- **Why:** the 5348-word `CLAUDE.md` loaded everything for every task; the layout worked in FinancialCalibrator and
  VibratoMonteCarlo.
- **Consequences:** the top-level source files and their folders moved into stage folders (relative includes unchanged).
- **Status:** active

## D-012 (2026-11-22, #64) The SDE extension is triggered by StochasticDiffEq

- **Decision:** `MonteCarloDiffEqModel` is simulated by `FinancialMonteCarloStochasticDiffEqExt`, a weak dependency on
  StochasticDiffEq (6, 7), not on DifferentialEquations.
- **Why:** DifferentialEquations 8 contains only SciMLBase and OrdinaryDiffEq: no SDE solver (`SOSRI`), no jumps; widening
  its compat would load an extension that cannot work. StochasticDiffEq has the solver and reexports the problem types.
- **Consequences:** users of DifferentialEquations 7 get the extension as before (it loads StochasticDiffEq); with
  DifferentialEquations 8 they load StochasticDiffEq (and JumpProcesses for jumps) themselves. Release note needed.
- **Status:** active

## D-013 (2026-11-23, #85) Validations are `@non_differentiable` functions, not `@ignore_derivatives` blocks

- **Decision:** every validation and every non-differentiable bookkeeping (the `numtype` zero, the call/put sign, the
  legs of a position) is a named function marked `ChainRulesCore.@non_differentiable`, called directly with the raw
  inputs, one per constructor; the throws are `@noinline` (`throw_domain_error` & co., as FinancialFFT, Enzyme#4053).
- **Why:** an `@ignore_derivatives` block is a closure that Zygote traces: ~2.5 μs each with Zygote 0.7.19 (~11 μs with
  0.7.18), per element in a broadcast payout; the function costs nothing measurable. FinancialCalibrator rebuilds the
  model at every iteration. Enzyme, Mooncake and ForwardDiff are indifferent.
- **Consequences:** the exception types are unchanged; `check_domain`, `check_dimension`, `check_argument` are
  non-differentiable too, for the callers of a single check.
- **Status:** active

## D-014 (2026-11-25, #72; 0.10.0) The underlying is an argument, not a field of the models; one type per market object

- **Decision:** models hold only their parameters; every entry point takes the `Underlying` right after the model,
  `pricer(model, underlying, zeroCurve, method, payoff)` (`simulate`, `simulate!`, `variance`, `confinter`, `delta`,
  `rho`, `distribution` alike), a tuple of underlyings for a multivariate model. A `MarketDataSet` holds
  `name → underlying` and `key → model` (`name → (model, underlying)` builds both). `Underlying{S, D}` and
  `ZeroRate{R}` are single types whose dividend and rate are a number or a curve (no `UnderlyingScalar`/`UnderlyingVec`,
  `ZeroRateCurve`, `ImpliedZeroRate`, nor vector-and-maturity constructors: `ZeroRate(Curve(r, T))`). Hard break, no
  shim: the dependent packages move in lockstep.
- **Why:** the reasons the underlying went into the models in 2019 (one spot per copula component, names as keys) are
  gone (tuples, `MarketDataSet`). As an argument it gives AD per-argument activity (delta and vega no longer share an
  object, a dual spot does not promote the model's `numtype`), one `set_parameters!` per calibration with a scalar
  dividend per maturity, bumps without `@set model.underlying`, and drops the `underlying_tangent` rules (#80, FC#44).
  One type per market object: dispatch on the field type instead of constructors returning different types.
- **Consequences:** breaking for FinancialFFT, VibratoMonteCarlo, FinancialCalibrator (0.10.0). `delta` bumps the
  underlying; in a market data set it bumps the name's underlying, shared by every model using it.
- **Status:** active

## D-015 (2026-11-29, #91) Traced numbers are not validated (Reactant)

- **Decision:** a Reactant weak extension skips `check_domain`, `check_dimension` and `check_argument` when the
  condition is a `TracedRNumber{Bool}`, and lets `set_parameters!` read a traced vector through one hook,
  `parameter_at(param, i)` (`@allowscalar`). Concrete arguments are still validated.
- **Why:** FinancialCalibrator's closed forms and loss compile with Reactant (FinancialToolbox ≥ 0.8.3), with the
  calibrated parameters traced: a validation branches on a value the trace does not have, and Reactant refuses scalar
  reads by default. FinancialToolbox does the same (`domain_value(::TracedRNumber) = nothing`). One read hook instead
  of a `set_parameters!` method for traced arrays, which would be ambiguous with the model-specific ones.
- **Consequences:** an invalid traced parameter gives NaN prices, not a `DomainError`; `set_parameters!` reads its
  vector only through `parameter_at`. A condition with two comparisons is written `(a <= x) & (x <= b)`, not chained (`a <= x <= b`
  is `&&`, a branch on a traced value: Heston's ρ, Kou's p). `parameter_vector` of a `ShiftedProcess`'s parameters
  does not trace when they mix a traced vector and number (`vcat`, EnzymeAD/Reactant.jl#3857; `get_parameters` is a
  NamedTuple since #117); the calibrations only call `set_parameters!` inside. The smile keeps `isCall <: AbstractVector{Bool}` (flags on the host); traced flag
  arrays wait for a caller that needs them.
- **Status:** active

## D-016 (2026-11-30, #83) Surfaces: a ragged layout from ArraysOfArrays, one fallback per metric

- **Decision:** `OptionSurface{Option} <: AbstractSurface{Option}` (aliases `EuropeanOptionSurface`,
  `BinaryEuropeanOptionSurface`) holds the maturities, the strikes and the flags as ArraysOfArrays `VectorOfVectors`
  (one flat vector each, the offsets on the host) and `maturity_of` per quote. Not an `AbstractPayoff` nor an
  `AbstractSmile`. Every metric has one fallback for every `AbstractMethod`: the smiles one after the other, the values
  concatenated (a flat vector, the order of `flatview(surface.K)`).
- **Why:** a calibration prices a whole surface: one object for it lets a method price every quote at once
  (FinancialFFT#92: nodes once, all the maturities batched) while every method works from day one through the fallback.
  ArraysOfArrays is the standard ragged layout (CSR), with views and `flatview` free on the host and on the device.
- **Consequences:** a new hard dependency (ArraysOfArrays, light). The fallback iterates over indices (Enzyme, see
  `references/payoffs.md`). The Monte Carlo fallback simulates once per maturity (one simulation for all of them is a
  later specialization). Reactant on surfaces is not tested yet.
- **Status:** active

## D-017 (2026-12-06, #96) The Sobol normals from AS241, not StatsFuns' norminvcdf

- **Decision:** `normal_quantiles!` (`paths.jl`) turns the uniforms of a Sobol point into normals with Wichura's AS241
  for `Float64` and `Float32` arrays, the central branch on every value in a vectorised pass and the tails in a second
  pass; other number types keep `StatsFuns.norminvcdf`. Since 2027-01-02 (#185) a `BigFloat` takes its quantile in `Float64`, also for the jumps of Merton: `norminvcdf` never returned for some values
  (JuliaMath/SpecialFunctions.jl#557, open). Go back when it is fixed.
- **Why:** the inverse normal CDF was over half of a Sobol path-step (26 ns a value, branchy `erfcinv`); AS241 is the
  established algorithm of R's `qnorm` (Rmath's C version, 35 ns through `ccall`, is slower), 2.6x faster in two passes
  and more accurate (4 ulps against 24).
- **Consequences:** the AS241 coefficients are `Float64` literals, an exception to the no-`Float64`-literal rule limited
  to methods on `Float64`/`Float32` arrays (no derivative goes through the uniforms). Sobol prices move at the 1e-15
  level. Upstream (StatsFuns/SpecialFunctions) could adopt it; then this method goes.
- **Status:** active

## D-018 (2026-12-07, #68) Device broadcasts over arrays and scalars; Mooncake rules for the device draws

- **Decision:** on the device, a payoff broadcast passes the fields it needs as scalar arguments (the European and binary
  payoffs: `payout_strike.(ST, K, isCall, P)`), not a closure over the payoff. The draws on the device (CURAND normals,
  the gamma and inverse Gaussian kernels) have Mooncake rules in `FinancialMonteCarloCUDAMooncakeExt`: the normals carry
  no derivative, the subordinator increments their pathwise partials in the two parameters of the law, from
  `device_draws_and_partials!` (same seed and variates as the primal draw).
- **Why:** Mooncake on CUDA threads partials only through GPU arrays and real scalars of a broadcast, and cannot
  differentiate CURAND (ScopedValue) or a kernel launch (pointer bitcast). With both, Mooncake reverse in `CudaMode`
  works for five of the seven models of `test/cuda/test_ad_cuda.jl`, equal to ForwardDiff to 1e-13.
- **Consequences:** a new device payoff or draw follows the same pattern; the host engines keep their closures. The pair
  extension is an exception to one extension per weak dependency. Kou (jump kernel) and the lognormal mixture (tuple
  broadcast) remain on #68 (continued in #100 after #68 was closed).
- **Status:** active

## D-019 (2026-12-08, #67) Every sampling draws a jump size by inversion: one uniform, `jump_quantile`

- **Decision:** plain Monte Carlo and the Sobol overflow draw the size of a jump as one uniform, sized by
  `jump_quantile(model, u)`, as antithetic and Sobol sampling already did. `jump_raw`, `jump_raw_type`, `jump_size`,
  `compute_jump_size`, `RawJump` and `QuantileJump` are gone; a `JumpRecord` is one list (path, grid point, uniform).
- **Why:** with `StandardMC` the direction of a Kou jump compared a uniform with `p`, so the size was piecewise constant
  in `p` and its pathwise derivative missed the effect of `p` on the jumps. The quantile is continuous in every
  parameter of the jump law. One code path for every sampling, one random number per jump.
- **Consequences:** the random stream of `StandardMC` changes for Kou and Merton: seeded prices move within the Monte
  Carlo error. A `log` per Kou jump and a `norminvcdf` per Merton jump replace `randexp`/`randn`, on λT jumps per path:
  no measurable cost (2026-12-08, one process per variant, two rounds, `StandardMC` 100 000 paths × 50 steps, λ = 5:
  Kou 132–142 → 126–132 ms, Merton 134–142 → 133–138 ms, ForwardDiff gradient of Kou on 20 000 paths 53–56 ms both).
  The uniform is clamped by `open_unit`, which truncates the exponential jumps at about `36 / λ±`, as antithetic and
  Sobol did. A new finite activity model needs only `jump_quantile` and `compute_drift`.
- **Status:** active

## D-020 (2026-12-09, #100) Mooncake on the device for the jumps and the lognormal mixture

- **Decision:** the device paths of Kou and Merton take their jumps as the host ones: `record_jumps` and `jump_sizes` on
  the host, then a device method of `add_jump_sizes!` (sorted by path with `path_order`, uploaded, the jump kernel), with a
  Mooncake rule: linear in X and in the sizes, the adjoint of a size the reverse cumulative sum of its row of the
  cotangent at its grid point. The device step of the lognormal mixture (`lnm_step!` on a CuArray) broadcasts the
  volatilities and log weights as scalars (`LNMEuler{N}`), with a Mooncake rule from the closed-form partials of the
  host rule (`lnm_variance_and_partials`).
- **Why:** Mooncake cannot differentiate a kernel launch (a pointer bitcast), nor thread a broadcast over a tuple of
  tuples; with the tuples as scalars it ran but gave NaN, so the step has its own rule as on the host.
- **Consequences:** Mooncake reverse in `CudaMode` works for every model of `test/cuda/test_ad_cuda.jl`, equal to
  ForwardDiff to 1e-10 (2026-12-09, MX150). Prices are bit-identical to before (same draws, same order). Device price
  times before → after, alternating processes on the MX150: Kou 182-226 → 197-203 ms, Merton 163-234 → 190 ms, the
  lognormal mixture 187.5 → 168 ms, at par within the spread of the runs.
- **Status:** active

## D-021 (2026-12-09, #104) Function, Type and Vararg arguments only passed on are type parameters

- **Decision:** an argument of type `Function`, `Type` or `Vararg` that a method only passes on to another call (and
  does not call itself) is declared as a type parameter: `f::F`, `::Type{T}`, `args::Vararg{Any, N}`; a struct field
  holding a function is a type parameter too (`MonteCarloDiffEqModel{M, F}`).
- **Why:** Julia does not specialize a method on such an argument when it is only passed on, so the inner call becomes a
  dynamic dispatch (found with PatternVectors#28). Fixed in `MonteCarloDiffEqModel.final_trasform`, `on_sobol_paths`,
  `device_launch!` of the CUDA extension and the surface metrics.
- **Consequences:** none of these was in a per-path loop; the gain is not measured. `MonteCarloDiffEqModel` has a second
  type parameter, its default transform is `identity`.
- **Status:** active

## D-022 (2026-12-09, #88) Control variates: one main run, the moments of the estimator

- **Decision:** the main run of `ControlVariates` simulates once and prices the payoff and its control on the same
  paths, each with its concrete type, into the per-path values `Y = X + c (V - E[V])` (`control_variate_values`); the
  price is `mean(Y)`, and `payoff_moments` (the batched `mean_and_variance` with one pilot for all batches) takes the
  moments of `Y`. `paths_per_draw(::ControlVariates)` is that of the inner sampling. `ControlVariates` stays a sampling
  (the method redesign is #89).
- **Why:** the main run went through the array `pricer` on `[payoff, control]`, a vector with an abstract element type
  (run-time dispatch, an allocation, a conversion), and `variance`/`confinter` fell through to the generic
  `payoff_moments`, which gave the moments of the plain payoff with `paths_per_draw = 1`, even with `AntitheticMC`
  inside. Given the independent pilot, `c` and `E[V]` are constants, so the `Y_i` are independent samples and their
  variance is that of the price.
- **Consequences:** prices equal to the former ones up to rounding, not bit for bit (`mean` is linear). `variance` and
  `confinter` with `ControlVariates` report the reduced variance.
- **Status:** active

## D-023 (2026-12-17, #117) Parameters are a NamedTuple; flattened only for optimizers

- **Decision:** `get_parameters(x)` returns `NamedTuple{parameter_names(T)}(parameter_values(x))` (a tuple field stays
  a tuple); a `ShiftedProcess` gives the flat merge of its model's parameters and `α`. `set_parameters!` takes that
  NamedTuple (a subset keeps the other values) next to the flat `AbstractVector` method, which keeps the Zygote rule.
  `parameter_vector(params)` is the one helper flattening a NamedTuple into a vector in order.
- **Why:** the vector cost one to eight heap allocations per call and lost the names: FinancialChebyshev looked the
  parameters up with `findfirst` on `parameter_names` at every `pricer` call. A NamedTuple is isbits for a model, read
  by name at compile time, and passes to the GPU and the AD back-ends as a value.
- **Consequences:** breaking (0.12): code indexing `get_parameters(x)[i]` or handing it to an optimizer calls
  `parameter_vector` first (FinancialCalibrator `calibrate.jl`, `sensitivities.jl`; FinancialChebyshev reads by name).
  A shift of a shifted model is not supported (the name `α` would repeat). The flat vector of a model without
  parameters (`Spot`) is a `Vector{Union{}}`.
- **Status:** active

## D-024 (2026-12-22, #86) Correlated Black-Scholes is a model of its parameters, on the kernel of one Brownian motion

- **Decision:** `MultivariateBlackScholesProcess` holds two tuples, the volatilities and the correlations of the pairs, not
  the models of its components and a matrix as the copulas do. Each correlated step is a chain of `bm_step!`, one per
  normal, through two buffers. The copulas stay, documented as models of one date (superseded: removed by D-028); the
  machinery of the multivariate models is tested on the new model.
- **Why:** with tuples the model is isbits: its parameters are the ones of an optimizer (`parameter_count` from the type), it
  can enter a GPU kernel, and a struct of arrays next to active numbers is what Enzyme asks runtime activity for. A
  chain of `bm_step!` reads each normal once per component that uses it, more passes than one fused kernel, but needs no new
  adjoint and no rule in three extensions, and every back-end that works on Black-Scholes works on it.
- **Consequences:** `component_count(model)` instead of `length(model.models)`; the constructor from `BlackScholesProcess`es
  keeps only their volatilities.
- **Status:** active

## D-025 (2026-12-22, #94) Pricing plans: CommonSolve's verbs, a constant structure and values of the model

- **Decision:** `plan = init(method, model, und, zero_rate)`, `solve(plan, payoffs)`, `with_model(plan, model)`,
  `with_market(plan, und, zero_rate)`; the five-argument `pricer` is unchanged. A `PricingPlan` holds the inputs, a
  `structure` (constant for differentiation, may grow at the first payoff that needs it) and `values` (functions of the
  parameters of the model, computed with their number type). A method takes part through `plan_structure`,
  `plan_values`, `plan_price`, `widen!`; the default prices with `pricer`.
- **Why:** the payoffs are not in `init`, so a size chosen from a tolerance, which needs the maturity and the strikes,
  is chosen at the first `solve` and kept. `with_model` returns a new plan instead of a `reinit!` that writes in the first
  one: dual numbers do not fit in a plan of `Float64`, a mutation stops Zygote, and `reinit!` is SciMLBase's, not
  CommonSolve's. CommonSolve brings the names, not speed: its `init` and `solve` are the ones SciML exports, so both
  packages can be loaded; names of our own exported next to StochasticDiffEq would clash.
- **Rejected:** a cache inside `pricer` (hidden state, keyed on the parameters); payoffs in `init` (one plan per
  smile, nothing shared by the maturities); a macro package or SciMLBase as the dependency (52 packages in its manifest).
- **Consequences:** the structure is an argument of `plan_price`, not a field next to active numbers, and the four verbs
  are inlined, with the structure behind a compiler barrier (`kept_structure`): the arrays of a plan that is a global
  constant would be inlined in the broadcasts with active numbers. Enzyme goes through a plan without runtime activity. The default plans of the Monte Carlo and
  Vibrato methods save nothing yet (measurements in `references/metrics.md`).
- **Status:** active

## D-026 (2026-12-24) The benchmarks run with AirspeedVelocity.jl

- **Decision:** `benchmark/benchmarks.jl` defines `SUITE`, and AirspeedVelocity.jl's GitHub action compares it with the default branch on every
  pull request, in one comment. The same layout and the same workflow file in every package of the author. The scripts whose numbers are in the
  docs or in the references stay in `benchmark/`, run by hand.
- **Why:** the packages had five runners of their own; the one here listed the timings of a commit and compared nothing. An established library replaces them (the author's choice, 2026-12-24).
- **Consequences:** each version is measured once, in one process, on a shared runner, so a ratio beyond 20% is measured again in
  alternating processes before it is believed (rcalxrc08/FinancialFFT.jl#162). No timings on the pushes to the default branch.
- **Alternatives:** a package of the author with alternating processes (one more repository); identical scripts copied in every package.
- **Status:** active

## D-027 (2026-12-24, #145) A family of models is a promise, a property is a function

- **Decision:** `LevyProcess` holds only the models whose log price has independent and stationary increments: Black–Scholes, Merton, Kou,
  Variance Gamma, NIG. `ItoProcess` is next to it, for the other models with continuous paths: Bachelier, Heston, the lognormal mixture. Whether the prices
  scale with the forward is a function, `scales_with_forward(model)`, with a default.
- **Why:** `ItoProcess` was a subtype of `LevyProcess`, so no method could dispatch on either: FinancialFFT and FinancialChebyshev each kept a
  list of models by hand, where a new model is forgotten without an error.
- **Rejected:** a trait for the linear exponent (it is what a Lévy process is); a supertype for the scaling (a wrapper has the answer of the model it
  holds, and a type has one supertype); removing `ItoProcess` (VibratoMonteCarlo 0.10 dispatches on it, and it would not load; superseded: removed by D-029).
- **Consequences:** `BlackScholesProcess` is no longer an `ItoProcess`; Heston, the mixture and Bachelier are no longer a `LevyProcess`. A package that relies on
  `LevyProcess` needs this version in its compat: with an older one Heston passes for a Lévy process. The promises are tested on the paths.
- **Status:** active

## D-028 (2026-12-25, #23, #46, #130, #149) No Gaussian copulas

- **Decision:** `GaussianCopulaNVariateProcess` and `GaussianCopulaNVariateLogProcess` are removed, in the breaking 0.13.
  `MultivariateBlackScholesProcess` is the multivariate model.
- **Why:** they gave the prices of each date a joint law and none across the dates, so every payoff that depends on the path or on an early
  exercise was wrong, also on a single component (an Asian call of 6.39 priced 2.50, an American put of 9.88 priced 23.5). A model whose
  paths are not paths breaks what `simulate` promises. With Black-Scholes components the law of one date is the one of the
  correlated Black-Scholes model, which has valid paths, costs less and has every derivative.
- **Rejected:** a check that refuses the other payoffs (a list of payoffs to keep, and the paths would still be wrong for a user's own payoff);
  a package of their own (the same wrong paths, elsewhere).
- **Consequences:** no multivariate model for components with jumps or stochastic volatility, until one with a joint law of the paths is
  written (#103). Every model that the package simulates itself is isbits,
  and every field of a model is a parameter.
- **Status:** active

## D-029 (2026-12-25, #147) The number type comes from the fields, and a type of the tree says something

- **Decision:** a model and an engine have one type parameter per field, no `numtype`, and their abstract types have no parameter. One generated
  method of `number_type` promotes the number types of the fields of a model, an engine, an underlying, a rate and a curve. `BaseProcess` is a
  model: `SingleNameProcess` (with `LevyProcess` and its two families) or `MultivariateProcess`; the engines have their own root. The abstract types that
  told no methods apart are gone: `ItoProcess`, `AbstractGeometricBrownianMotion`, `ParallelMode`, `AbstractCudaMode`, `AbstractMultiThreading`,
  `AbstractMultiProcess`, the three basket families without a payoff (39 abstract types become 28).
- **Why:** the promoted `numtype` was computed in every constructor and repeated what the parameters of the fields say; a user's model had to
  do the same. The scalar, vectorial and N-dimensional names made three levels of one difference, one name or several.
- **Rejected:** one parameter for all the fields (a derivative in one parameter 5-37% slower: the others become dual numbers); a plain recursion over the
  fields, also through generated bodies that call each other (not inferred for a wrapper of a mixture: found by the `@inferred` tests of FinancialClosedForms, so the
  generator writes the whole tree of the fields in one body); `Base.@assume_effects` on it (it runs `zero(T)` while compiling, unsafe for Reactant); a default
  for an unknown field (it would lose the derivatives of the field without an error).
- **Consequences:** breaking for a user's model: `<: LevyProcess{num}` becomes `<: LevyProcess`. Payoffs keep `numtype`, an array of different options needs
  it (#146). `AbstractUnderlying`, `AbstractZeroRateCurve` and `AbstractMonteCarloConfiguration` stay with one subtype here: a user can plug in another.
- **Status:** active

## D-030 (2026-12-25, #140) One type per engine, its drift a number or a curve

- **Decision:** the engines take a `Rate`, `Union{Number, AbstractCurve}`, as `Underlying` and `ZeroRate` since D-014; the three `...Vec` types are
  removed. An engine or a model has one file, its Sobol body included.
- **Why:** the two types of each engine had the same `simulate!`, on the union of both. What differs is the integral of the drift over a step,
  and `step_drifts` dispatches on the drift itself.
- **Consequences:** `SubordinatedBrownianMotion` has the names of the other engines, `σ, μ, θ, subordinator`. The drift of an engine is
  a curve only if the model's rate or dividend is one: the methods compiled are the same as before.
- **Status:** active

## D-031 (2026-12-25, #139) `with_parameters` instead of `set_parameters!`

- **Decision:** the function that returns a model with other parameters is `with_parameters`, as `with_model`, `with_market` and `with_mode`, which
  return a changed copy too. `set_parameters!` stays for one release, deprecated.
- **Why:** the `!` says that the model changes; a caller who does not take the returned value has a calibration loop that never moves, without an error.
- **Consequences:** a user's method of `set_parameters!` for a model of their own is not called by `with_parameters`: it has to move to the new name.
- **Status:** active

## D-032 (2026-12-26, #138) What is exported

- **Decision:** exported is what a user writes to price: models, payoffs, smiles and surfaces, curves, the samplings and the modes that are not the
  default, `get_parameters` and `with_parameters`. The other documented names are `public`: the defaults, the engines, the names for packages with their own methods.
  `Curve` is renamed `RateCurve`; the old name stays for one release, deprecated.
- **Why:** the README had to write `FinancialMonteCarlo.` in front of a smile and of `CudaMode`, while the engines, which only models use, were exported. `Curve` is too
  general a name to put in a user's namespace.
- **Consequences:** breaking for a user of the engines (VibratoMonteCarlo). `test/context.jl` compares the API page with the exported and public names.
- **Status:** active

## D-033 (2026-12-27, #155) One list of the constants for differentiation

- **Decision:** `CONSTANTS` in `src/01_utils/utils/constants.jl` (included last) names every function whose result has no derivative in any argument, for any number
  type: the checks, the seed and the draws, number types, indices, the structure of a plan. The extensions of Enzyme and Mooncake define their rules in a loop over it. What a back-end
  leaves out is in `NOT_CHAINRULES`, `NOT_ENZYME`, `NOT_MOONCAKE`, with the reason. The `@non_differentiable` stays next to each function (D-013), and `test/ad/constants.jl`
  compares the list, the marks and the rules. As FinancialFFT (its D-027).
- **Why:** ChainRules, Enzyme and Mooncake do not read each other's marks: of the functions marked for Zygote, most were differentiated by the other two, and nothing said which
  differences were meant.
- **Exceptions, measured:** `zero_of_types` and `call_put_sign` run on every element of a broadcast, where a rule makes a call of an inlined constant (a gradient of one step on 100 000 paths:
  Enzyme 2.8 → 3.0 ms, Mooncake 10.8 → 12.1 ms). The checks have no rule for Enzyme: they return nothing, and the rule cost 3%. `price_type` is known when the caller is compiled.
- **New constants:** `exercise_times`, the whole backward procedure of Longstaff–Schwartz: the regressions reach the price only through comparisons, so the derivative is that of the discounted payout
  at fixed exercise times, and Enzyme and Mooncake no longer differentiate the regressions. Also `subordinator_type` (a quantile computed for its type), `price_type`,
  `jump_count`, the validation of smiles and surfaces (a surface can now be built inside a function differentiated by Mooncake) and `maturity_indices`.
- **`path_range` is not in the list:** with dual numbers its result has a derivative. The barriers only compare it, so it keeps a rule of its own in the two extensions.
- **Consequences:** a new constant is a mark and a name in the list. For Mooncake the scalar draws are primitives now: the reverse pass does not restore the state of the
  generator, as for `record_jumps` and Mooncake's own rules of `rand!`. The gradients do not read it, and `set_seed!` resets it.
- **Alternatives:** the list filled by the macro `@option_type`: hidden, and the test finds a missing name anyway. A rule for scalar indices (`maturity_index`): no measurable gain.
- **Status:** active; completes D-013

## D-034 (2026-12-28, #159, #99) A draw of a subordinator is differentiated at a fixed probability, not through its sampler

- **Decision:** `dG/dp = -(∂F/∂p) / f` for the gamma and inverse Gaussian increments, in one pair of scalar functions (`draw_partials`, `draw_second_partials`, `src/02_models/models/subordinator_partials.jl`) shared by the dual numbers, the
  Mooncake and Enzyme rules and the CUDA kernels. The samplers are unchanged, and the prices too, bit by bit.
- **Why:** the sampler accepts or picks a root with a probability that depends on κ and on the time step. The derivative of that choice is lost once per step, without an error: -0.82 for -0.36 in κ with 5 steps. Mooncake took the
  draws as constants: -0.18. The tests compared the back-ends with each other.
- **The gamma shape** has no closed form and no package: the power series for z under exp(ψ(α + 1)) and α < 8, else a Gauss-Legendre sum of 32 nodes on the side where the integrand has one sign. Rejected: the continued fraction of AS 187
  (about sqrt(α) terms, and a cancellation next to the peak), the fits of PyTorch (error of about 1e-3).
- **Float64 formulas for Float32 inputs,** as D-017: `log(z) - ψ(α)` and `x/λ - …` cancel in Float32.
- **Second derivatives are right, the third order throws:** the second partials in plain numbers, multiplied by the products of the infinitesimal parts, so no type of dual number needs a `digamma` or an `erfcx` of its own. A first-order formula alone would drop a term in silence.
- **Other laws:** with dual numbers the sampler is differentiated for a list of laws where it is smooth in the parameters (`smooth_sampler`, a trait to which a user can add a law); for the rest an `ArgumentError` with dual numbers and in forward mode, `NaN` in reverse mode.
  An error in reverse mode would also stop a law of constants, which is right.
- **New dependencies:** FinancialToolbox (`innermost_value`) and SpecialFunctions, already there through StatsFuns.
- **Alternatives:** the law of a random time change with κ in a weight (VibratoMonteCarlo's `VibratoSaltando`): another estimator, not a derivative of the price that every back-end takes.

## D-035 (2026-12-28, #161) `ImpliedCurve` has a constant rate between its quotes, and is a type of its own

- **Decision:** the integral of an `ImpliedCurve` is linear between the points `(T_i, z_i T_i)`: constant forward rates, log-linear discount factors. It holds the quotes; after the last one the
  rate of the last interval goes on. `RateCurve` and `ImpliedCurve` share all but `value_at`, `integral` and `integral_partials` through `NodeCurve`.
- **Why:** it was a `RateCurve` through zero at time zero whose integrals match the quotes. Each node is then twice the mean of its interval minus the node before: equal quotes gave 0, 2z, 0, 2z, and
  the change of one quote went on to the last node with alternating sign. European prices at the maturities were right, an Asian option was off by 2% at 5% rates, an up and out option by 3%, and so
  were the sensitivities to the quotes. FinancialCalibrator builds the dividends and the rates of a market this way.
- **Alternatives:** the linear curve from the first quote instead of zero (right for equal quotes, the swing stays for the others); a spline or a monotone convex interpolation (smooth forwards, a
  system to solve, and a quote moves the whole curve): a user can build a `RateCurve` with the nodes of any of them.
- **Consequences:** the payoffs on the path, and those that expire between two maturities, change on an implied curve; nothing changes for the others. `values` of such a curve are the quotes.
- **Status:** active

## D-036 (2026-12-31, FinancialCalibrator.jl#141) The exponential of the paths is FinancialToolbox's branch-free one

- **Decision:** on `Array`s of `Float32` and `Float64`, `exp_paths!` is a loop over `BranchFreeMath.exp`, `@simd ivdep`. Any other array or number type keeps the broadcast of `exp`.
- **Why:** Base's `exp` has branches, so the loop computed one number at a time: 4.0 ns in `Float64` and 4.6 in `Float32`, half of a Black-Scholes simulation, and no simulation was faster in `Float32`. The branch-free one takes
  1.2 and 0.4 ns (Xeon with AVX-512, one thread). The same function serves the paths of VibratoMonteCarlo (its D-016).
- **`ivdep`:** the loop reads and writes `X`. LLVM checks at run time that what it reads and what it writes do not overlap, finds that they do, and takes the scalar loop: without `ivdep` the new `exp` gained nothing.
- **Consequences:** the prices move by the last digits (one ulp per price of a path). No backend differentiates the approximation: dual numbers keep Base's `exp`, and `exp_paths!` has a rule in both modes of Mooncake and of Enzyme (forward since this change; both forward rules call `exp_paths_tangents!`). Without the forward rule of Enzyme the new `exp` made its forward mode up to 16% slower: in the code that Enzyme compiles the
  loop does not vectorize. With it (i7-8550U, 10 000 paths, 30 steps, Black-Scholes, against 0.13.4): one direction 7.3 to 4.3 ms in `Float64` and 6.9 to 2.8 in `Float32`, three directions 9.3 to 6.4 and 8.3 to 4.0. The step of the lognormal mixture has exponentials of its own, not touched here.
- **Status:** active

## D-037 (2026-12-31, FinancialCalibrator.jl#141) The normals of a `Float32` simulation are drawn in `Float64`, by blocks, and rounded

- **Decision:** `draw_normals!` on an `Array{Float32}` with a `MersenneTwister` or a `Xoshiro` draws blocks of 2048 `Float64` normals and rounds them. Other arrays and generators keep `randn!`.
- **Why:** `randn!` of Julia has a method for `Array{Float64}` that draws all the random bits at once; on any other array it draws one `Float64` number at a time and converts it. 10 000 normals took 1.8 ns each in `Float64`, 2.4 to 3.1 in
  `Float32`, now 2.0. A buffer as long as the array was slower (2.5): it leaves the cache.
- **Reverse mode:** Mooncake has a rule for the draw, without a derivative: traced, the loop over the blocks made the `Float32` gradient of a call twice as slow. Enzyme differentiates the loop. An `inactive` rule there is wrong in forward mode: it leaves the shadow of the buffer as it was allocated.
- **Consequences:** the `Float32` paths change with the same seed, as from a change of the generator. The `Float64` ones do not. Upstream, a method of `randn!` for `Array{Float32}` would make this one useless.
- **Status:** active

## D-038 (2026-12-31, FinancialCalibrator.jl#141) The draws under dual numbers have the type of the value

- **Decision:** `get_rng_type` takes the type of `innermost_value`: `Float32` for a dual number, a series or a tracked real on `Float32`. It was `Float64` for every number that is not an `AbstractFloat`.
- **Why:** a `Float64` normal promotes the arithmetic of a dual number on `Float32`, which is then rounded back into the paths. In VibratoMonteCarlo, which reads the type of its nodes from it, the derivatives of `PureLRM` on `Float32` inputs came out in `Float64`.
- **Consequences:** the `Float32` derivatives use the random numbers of the `Float32` price, where they were those of the `Float64` one. `Float64` does not change.
- **Status:** active

## D-039 (2027-01-02) The benchmark suite has a row for each path, in both types

- **Decision:** every model in `Float64` and `Float32`; the samplings on a model with jumps and on one without; a surface on a plan at new parameters; gradients with Mooncake and Enzyme on Heston. Gone: the cases that run the loops of another row.
- **Why:** the comments of the past pull requests show about 20 rows that always move together: the same simulation with another payoff at the end. Nothing measured `Float32`, the plans or the reverse modes.
- **Consequences:** how a row is chosen is in `benchmark/CONTEXT.md`.
- **Status:** active

## Search visibility (2026-12-02)

The docs set `canonical` to https://rcalxrc08.github.io/FinancialMonteCarlo.jl/stable/, so the versioned and unversioned copies of a page count as one for search
engines, and `CITATION.cff` gives GitHub and Zenodo the citation metadata; the GitHub description, homepage and topics
were set at the same time.
