# Status

_What is in flight. Layer 4: volatile, rewritten freely; GitHub issues are the source of truth for tasks, this file is
the index an agent reads first._ Updated: 2027-01-02

## Current focus

#185 (2027-01-02, not released): a `BigFloat` simulation with `SobolMC` never returned, because of `norminvcdf` (JuliaMath/SpecialFunctions.jl#557). The points become normals with the quantile in `Float64` (`normal_quantile`): go back to `norminvcdf` when the upstream issue is fixed.

CI (2027-01-02): the tests run in three parallel jobs for each Julia version, the lines of `files` in `.github/workflows/CI.yml`, and the benchmark suite has a row for each path (D-039), `Float32`, plans and reverse modes included.

0.13.6 (2027-01-02, LocalRegistry), #181: an SDE with jumps was priced too low. The StochasticDiffEq extension reads every path at the dates of the grid, and no longer by position, since the solver saves the state at the jumps too.

FinancialCalibrator.jl#141 (2027-01-01, D-036 to D-038, 0.13.5, LocalRegistry; pull requests #174, #175 and #176): `Float32` simulations are faster than `Float64` ones. The exponential of the paths vectorizes, with a forward rule of Enzyme of its own; the
normals of a `Float32` simulation are drawn by blocks (its paths change with the same seed); dual numbers on `Float32` draw `Float32` normals. What stays slow: #177.

0.13.4 (2026-12-31): the partials of the integral of an `ImpliedCurve` (`integral_partials`) are `SVector`s, for the gradients of FinancialCalibrator with Zygote (rcalxrc08/FinancialClosedForms.jl#27).

Open on the derivatives of the simulations: the intensity of the jumps of Kou and Merton (#171), and Heston with the Euler scheme at calibrated parameters (#55, the wrong sign in `σ`).

0.13.3 (2026-12-31), #168: a reverse rule for the surfaces on the plan of a method (`references/autodiff.md`), for the gradients of FinancialCalibrator with Zygote.

Check of the package against the notes on automatic differentiation (2026-12-28, released in 0.13.2 on 2026-12-29): the Enzyme rules under `set_runtime_activity` (`references/autodiff.md`), the derivative of the integral of a curve at 0
(lost with DualNumbers, and with Zygote on a curve that starts at 0), and the offsets of a surface from the public functions of ArraysOfArrays (`maturity_offsets`), no longer from its fields.

Documentation design (2026-12-28, merged after the author's review): the structure is Tutorials, Guides, Theory, Reference
(`references/docs_design.md`); four theory pages with proofs; the bestiaries merged into Models and Payoffs, the overview and the portfolios manual into their
tutorials. `delta` with its default bump is biased on discontinuous payoffs, as the pathwise derivatives (#74): the docs say to pass a wider one.

#159 and #99 (2026-12-28, D-034, merged with PR #160): the derivatives of Variance Gamma and Normal Inverse Gaussian in κ and in the maturity, from a draw at a fixed
probability, not from the sampler; the prices are the same bit for bit. The kernels of the CUDA extension follow: the GPU suite passes (392 tests; in `test_ad_cuda.jl` the two models and the law of the subordinator, without Enzyme, which takes hours to compile there).

#161 (2026-12-28, D-035, branch `implied-curve`): `ImpliedCurve` with a constant rate between its quotes, a type of its own. It changes the prices of payoffs on the path on such a curve.

#155 (2026-12-28, D-033, merged with #157): the constants for differentiation in one list, `src/01_utils/utils/constants.jl`, for ChainRules, Enzyme
and Mooncake; the exercise times of Longstaff-Schwartz are one of them. GPU suite 364 of 364. ForwardDiff does not read the list: #158.

0.13.0 (2026-12-26, breaking, LocalRegistry; PRs #150 and #151): the copulas removed (#23, #46, #130, #149, D-028); no number type
in the types of the models, a new type tree (#147, D-029); one type per engine (#140, D-030); the types of the
arguments written on the arguments (`references/conventions.md`); `with_parameters`, the new name of `set_parameters!` (#139, D-031); the exports (#138, D-032), `Curve` renamed `RateCurve`. The paths of
912 cases (models, engines, samplings, rates, number types) are those of 0.12.4 bit for bit. Suite 2428, 1 broken (known), on Julia 1.10.

0.12.4 (2026-12-25, LocalRegistry), #145 (PR #148, D-027): `LevyProcess` without Heston, the mixture and Bachelier; `scales_with_forward` here, from FinancialChebyshev. Then, with this
version in their compat: FinancialFFT (its list `linear_in_maturity` becomes `LevyProcess`), FinancialChebyshev (its own `scales_with_forward` goes),
VibratoMonteCarlo (the FFT density of the last step is for a `LevyProcess`, the other models throw).

Benchmarks on AirspeedVelocity.jl (2026-12-24, D-026): a comment on every pull request compares the suite with master, the same workflow in every
package of the author; the script of #85 is the group `constructors`.

0.12.3 (2026-12-24, LocalRegistry), #134 (PR #136): `delta` and `rho` with `Float32` inputs, the bump and both prices in the float type of the price
(`metrics/bump.jl`). `Float64` results unchanged.

0.12.2 (2026-12-23, LocalRegistry), #94 (PR #133, D-025): pricing plans, `init`/`solve` of
CommonSolve with `with_model` and `with_market`, and the hooks of a method with a plan of its own. FinancialFFT 0.11.4 (its
plans) and FinancialCalibrator 0.7.0 (its loss on a plan) follow. Plans in `CudaMode` tested on an MX150
(`test/cuda/test_plans_cuda.jl`), the other GPU files pass (248 tests; `test_ad_cuda.jl` not run again). Open: #132, Monte
Carlo plans that keep the paths or the normals; #135, Mooncake on a surface in `CudaMode` with the strikes on the host.

0.12.1 (2026-12-22, LocalRegistry; General later), #86 (PR #131, D-024): `MultivariateBlackScholesProcess`, the first multivariate model whose
paths are paths, on the kernel of one Brownian motion (`bm_step!`), so every back-end and `CudaMode` work; the ND machinery is
tested on it. The copulas are documented as models of one date, with measurements (bestiary). Found on the way and fixed:
the log copula started its paths from 0, a payoff on a component was a `MethodError` in `CudaMode`; left: #130 (a dual `ρ`
changes the random numbers of the copulas). Suite 2111/2111 on Julia 1.13.4, the new GPU testset 16/16 (MX150).

#120 (2026-12-18, merged, tests only): `metrics/surfaces.jl` spent 172 of its
186 s compiling the surface's Mooncake (85 s) and Enzyme (84 s) gradients (second calls 0 s; Julia 1.12, 4 CPUs). Both
checks moved next to the two-leg position of `ad/mooncake.jl` and `ad/enzyme.jl`, which already compile Black-Scholes on
Xoshiro; `surfaces.jl` keeps ForwardDiff against the smiles (15 s). The three files in one process: 813/818 s before,
764/724 after; full suite on one machine: 1140 s before, 1083/1070 after.

#117 (2026-12-17, D-023, released in 0.12.0): `get_parameters`
returns a `NamedTuple` (no allocation; `ShiftedProcess` a flat merge with `α`), `set_parameters!(model, ::NamedTuple)`,
`parameter_vector` flattens for optimizers (`NEWS.md`). Breaking: FinancialCalibrator, FinancialChebyshev,
FinancialFFT, VibratoMonteCarlo and FinancialClosedForms took it with their compat bumps.

0.11.2 (2026-12-13, General and LocalRegistry): #114, Zygote failed on every gradient in `CudaMode` in 0.11.1
(`MethodError: iterate(::Nothing)`): the device modes of `to_mode` had a method `rrule(…) = nothing`, which Zygote
takes for a rule; now an `@opt_out` (PR #115). Found by FinancialFFT's GPU suite (48 Zygote errors); the reproducer of
#114 gives the gradient with the fix. Since 0.11.1 only that and the GR compat of the docs.

0.11.1 (2026-12-12, General and LocalRegistry): #100, #104, #88, #97, #108, #109. Timed against 0.11.0 on
`benchmark/benchmarks.jl` (38 benchmarks, three alternating fresh processes per version, same manifest): minima 1.003
in geometric mean (0.92 to 1.05), medians 1.010, no benchmark with more allocations. The copula basket, 4-6% slower in
each pair of that pass (the old version ran first), ties in four more rounds with the order alternated (best 147 ms
against 151 ms, medians 162-167 against 160-169 ms); #104 has no measurable effect on the suite.

#104 (2026-12-09, D-021, released in 0.11.1): `Function`/`Type`/`Vararg` arguments only passed on are type parameters
(`MonteCarloDiffEqModel{M, F}`, `on_sobol_paths`, `device_launch!`, the surface metrics); not measured.

#88 (2026-12-09, D-022, released in 0.11.1): the control variate main run simulates once with the
payoff and its control concretely typed (`control_variate_values`, `Y = X + c (V - E[V])`); `variance`/`confinter` report
the moments of the estimator, also batched; `paths_per_draw` of the inner sampling. Prices equal up to rounding. #89 (the
method redesign) builds on it.

#100 (2026-12-09, D-020, released in 0.11.1): Mooncake reverse in `CudaMode` for Kou, Merton and the lognormal mixture
(the device jumps through `add_jump_sizes!` with a rule, the device mixture step with a rule from the host partials):
equal to ForwardDiff to 1e-10 on the GPU, prices bit-identical. Every model of `test/cuda/test_ad_cuda.jl` now works
with Mooncake reverse on the device; Enzyme stays blocked upstream (#101).

0.11.0 (2026-12-08, LocalRegistry, General since): #67 (jump sizes by inversion with every sampling, D-019:
seeded `StandardMC` prices of Kou and Merton move within the Monte Carlo error, hence the minor bump) and
`subordinator_type(law)`, the number type of subordinator draws, for VibratoMonteCarlo#89 (Float32 VG/NIG).

#67 (2026-12-08, D-019): every sampling draws a jump size as one uniform sized by `jump_quantile`, so the derivative of
a Kou price with respect to `p` is complete with `StandardMC` too; `jump_raw`, `jump_size`, `compute_jump_size`,
`RawJump`, `QuantileJump` removed, `JumpRecord` is one list. Seeded `StandardMC` Kou and Merton prices move within the
Monte Carlo error; no measurable cost.

Docs (2026-12-08, merged): `api.md` lists `parameter_count` and `underlying`; the bestiary points to FinancialFFT's
docs, which derive `ψ(1)` with Symbolics and check it against `compute_drift`.

#68 (2026-12-07, released in 0.10.4): Mooncake reverse in `CudaMode` for Black-Scholes, Bachelier, Heston, normal inverse
Gaussian and variance gamma (D-018): Mooncake rules for the device draws (`FinancialMonteCarloCUDAMooncakeExt`, the
gamma and inverse Gaussian partials from `device_draws_and_partials!`) and the device European payoffs over scalars.
Left: Kou (jump kernel), the lognormal mixture (tuple broadcast), Enzyme. Found #99 (ForwardDiff in κ of variance gamma).

#96 (closed, released in 0.10.3): the Sobol normals from AS241 in two passes (`normal_quantiles!`, D-017), Sobol path-steps
1.4-1.5x faster (Black-Scholes 42-47 → 31 ns, Heston 79-82 → 55-60); blocks of points and the path layout measured, no
gain. VibratoMonteCarlo 0.7.4 uses `normal_quantiles!` and `sobol_skip!`.
#97 (2026-12-09, merged, released in 0.11.1): Mooncake with SobolMC, the Sobol point drawn by `next_sobol_point!` with a zero-tangent rule (the bitcast of `Sobol.next!`). #98 (2026-12-07, 0.10.3): the StochasticDiffEq
extension seeds the ensemble from the configuration (CI failed on the unseeded Kou forward).

0.10.0 (2026-11-25, breaking, #72, D-014): the underlying is an argument, `pricer(model, underlying, zeroCurve, method,
payoff)`; `Underlying{S, D}` and `ZeroRate{R}` one type each (number or curve); `MarketDataSet` holds
`name → underlying` and `key → model`. Registered first in LocalRegistry for the dependent packages; the same commit goes
to General. FinancialFFT 0.8, VibratoMonteCarlo and FinancialCalibrator follow.

0.9.1 (2026-11-23): #64 (the SDE extension is triggered by StochasticDiffEq; with DifferentialEquations 8 load
StochasticDiffEq), #85 (`@non_differentiable` validations, D-013), `parameter_count` (FinancialCalibrator#36).

## Active work

| Item | Branch | Issue | Next step |
|:--|:--|:--|:--|
| Surfaces: `EuropeanOptionSurface` on ArraysOfArrays, a fallback per metric (D-016) | merged | #83 (closed) | released in 0.10.2; FinancialCalibrator's loss on it (FinancialCalibrator#56), FinancialFFT's batched pricer (FinancialFFT#92) |
| Reactant: traced numbers in models, `set_parameters!` and smiles (weak extension, D-015) | `master`, 0.10.1 | #91 | done; FinancialCalibrator 0.4.4 compiles its closed-form loss with Reactant |
| Zygote on the structs | `claude/issue-109-curve-from-vector` | #80 (closed 2026-12-09), #108 (closed), #109 | #108: `to_mode` rule on the host modes (PR #110, merged 2026-12-10); #109: curves from vectors, one dispatch on `Val(N)` and a rule for `static_nodes` (PR #111, merged); both released in 0.11.1 |
| Parameters as a NamedTuple (D-023) | `claude/issue-117-namedtuple` | #117 | review the PR; then the downstream updates and the release of 0.12.0 |
| New models | — | #103 (continues #62) | Bates, SABR, CEV (Bachelier, ShiftedProcess and correlated Black-Scholes done) |

## Known issues

| Issue | Symptom | Workaround |
|:--|:--|:--|
| #100, #101 (#68 closed 2026-12-08) | AD in `CudaMode`: ForwardDiff for every model; Mooncake reverse for all but Kou and the lognormal mixture (#100); Enzyme blocked upstream (#101) | `@test_broken` in `test/cuda/test_ad_cuda.jl` |
| #82 | arrays of payoffs/positions price an off-grid maturity at the nearest node (5-7%) | `Nstep` with the maturity on the grid |
| #74 | pathwise Greeks of barrier options biased | `@test_broken` |
| #55 | Heston biased ~10% when Feller is badly violated | — |
| #65 | Enzyme fails on a Position with legs of different payoff types | — |

## Technical debt

- CI back on Julia '1' (2026-12-18): the pin to 1.13.3 (EnzymeAD/Enzyme.jl#4051) is gone, and the test environment
  requires Enzyme 0.13.220.
- #66 drop the Julia 1.10 Enzyme workarounds; #67 Kou derivative in `p` with StandardMC; #28 European payoffs without the whole path
  matrix.

## Working notes

Notes of an active initiative live next to this file as `state/YYYY-MM-DD-<topic>.md`. When the initiative ends, move
what stays true into `references/` or `references/decisions.md` and delete the note.
