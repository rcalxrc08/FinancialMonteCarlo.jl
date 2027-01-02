# Tests and CI

The groups, the shared data, what CI runs.

## Inputs

| Load | Why |
|:--|:--|
| `runtests.jl` | `TEST_GROUPS` (Structs, Models, Methods, Metrics, AD, Portfolio); each file in its own module, logged |
| `testutils.jl` | market data, `mc`/`mc_anti`/`mc_small`/`mc_small_anti`, `BS_CALL_REF`/`BS_PUT_REF`, `standard_payoffs`, `check_prices`, `capture_stdout` |
| `structs.jl`, `engines.jl`, `aqua.jl`, `context.jl` | Structs group: constructors and checks, Longstaff–Schwartz against a BigFloat fit, Aqua, the context layers |
| `models/black_scholes.jl`, `models/barrier_closed_form.jl`, `models/bachelier.jl`, `models/heston.jl`, `models/kou.jl`, `models/merton.jl`, `models/variance_gamma.jl`, `models/normal_inverse_gaussian.jl`, `models/lognormal_mixture.jl`, `models/shifted.jl`, `models/multivariate_black_scholes.jl`, `models/families.jl`, `models/parameters.jl`, `models/number_types.jl`, `models/diffeq.jl` | Models group |
| `methods/sobol.jl`, `methods/control_variates.jl`, `methods/parallel.jl`, `methods/multiprocess.jl` | Methods group |
| `metrics/statistics.jl`, `metrics/greeks.jl`, `metrics/surfaces.jl`, `metrics/plans.jl` | Metrics group (plans: every payoff as `pricer`, a method with a plan of its own; Float32 in, Float32 out; surfaces: layout, validation, the metrics of the smiles, ForwardDiff; the surface's Mooncake and Enzyme gradients are in `ad/mooncake.jl` and `ad/enzyme.jl`, #120) |
| `plan_method.jl` | a method with a plan of its own (a midpoint rule), for `metrics/plans.jl`, `ad/mooncake.jl`, `ad/enzyme.jl` and `ad/zygote.jl` (#94) |
| `ad/dual_numbers.jl`, `ad/forward_diff.jl`, `ad/reverse_diff.jl`, `ad/mooncake.jl`, `ad/enzyme.jl`, `ad/taylor_series.jl`, `ad/chain_rules.jl`, `ad/zygote.jl`, `ad/constants.jl`, `ad/subordinators.jl` | AD group (`constants.jl`: the list of the constants against the marks and the rules, D-033; `subordinators.jl`: Variance Gamma and Normal Inverse Gaussian against exact derivatives, κ and the maturity included, D-034) |
| `portfolio/algebra.jl`, `portfolio/multivariate.jl` | Portfolio group |
| `cuda/test_ad_cuda.jl`, `cuda/test_black_cuda.jl`, `cuda/test_device_paths_cuda.jl`, `cuda/test_fa_levy_cuda.jl`, `cuda/test_new_models_cuda.jl`, `cuda/test_plans_cuda.jl`, `cuda/test_smile_cuda.jl`, `cuda/test_surface_cuda.jl` | local GPU tests, not run by `runtests.jl` |
| `reactant/runtests.jl`, `reactant/Project.toml` | local Reactant tests (not on CI): `with_parameters`, constructors and smiles with traced numbers (D-015, #91); `REACTANT_BACKEND=cuda` on Linux |
| `references/testing.md` | reference prices and their sources, durations, what is not run |
| `references/workflows.md` | commands, CI matrix |

## Process

- A new test file is added to `TEST_GROUPS` and to one line of `files` in `.github/workflows/CI.yml` (a job per line, in parallel; `context.jl` checks it), and starts with `include("../testutils.jl")`.
- Reference prices from FinancialToolbox closed forms; seeded comparisons within an absolute tolerance (a change in RNG
  consumption can shift prices without being a bug).
- A derivative is compared with an exact one at least once, not only with another back-end: they can share the error (#159).
- Coverage through the public API only (#127): a test reaches code through exported functions or documented extension
  points (a user's `PathDependentPayoff` in `models/black_scholes.jl`, a method with a plan in
  `plan_method.jl`), not by calling internals, so that uncovered code shows dead code. The exception is `ad/constants.jl`, on the list itself.
- `test/wip/` is scratch with an outdated API, not run.

## Outputs

A green `Pkg.test()` (~20 minutes locally); `context.jl` green whenever a file is added, moved or renamed.

## Verify (Kaimon)

| Check | Expect |
|:--|:--|
| `run_tests()` summary | pass; reports the Julia of `kaimon.toml` |
| `include("test/context.jl")` | pass |
