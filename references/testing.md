# Testing

_The harness, the shared data, reference values, durations._ (Layer 3 reference.)

- `test/runtests.jl` runs an **explicit** list of files grouped in `TEST_GROUPS` (Structs, Models, Methods, Metrics, AD,
  Portfolio); a new test file must be added there. Each file is included into its own module, so files cannot share
  globals. The testsets report only at the end, so `run_test_file` logs `Running <file>` and `Finished <file> in N s`
  (flushed): a hung file shows up by name in a local log or on CI.
- A full local run takes about 20 minutes; run the groups one by one to see a summary per group. Most of the duration is
  compilation (`test/ad/enzyme.jl` alone is about 2.5 minutes, `test/ad/mooncake.jl` 1.5), so a new combination of
  model, payoff and numeric type costs more than its `Nsim`. A Mooncake or Enzyme gradient through a new payoff type
  compiles for about 85 s each on Julia 1.12 (the surface of #83, measured in #120), so such checks go into
  `test/ad/mooncake.jl` and `test/ad/enzyme.jl` next to a closure of the same shape, and the payoff's own file keeps
  the ForwardDiff check.
- `test/aqua.jl` (Structs group) runs Aqua.jl: method ambiguities, type piracy, unbound type parameters, stale
  dependencies and compat bounds must stay clean. `test/context.jl` (Structs group) checks the context layers. For type
  stability, JET's `report_opt` on `pricer`/`variance` finds only the intended runtime dispatch at the Sobol function
  barrier (`on_sobol_paths`).
- Every test file starts with `include("../testutils.jl")` (or `"testutils.jl"` at top level) so it also runs
  standalone. `test/testutils.jl` holds the shared market data (`S0, K, r, T, d, D, sigma`), the configurations `mc` /
  `mc_anti` (for comparisons with reference prices) and `mc_small` / `mc_small_anti` (for what does not depend on the
  Monte Carlo error: shapes, finite prices, identities on the same seed), reference prices (`BS_CALL_REF`,
  `BS_PUT_REF`: the forward, European and binary European entries are the closed forms of FinancialToolbox,
  `blsprice`/`blsbin`, the American, barrier and Asian ones hard-coded estimates), `standard_payoffs()` and
  `check_prices(model, rfCurve, mc, payoffs, refs; toll)` (one testset per payoff: compares with `refs` when present,
  otherwise checks the price is finite). `capture_stdout` tests the package's `display`/`print` overloads.
- `test/models/barrier_closed_form.jl` checks the four single barriers against `blsdownout`/`blsdownin`/`blsupout`/
  `blsupin` of FinancialToolbox ≥ 0.8.1 with the Broadie-Glasserman-Kou shift of the barrier for discrete monitoring,
  and records the bias of their pathwise delta as `@test_broken` (#74).
- Tests compare seeded MC prices with reference values within an absolute tolerance, so a change in RNG consumption can
  shift prices without being a bug.
- `test/cuda/` (needs a GPU) and `test/wip/` (scratch, outdated API) are not run. `test/cuda/test_ad_cuda.jl` checks the
  AD backends in `CudaMode` against finite differences (needs Enzyme and Mooncake in the environment, about 3 hours);
  the upstream causes are in the comment above `BROKEN` in that file (#68, now #100 and #101, `autodiff.md`). Mooncake reverse is broken
  only for Kou and the lognormal mixture (`BROKEN_MODELS`).
- Closed forms in tests and docs come from FinancialToolbox (`blsprice`, `blsbin`, `blsimpv`), never written by hand; it
  is a dependency of `docs/` and `test/`. The Bachelier closed form waits for rcalxrc08/FinancialToolbox.jl#84.
- `test/ad/subordinators.jl` compares the derivatives of Variance Gamma and Normal Inverse Gaussian with exact ones (#159). FinancialFFT depends on this package, and is only in LocalRegistry, so the numbers are constants,
  computed in an environment with both:

  ```julia
  using FinancialMonteCarlo, FinancialFFT, ForwardDiff
  price(Model, x) = pricer(Model(x[1], x[2], x[3]), Underlying(x[5], 0.01), ZeroRate(x[6]), CosMethod(1e-8), EuropeanOption(x[4], 100.0))
  for Model in (NormalInverseGaussianProcess, VarianceGammaProcess), κ in (0.2, 2.0)
      println(Model, " ", κ, " ", ForwardDiff.gradient(x -> price(Model, x), [0.2, -0.1, κ, 1.0, 100.0, 0.02])) # σ, θ, κ, T, S0, r
  end
  ```
