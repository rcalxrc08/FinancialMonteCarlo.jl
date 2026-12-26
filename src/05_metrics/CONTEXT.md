# Stage 05: metrics

The pricing pipeline and every metric built on it, and the output number types.

## Inputs

| Load | Why |
|:--|:--|
| `metrics.jl` | the aggregator |
| `metrics/seed.jl` | `set_seed!`, `reseed!`, `seed_device!` |
| `metrics/utils.jl` | `compute_indices` (included by `metrics/pricer.jl`) |
| `metrics/pricer.jl` | `pricer` for payoffs, arrays, positions, smiles, vectorial processes, market data sets |
| `metrics/pricer_cv.jl` | control variates: `control_variate_setup` (the pilot), `control_variate_values` (Y per path), `control_price`, their `pricer` and `payoff_moments` (#88) |
| `metrics/distribution.jl` | `distribution` |
| `metrics/bump.jl` | the bumps of `delta` and `rho` in the float type of the price: `price_float`, `default_bump`, `in_precision` (#134) |
| `metrics/delta.jl`, `metrics/rho.jl` | bump-and-reprice with `@set` |
| `metrics/confinterval.jl` | `confinter`, Student intervals |
| `metrics/variance.jl` | `variance`, `independent_samples`, `sample_count`, `per_path_variance`, `payoff_moments` |
| `metrics/surface.jl` | every metric of a surface for every method: the smiles one after the other (#83, D-016) |
| `metrics/plan.jl` | the pricing plans: `init`, `solve` (CommonSolve's), `with_model`, `with_market`, and the hooks of a method with a plan of its own, `plan_structure`, `plan_values`, `plan_price`, `widen!` (#94, D-025) |
| `output_type.jl` | `price_type`, `number_type` (generated from the types of the fields, D-029) |
| `references/metrics.md` | the pipeline, control variates, variance and intervals, output types, known biases |
| `references/configuration.md` | modes, `to_mode`, seeding |

## Process

- Every metric starts with `set_seed!` and moves its inputs once with `to_mode`.
- Results inferred, also for arrays of payoffs of different types (`price_type`, annotated comprehensions).
- A plan prices as `pricer`: a method that specializes it shares its kernel, and what the plan keeps does not depend on the
  payoffs known at `init` (there are none).
- Antithetic pairs are one sample in `variance`/`confinter` (#76).

## Outputs

Prices and statistics (one per strike for smiles; `CuArray` in `CudaMode`). Checked by `test/metrics/*.jl`,
`test/methods/control_variates.jl`, `test/models/*.jl`.

## Verify (Kaimon)

Setup: `using FinancialMonteCarlo, Test`; `bs = BlackScholesProcess(0.2, Underlying(100.0, 0.0))`,
`mc = MonteCarloConfiguration(10_000, 10)`, `opt = EuropeanOption(1.0, 100.0)`.

| Check | Expect |
|:--|:--|
| `@inferred pricer(bs, ZeroRate(0.01), mc, opt)` | `Float64` |
| `pricer(bs, ZeroRate(0.01), mc, opt) == pricer(bs, ZeroRate(0.01), mc, opt)` | `true` (seeded) |
| `solve(init(mc, bs, und, zr), opt) == pricer(bs, und, zr, mc, opt)` | `true` |
| `typeof(pricer(BlackScholesProcess(0.2f0, Underlying(100f0, 0f0)), ZeroRate(0.01f0), mc, EuropeanOption(1f0, 100f0)))` | `Float32` |
