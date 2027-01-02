# Stage 02: models and simulation

Engines and financial models, the shared simulation hooks, Sobol bodies, jumps, and the AD kernels with their adjoints.

## Inputs

| Load | Why |
|:--|:--|
| `models.jl` | includes `models/models.jl` |
| `models/models.jl` | the aggregator: the order of the files below |
| `models/base_models.jl` | the hierarchy: `BaseProcess`, `SingleNameProcess`, `LevyProcess`, `FiniteActivityProcess`, `InfiniteActivityProcess`, `MultivariateProcess`, `AbstractMonteCarloEngine`, `component_count`, the property `scales_with_forward`, `simulate` |
| `models/paths.jl` | the hooks (`step_drifts`, `path_sides`, `draw_buffer`, `draw_normals!` (`Float32` by blocks of `Float64` normals, D-037), `draw_subordinator!`, `draw_subordinator`, the hook `device_draws_and_partials!` of the CUDA extension, scalar draws), the kernels `bm_step!`, `exp_paths!` (on the host with the branch-free `exp` of FinancialToolbox, D-036), `affine_carry!`, `add_carry!`, `carry_factors`; the Sobol path loop (`sobol_skip!`, `next_sobol_point!`, `sobol_paths!`) and its inverse normal `normal_quantiles!` (AS241, D-017) |
| `models/brownian_motion.jl` | `BrownianMotion`, its drift a `Rate` (a number or a curve), and its Sobol body |
| `models/geometric_brownian_motion.jl` | `GeometricBrownianMotion` |
| `models/black_scholes.jl`, `models/bachelier.jl` | Black–Scholes; Bachelier (Brownian motion times the carry factors) |
| `models/heston.jl` | Heston: `heston_step!`, `heston_log_step`, `heston_variance_step`, `variance_floor`; its Sobol body |
| `models/log_normal_mixture.jl` | `LogNormalMixture` (tuples `η`, `λ`), `lnm_local_variance`, `lnm_step!` |
| `models/fa_levy.jl`, `models/kou.jl`, `models/merton.jl` | finite-activity Lévy: one `simulate!`, `JumpList`, `JumpUniforms`, `record_jumps`, `add_jump_sizes!`; Kou and Merton supply `jump_quantile` (the size at a uniform, every sampling) and `compute_drift` |
| `models/subordinated_brownian_motion.jl` | `SubordinatedBrownianMotion` (fields `σ, μ, θ, subordinator`) and its Sobol body; `subordinator_type(law)`, the number type of the draws (also VibratoMonteCarlo's) |
| `models/subordinator_partials.jl` | the derivatives of the subordinator draws in the parameters of their law, at a fixed probability (D-034): `draw_partials`, `draw_second_partials`, `standard_gamma_derivatives`, `DifferentiatedLaw` for dual numbers, `differentiable_law`, `smooth_sampler`, the host draws `draw!`/`draw` |
| `models/ia_levy.jl`, `models/variance_gamma.jl`, `models/normal_inverse_gaussian.jl` | infinite-activity Lévy: one `simulate!`; VG and NIG supply `compute_drift`, `compute_subordinator_law` in two forms |
| `models/diff_eq_monte_carlo.jl` | `MonteCarloDiffEqModel` (the StochasticDiffEq extension simulates it) |
| `models/shifted_process.jl` | `ShiftedProcess(model, α)`, `add_shift!` |
| `models/adjoints.jl` | closed-form adjoints `*_adjoint!` of the kernels, used by the Mooncake and Enzyme rules |
| `models/multivariate_black_scholes.jl` | `MultivariateBlackScholesProcess` (tuples `σ`, `ρ`), `correlation_matrix`, `check_correlation`, `step_factors`, `correlated_step!` on `bm_step!`, its Sobol body |
| `references/models.md` | hierarchy, hooks, Sobol, jumps, parameters, adding a model |
| `references/autodiff.md` | kernels with rules, Enzyme draws, Mooncake seeding |
| `references/conventions.md` | before adding a model |

## Process

- One `simulate!` body per model (antithetic, curves, CPU, GPU) on the hooks; Sobol the only separate body, through the
  `on_sobol_paths` function barrier; never `Sobol.skip`; Sobol normals through `normal_quantiles!`, one quantile through `normal_quantile`, not `norminvcdf` (endless for some `BigFloat`, #185).
- A new model: its family (`LevyProcess` is a promise, D-027) and `scales_with_forward`, a line in `test/models/families.jl`; kernel, adjoint in `models/adjoints.jl`, `rrule!!`/`frule!!` (Mooncake) and
  `augmented_primal`/`reverse` (EnzymeCore), AD tests against ForwardDiff to 1e-10, a card in `docs/src/manual/models.md`, `get_parameters`
  consistency.
- A draw whose sampler chooses or rejects with a probability that depends on the parameters is differentiated at a fixed probability, never through the sampler (D-034).
- Scalar draws through `draw_uniform`/`draw_exponential`/`draw_normal`; `foreach` over `path_sides`.

## Outputs

`simulate` returns the `Nsim × (Nstep+1)` path matrix on the device of the mode. Checked by `test/models/*.jl`,
`test/methods/sobol.jl`, `test/ad/*.jl`, `test/cuda/` (local).

## Verify (Kaimon)

Setup: `using FinancialMonteCarlo, Test`; `bs = BlackScholesProcess(0.2)`, `und = Underlying(100.0, 0.0)`,
`mc = MonteCarloConfiguration(1000, 10)`.

| Check | Expect |
|:--|:--|
| `size(simulate(bs, und, ZeroRate(0.01), mc, 1.0))` | `(1000, 11)` |
| `@inferred simulate(bs, und, ZeroRate(0.01), mc, 1.0)` | `Matrix{Float64}` |
| `eltype(simulate(BlackScholesProcess(0.2f0), Underlying(100f0, 0f0), ZeroRate(0.01f0), mc, 1f0))` | `Float32` |
