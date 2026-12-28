# Extensions

One extension per weak dependency, plus one for the pair CUDA and Mooncake; the package loads and works without any of
them.

## Inputs

| Load | Why |
|:--|:--|
| `FinancialMonteCarloCUDAExt/FinancialMonteCarloCUDAExt.jl` | `array_type`, `mode_adaptor`, `seed_device!` for `CudaMode`; `draw_normals!`, `device_draw` and `device_draws_and_partials!` (Gamma, InverseGaussian; the partials are `draw_partials` of the host, D-034), the jump kernel, European payoffs over scalars (D-018), Asian `Union` |
| `FinancialMonteCarloCUDAMooncakeExt.jl` | Mooncake rules of the device draws (#68): normals with no derivative, gamma and inverse Gaussian increments with the partials of a draw at a fixed probability (D-034); of the device `add_jump_sizes!` (Kou, Merton) and `lnm_step!` (lognormal mixture), #100, D-020 |
| `FinancialMonteCarloReactantExt.jl` | the validations skip traced conditions, `parameter_at` reads a traced vector (D-015, #91); tests in `test/reactant/` |
| `FinancialMonteCarloMooncakeExt.jl` | zero derivative for the constants of `src/01_utils/utils/constants.jl` (D-033) and for `path_range`; no tangent for an `AbstractPlanStructure` (#94); `rrule!!`/`frule!!` of the kernels, of the Sobol points (`next_sobol_point!`, #97) and of the subordinator draws (D-034) |
| `FinancialMonteCarloEnzymeCoreExt.jl` | inactive constants of `src/01_utils/utils/constants.jl` (D-033), `path_range`, plan structures (#94); `augmented_primal`/`reverse` of the kernels; those of the subordinator draws, with `forward` too (D-034) |
| `FinancialMonteCarloDualNumbersExt.jl` | dual-number methods |
| `FinancialMonteCarloStochasticDiffEqExt.jl` | simulation of `MonteCarloDiffEqModel` (SOSRI, `EnsembleThreads`) |
| `FinancialMonteCarloDistributedExt.jl` | `MultiProcess`: `run_on_batches` with `pmap` |
| `FinancialMonteCarloVectorizedRNGExt.jl` | VectorizedRNG generators |
| `references/extensions.md` | what lives in `src/` for the extensions, the CUDA rules |
| `references/autodiff.md` | the kernels and their rules, Enzyme and Mooncake constraints, GPU AD (#68) |
| `references/dependencies.md` | compat, upstream workarounds |

## Process

- An extension only adds methods; types and functions it needs are defined in `src/`, and it imports unexported names
  explicitly.
- CUDA changes behaviour only through the mode and the array type, never the configuration type; run `test/cuda/`
  locally (CI has no GPU).
- A constant for differentiation goes in the list of `src/01_utils/utils/constants.jl`, not in an extension.
- A sampler whose choices depend on the parameters of its law is never differentiated (D-034): its draws get a rule in every extension.
- A new kernel's rules are added to both the Mooncake and the EnzymeCore extensions.
- On the device, a broadcast that Mooncake differentiates takes arrays and scalars only, not a closure capturing a struct
  (D-018); a new device draw gets its rule in `FinancialMonteCarloCUDAMooncakeExt.jl`.

## Outputs

`Base.get_extension(FinancialMonteCarlo, :FinancialMonteCarlo<Dep>Ext) !== nothing` after `using <Dep>`. Checked by
`test/ad/mooncake.jl`, `test/ad/enzyme.jl`, `test/ad/dual_numbers.jl`, `test/models/diffeq.jl`,
`test/methods/multiprocess.jl`, `test/cuda/` (local).

## Verify (Kaimon)

| Check | Expect |
|:--|:--|
| `run_tests()` with the AD group | pass (Mooncake's first rule build ~2 min, Enzyme ~2.5 min) |
