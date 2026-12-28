# Extensions

_What each weak dependency adds and the rules for extensions._ (Layer 3 reference.)

- One extension per weak dependency, plus `FinancialMonteCarloCUDAMooncakeExt` for the pair CUDA and Mooncake (the
  rules of the device draws, #68): CUDA (GPU models, `ext/FinancialMonteCarloCUDAExt/`), StochasticDiffEq (price
  directly from an SDE), DualNumbers, EnzymeCore, Mooncake, VectorizedRNG, Distributed. TaylorSeries needs no extension.
- Code there only exists when the user has loaded the corresponding package. An extension can only add methods, so
  types and functions it needs must be defined in `src/` (`CudaMode`, `MultiProcess`, `MonteCarloDiffEqModel`,
  `HostAdaptor`, `default_nbatches`, `run_on_batches`, `array_type`, `mode_adaptor`, `seed_device!`), and it imports the
  unexported names of the package explicitly.
- The CUDA extension changes behaviour only through the mode (`array_type`, `mode_adaptor`, `seed_device!`) and the array
  type (`CuArray`/`CuMatrix` methods), never through the configuration type. It holds `device_draw` (Gamma,
  InverseGaussian) and `device_draws_and_partials!` (the same draws with their partials in the parameters of the law, from `draw_partials` of the host, D-034),
  the jump kernel, `draw_normals!`, the European and binary payoffs over scalars (D-018), the `Union` of Asian payoffs. CUDA is not a test dependency, so
  nothing runs that extension on CI (`test/cuda/`, locally).
- Mooncake and EnzymeCore: the constants for differentiation, in a loop over `CONSTANTS` (D-033), and the rules of the kernels: `rrule!!`/`frule!!`,
  `augmented_primal`/`reverse` (`autodiff.md`).
- Distributed: `MultiProcess` batches (`run_on_batches` with `pmap`).
- StochasticDiffEq: `MonteCarloDiffEqModel`. The trigger was DifferentialEquations until 8 (#64), which keeps only the
  ODE solvers (SciMLBase + OrdinaryDiffEq): SOSRI is in StochasticDiffEq, which DifferentialEquations 7 loads too.
  The ensemble is solved with `rng = host_rng(mcBaseData)` on SciMLBase 3 (one seed per trajectory drawn before the
  threads: reproducible after `set_seed!`, independent of the thread count, #98); on SciMLBase 2 (StochasticDiffEq 6)
  unseeded. Jump sizes in user code draw from `get_rng(integrator)`, never from a generator shared by the threads.
