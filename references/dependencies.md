# Dependencies

_Why each dependency exists, hard or weak, and its compat floor._ (Layer 3 reference.)

| Package | Hard/weak | Why | Compat |
|:--|:--|:--|:--|
| `Accessors` | hard | `@set` on immutable models and methods (`with_mode`, delta/rho bumps) | 0.1 |
| `Adapt` | hard | `to_mode`, `adapt_structure` of smiles | 3, 4 |
| `ChainRulesCore` | hard | `@non_differentiable` validations (#85), the rrules of `integral`, `with_parameters` (#80), `to_mode` (#108) and `static_nodes` (#109) | 1 |
| `CommonSolve` | hard | the verbs of the plans, `init` and `solve`, shared with SciML so that both can be exported (#94, D-025); its only dependency is PrecompileTools | 0.2 |
| `Distributions`, `StatsFuns` | hard | subordinator laws, quantiles | 0.25; 1, 2 |
| `FinancialToolbox` | hard | `innermost_value`, the value of any type of dual number, in the subordinator draws (#159); also the closed forms of `docs/` and `test/`. Its own deps are ChainRulesCore, Dates, IrrationalConstants, MuladdMacro, SpecialFunctions | 0.8.9 |
| `SpecialFunctions` | hard | `digamma`, `trigamma`, `erfcx` in the derivatives of the subordinator draws (#159); a dependency of StatsFuns already | 2 |
| `MuladdMacro` | hard | `@muladd` in kernels | 0.2.7 |
| `OrderedCollections` | hard | `MarketDataSet`, `Portfolio` in insertion order | 1.6, 2 |
| `Sobol` | hard | `SobolMC` (`sobol_skip!` sets the state in closed form) | 1.0.2 |
| `ArraysOfArrays` | hard | the ragged layout of the surfaces (`VectorOfVectors`, #83, D-016); its own deps are Compat and Statistics | 1.5 |
| `StaticArrays` | hard | `SVector` curve nodes (#79, since 0.9) | 1.5 |
| `LinearAlgebra`, `Random`, `Statistics` | hard | stdlib | 1 |
| `CUDA` | weak | GPU models, device draws | 5, 6 |
| `Reactant` | weak | models and `with_parameters` with traced numbers (D-015, #91) | 0.2.309 |
| `StochasticDiffEq` | weak | `MonteCarloDiffEqModel` (DifferentialEquations 8 has no SDE solvers, #64) | 6, 7 |
| `Distributed` | weak | `MultiProcess` | 1 |
| `DualNumbers` | weak | dual-number methods | 0.6 |
| `EnzymeCore` | weak | inactive draws, kernel rules | 0.8 |
| `Mooncake` | weak | zero-derivative `set_seed!`, kernel rules | 0.5 |
| `VectorizedRNG` | weak | an alternative rng | 0.2 |

Julia floor 1.10 (CI 1.10 and 1).

Upstream workarounds (cite issue and version; recheck on every upstream release, remove when fixed):

| Workaround | Upstream issue | Affected versions | Last checked |
|:--|:--|:--|:--|
| `set_runtime_activity` for positions on Julia 1.10 | Enzyme on 1.10 (#66) | Julia 1.10 | 2026-11-19 |
| `@test_broken` Enzyme in `CudaMode` | JuliaGPU/CUDA.jl#3332, EnzymeAD/Enzyme.jl#3741, #4094 (#68, now #101) | CUDA 6.5.1, Enzyme 0.13.221 | 2026-11-19 |
| Mooncake rules for the device draws, European payoffs over scalars on the device (D-018) | Mooncake rejects ScopedValues (CURAND), pointer bitcasts (kernel launch) and closures in device broadcasts (#68) | Mooncake 0.5.74, CUDA 6.6.0 | 2026-12-07 |
| `test/reactant` compares the flattened parameters outside the trace | EnzymeAD/Reactant.jl#3857 (`vcat(::TracedRArray, ::TracedRNumber)`) | Reactant 0.2.309 | 2026-11-29 |
| benchmarks without splats (`promote`/`convert` instead of `oftype` is needed below Zygote 0.7.20 only) | FluxML/Zygote.jl#1751 fixed in 0.7.20; #1752, #1753, #1754 in 0.7.19 | Zygote 0.7.25 | 2026-12-28 |
