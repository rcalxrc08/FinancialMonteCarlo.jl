# Automatic differentiation

_The conventions every new struct and kernel follows, the rules, each back-end's constraints._ (Layer 3 reference.)
AD (ForwardDiff, ReverseDiff, Mooncake, Enzyme, DualNumbers, TaylorSeries, HyperDualNumbers) is a first-class concern.

## Structs and types

- Structs have one type parameter per numeric field and nothing else: no promoted `numtype` in a model or an engine, no
  parameter in their supertype (D-029, #147). `number_type` reads the number type from the types of the fields. One
  parameter shared by all the fields would be shorter, and makes a derivative in one parameter 5-37% slower: the others
  become dual numbers too. Payoffs still carry `numtype` (#146).
- Output element types from `price_type` (`metrics.md`). No Float64 literals or types in package code (`0.5 * x`,
  `max.(x, 0.0)`, `d = 0.0` promote Float32 inputs to Float64): use integers, `zero(x)`, `one(x)`, `x / 2`.
  `test/metrics/statistics.jl` checks that Float32 inputs give Float32 prices.
- Validation and non-differentiable bookkeeping are named functions marked `ChainRulesCore.@non_differentiable`, called
  directly with the raw inputs, one per constructor (`check_heston`, `check_curve`, the `check_<Option>` the
  `@option_type` macro generates, `zero_of_types` for the `numtype` of the payoffs, `call_put_sign`; `checks.jl`, #85): never an
  `@ignore_derivatives` block, whose closure Zygote traces (D-013).
- The mark is for Zygote only. The same functions are in `CONSTANTS` (`src/01_utils/utils/constants.jl`, D-033), from which the Enzyme and Mooncake
  extensions define their rules; what a back-end leaves out is in `NOT_CHAINRULES`, `NOT_ENZYME` or `NOT_MOONCAKE`, with the reason. A function belongs there only if
  its result has no derivative in any argument for any number type. `test/ad/constants.jl` fails when a marked function is not listed.
- Early exercise: `exercise_times` is such a constant, so the derivative is that of the discounted payout at fixed exercise times.

## Kernels with rules (the AD performance of the package)

- The inner loops of the models are functions of their own, `bm_step!`, `exp_paths!`, `affine_carry!`, `add_carry!`
  (`paths.jl`), `heston_step!` (with the scalar `heston_log_step`/`heston_variance_step`), `lnm_step!`,
  `add_jump_sizes!` (`fa_levy.jl`), and their adjoints in closed form on whole arrays are in `adjoints.jl`
  (`*_adjoint!`: accumulate into the shadows of the array inputs, `nothing` for a constant one, reset the adjoint of what
  the kernel overwrote, return the scalar derivatives).
- The Mooncake extension gives each a `rrule!!` (saving and restoring what it overwrites, as Mooncake's own in-place
  rules) and a `frule!!`; the EnzymeCore extension an `augmented_primal`/`reverse` (tape: the values the adjoint reads,
  copied when `overwritten(config)` says so; Enzyme's forward mode differentiates the kernels themselves, except `exp_paths!`,
  which has a forward rule: no backend differentiates the approximation of its `exp`, D-036). The rules are
  for arrays of `Float16/32/64` only; dual numbers and the GPU go through the generic broadcasts. Without them Mooncake
  records every element of every broadcast and Enzyme caches every overwritten value: Mooncake reverse on Heston and the
  lognormal mixture was 3-7 times the price.
- The jumps of Kou and Merton are drawn first as uniforms (`record_jumps`, a `JumpRecord` of grid points and uniforms,
  inactive / zero derivative), their sizes computed after (`jump_quantile(model, u)`, with every sampling, D-019), and
  added by `add_jump_sizes!`: no loop of random length per path under AD.
- The draws of a subordinator (#159, D-034): `draw_subordinator!` and `draw_subordinator` (Sobol) never differentiate the sampler. Dual numbers: the law at its values
  (`innermost_value` of FinancialToolbox) draws, then `x + ∂₁ δ₁ + ∂₂ δ₂` with `δ = p - value(p)`, and the second order terms when the products of the `δ` are not zero; the third order
  throws. Mooncake and Enzyme: a rule of each function, forward and reverse, with `draw_partials`. The laws whose derivative is not known (`smooth_sampler`) throw with dual numbers and in forward mode, and give
  `NaN` in reverse mode, where a law of constants looks the same (`unknown_derivative`).
- Accuracy of `draw_partials` against BigFloat (derivatives of the distribution function by differences with 45 digits), on 60 draws and 11 points of the tails for each shape: gamma, `∂z/∂α` within 6.2e-14 for α from 1e-4 to
  1e3, 1.6e-13 at 1e4, 3.6e-13 at 1e5; Float32 within 5.9e-8 everywhere. Inverse Gaussian, λ/μ from 1e-4 to 1e6: `∂x/∂μ` within 9e-16; `∂x/∂λ` crosses zero near the median, where its two terms cancel, and is
  within 7e-16 of `x/λ`, 7e-12 in relative error at worst (λ/μ = 1e6); Float32, computed in Float64, 5.7e-8.
- No registered package has the derivative in the shape in a usable form (2026-12-28): SpecialFunctions marks it `@not_implemented` (JuliaMath/SpecialFunctions.jl#317, #531), IncGammaBeta allows only SpecialFunctions 0.8, and the
  `gamma_inc_partials` of Mooncake's extension is internal, throws, and needs up to sqrt(α) terms.
- A new model gets the same treatment: its step as a kernel, the adjoint in `adjoints.jl`, the two rules, and a case in
  `test/ad/mooncake.jl` and `test/ad/enzyme.jl` (reverse and forward against ForwardDiff to 1e-10).
- Kernels use `@muladd` (MuladdMacro), and so do the Sobol loops (Heston's calls the scalar
  `heston_log_step`/`heston_variance_step` of its kernel), the curves and the device samplers of the CUDA extension
  (#78); a rule that recomputes a primal value (Heston's floor test) must call the same scalar function as the kernel.

## Mooncake

Works with any RNG: `FinancialMonteCarloMooncakeExt` makes `set_seed!` a zero-derivative primitive, because seeding the
default `MersenneTwister` ends in a foreigncall into libdSFMT. With `SobolMC` the point of a path is drawn by
`next_sobol_point!` (`Sobol.next!` and the normals of `normal_quantiles!`), a primitive with a zero tangent: `next!`
bitcasts the integers of the sequence to floats, which Mooncake refuses on a differentiable vector (#97); the pullback
restores the point, its normals buffer and the state of the sequence. `sobol_skip!` is zero-derivative. Mooncake's
first rule build is slow (~2 min in `test/ad/mooncake.jl`).

## Enzyme (forward and reverse)

- `FinancialMonteCarloEnzymeCoreExt` (weak dependency EnzymeCore, loaded by Enzyme) marks `set_seed!` and the scalar
  draws `draw_uniform`/`draw_exponential`/`draw_normal` (`paths.jl`) inactive, since Enzyme fails on the scalar draws of
  the `MersenneTwister`: draw scalars through them, never `rand(host_rng(...))`.
- With `set_runtime_activity` an array constant only at run time comes to a rule as `Duplicated` with itself as its shadow: `shadow(config, x)` gives `nothing` for it. Until 0.13.1 the reverse rules
  added their adjoint to it, that is to the data of the caller (2026-12-28). In `heston_step!` one output without a shadow has a zero adjoint, the other one still flows.
- Loop over `path_sides` with `foreach` (a `for` over the tuple gives an `EnzymeNoTypeError`), and keep LAPACK out of the
  differentiated code (`solve_3x3`).
- Variance Gamma works since #159: the rule of the draws keeps Enzyme out of the gamma sampler, whose scalar exponentials it does not analyse on the `MersenneTwister`.
- `SobolMC` on a `MersenneTwister` needs `set_runtime_activity` for every model, Black-Scholes included (`EnzymeRuntimeActivityError`, Enzyme 0.13, 2026-12-28); on `Xoshiro` it does not. On Julia 1.10 the models on a
  subordinator need it with any sampling on that generator, when the configuration is captured by the function.
- Laws of a user's `SubordinatedBrownianMotion`: in the parameters of `LogNormal` the reverse mode is wrong without an error (`rand!` goes through `randn!`; seen on Enzyme 0.13, 2026-12-28; the forward mode and `SobolMC` are right).
- On Julia 1.10 a position built inside the differentiated function needs `Enzyme.set_runtime_activity(Reverse)` (its
  constant integer weights sit next to active payoffs); Julia 1.11 and later do not (#66 drops the 1.10 workarounds).
- Curve underlyings (#79, fixed in 0.9): with `Vector` nodes a model built from active parameters on an underlying on a curve
  needed `set_runtime_activity` (Enzyme 0.13.221); with `SVector` nodes it does not (tested in `test/ad/enzyme.jl`, also
  a `ShiftedProcess` of a mixture through `with_parameters`). `EnzymeRules.inactive_type(::Type{<:RateCurve})` was rejected:
  it fixed only the one-level case and would zero the curve sensitivities. A closure annotated `Const` that captures
  constant heap data (FinancialCalibrator's loss cache) still makes Enzyme ask for runtime activity on any underlying:
  pass such data as `Const` arguments.
- Allocation tests measure inside a function (`f(x) = @allocated g(x)`): at the top level Julia 1.10 counts the boxing
  of the result.

## Zygote scope (user, 2026-11-19)

- The simulations are not meant for Zygote, but the structs are: model constructors, `with_parameters`,
  `RateCurve`/`ImpliedCurve`, `integral`, the underlyings. FinancialCalibrator differentiates its `vol_errors` through them
  with Zygote (#80, reopened).
- Four `ChainRulesCore.rrule`s of single functions: `integral(::NodeCurve, ::Number)` (closed-form partials in
  `integral_partials`, `curves.jl`: trapezoid weights, `value_at`, the times; 483 → 4 μs on the DAX curve; static vectors for an `ImpliedCurve`) and
  `with_parameters` (`io_utils.jl`: the tangent of the returned model read back in `get_parameters` order by the
  generated `parameter_tangent_values`, `LogNormalMixture` and `ShiftedProcess` methods; the rule is on the vector
  method, the one optimizers call, the `NamedTuple` method has none; the underlying's tangent passed
  through; 0.56-0.67 ms → 11-19 μs), `to_mode` on the host modes (`mc_mode.jl`: the identity, so its pullback is the
  identity on the input; without it Zygote traced `Adapt.adapt` and could not infer the pullback of a `pricer` that calls
  it; 5.6-7.0 → 2.5-3.2 μs for a smile, #108; the device modes opt out with `@opt_out`, since a method returning
  `nothing` is a rule to Zygote, which failed on it in 0.11.1, #114) and `static_nodes` (`curves.jl`, a `Vector`
  to the `SVector` nodes of a curve: the identity on the values, #109). All tested by ChainRulesTestUtils' `test_rrule`
  in `test/ad/chain_rules.jl` (the integral not on a node, where it has a kink); Mooncake and Enzyme differentiate a
  curve built from vectors inside the function to ForwardDiff to 1e-10 (`test/ad/mooncake.jl`, `test/ad/enzyme.jl`).
  #80 closed 2026-12-09: the pieces it measured are within 1-2× of ForwardDiff.
- A fifth rule (#168, 2026-12-31), `smile_prices` in `plan.jl`: a surface on the plan of a method. Zygote traced the loop over the maturities, and each smile taken out of the surface cost a cotangent of the size of the
  surface, added to the others, although nobody asks for the derivative in the strikes. The rule takes the pullback of each maturity from the backend (`rrule_via_ad`) and adds the cotangents once. Tested by
  `test/ad/zygote.jl`, on the method with a plan of its own of `test/plan_method.jl`. Only for a backend that reads ChainRules with a configuration; Mooncake and Enzyme do not.
- #85: every `@ignore_derivatives` block costs ~11 μs under Zygote 0.7.18 (its closure, Zygote#1753), ~2.5 μs under
  0.7.19, against nothing measurable for a `@non_differentiable` function. All 111 blocks replaced (2026-11-23, Zygote
  0.7.19, i7-8550U, gradient, BenchmarkTools minimum, master against the branch in interleaved processes, two rounds):
  HestonProcess and EuropeanOption built in the function 79-134 → 25-26 μs, KouProcess 29-30 → 20.5 μs,
  `with_parameters` on a LogNormalMixture 23-25 → 8.2-8.6 μs, the payout of a European option 62-69 → 6.8-7.0 μs,
  broadcast over 1000 values 5.7 ms → 32-37 μs (the `zero_typed` closure ran per element); ForwardDiff unchanged
  within noise (1.3-2.4 μs). Benchmark group: `constructors`.
- Zygote traps: up to 0.7.19 the pullback of `oftype` was not inferred (FluxML/Zygote.jl#1751, fixed in 0.7.20: with an older one use
  `promote`/`convert`). Fixed in Zygote 0.7.19 (2026-11-22): `gradient`/`pullback` compiled for `f::Function` (#1752),
  `Core._typeof_captured_variable` of every closure capture traced in reverse mode (#1753), the `Vector{Any}` stacks of
  branch-only code (#1736, #1754: a ternary on a flag 18-21 → 2.8-2.9 μs). Benchmark Zygote with interpolated non-constant arguments
  and no `$(args)...` splat.

## TaylorSeries

Needs no extension: its `isless` makes the `max`/`min` of Base work, and payoffs take the zero of the paths (#53).

## GPU

In `CudaMode` (#68, #100; open: #101 Enzyme) ForwardDiff works for every model, and Mooncake reverse (CUDA 6.6.0, Mooncake 0.5.74)
for every model of `test/cuda/test_ad_cuda.jl`: Black-Scholes, Bachelier, Heston, normal inverse Gaussian and variance
gamma (2026-12-07, equal to ForwardDiff to 1e-13), Kou, Merton and the lognormal mixture (2026-12-09, #100, D-020). It needs
two things on the device. First, rules for the draws (`ext/FinancialMonteCarloCUDAMooncakeExt.jl`), because Mooncake
cannot differentiate CURAND (a ScopedValue) or a kernel launch (a pointer bitcast). The normals carry no derivative. The
gamma and inverse Gaussian increments carry the derivative of a draw at a fixed probability in the two parameters of the law (`draw_partials`, the function of the host, in
`device_draws_and_partials!`, D-034). Second, broadcasts over arrays and scalars only:
Mooncake does not thread a closure that captures a struct, so the device European payoffs pass the strike and the flag
as arguments (D-018). Kou and Merton take their jumps as on the host (record_jumps, jump_sizes on the host, then the device
`add_jump_sizes!` with a rule, linear in X and in the sizes), and the device step of the lognormal mixture broadcasts its
volatilities and log weights as scalars with a rule from the closed-form partials of the host (D-020). Enzyme forward/reverse are `@test_broken` in `test/cuda/test_ad_cuda.jl`, Mooncake forward crashes and
is skipped. Enzyme forward one direction at a time runs on
CUDA < 6.5 but returns wrong derivatives and primal (a host-to-device `copyto!` loses its shadow, JuliaGPU/CUDA.jl#3332);
CUDA ≥ 6.4.2 needed LLVM.jl 10, which Enzyme did not allow (EnzymeAD/Enzyme.jl#3741; lifted in Enzyme 0.13.221, then
CUDA 6.5.1 asserts, EnzymeAD/Enzyme.jl#4094).
A surface goes to the device first for Mooncake, `to_mode(surface, CudaMode())`: with its strikes on the host `pricer` throws (#135).
