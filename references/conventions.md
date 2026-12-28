# Conventions

_Coding standards that hold in every stage._ (Layer 3 reference.)

- The type of an argument is written on the argument (`T::Number`, `::AbstractZeroRateCurve`, `S::AbstractMatrix{<:Number}`); a `where` parameter
  only if the body uses it, or to specialize on an argument that is only passed on (the `Function` item below).
- Structs with one type parameter per numeric field (payoffs also a promoted `numtype`); output types from `price_type`; no Float64 literals or buffers
  (one exception: the AS241 coefficients of `normal_quantiles!`, on Float64/Float32 arrays only, D-017)
  (`autodiff.md`).
- One `simulate!` body per model on the hooks of `paths.jl`; Sobol is the only separate body (`models.md`).
- Inner loops as kernels with closed-form adjoints and Mooncake/Enzyme rules; `@muladd` in kernels, Sobol loops, curves
  and device samplers.
- Validation by `check_domain`/`check_dimension`/`check_argument`, never `@assert` (#71); compatibility checks of the
  configuration in `check_configuration`, as dispatch methods.
- Every method carries its execution mode; never a trailing `mode` argument; inputs moved once with `to_mode`.
- Scalar draws through `draw_uniform`/`draw_exponential`/`draw_normal`, never `rand(host_rng(...))`; `foreach` over
  `path_sides`; no LAPACK in differentiated code.
- `get_parameters`/`with_parameters` through the generated `parameter_names`/`parameter_values`, never runtime Symbols;
  parameters travel as a `NamedTuple`, flattened only where an optimizer needs a vector (`parameter_vector`, D-023).
- Results inferred, also for arrays of payoffs of different types.
- A `Function`, `Type` or `Vararg` argument only passed on is a type parameter (`f::F`, `::Type{T}`,
  `args::Vararg{Any, N}`), as is a struct field holding a function (D-021, #104).
- A function with no derivative is marked `@non_differentiable` and named in `src/01_utils/utils/constants.jl` (D-033).
- Reuse before writing: closed forms from FinancialToolbox, never by hand.
- Each type file does its own `export`; a documented name that is not exported goes in the `public` list of `src/FinancialMonteCarlo.jl` (D-032).
- Formatting: JuliaFormatter, `.JuliaFormatter.toml` (margin=1200, long one-line signatures expected).
