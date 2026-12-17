# Stage 04: parameters and contract algebra

`get_parameters`/`set_parameters!`, display, positions, market data sets and portfolios.

## Inputs

| Load | Why |
|:--|:--|
| `io_utils.jl` | `get_parameters` (a `NamedTuple`), `set_parameters!` (NamedTuple or vector) and its `rrule` (`parameter_tangent`), `parameter_fields`, `parameter_vector` (the flattening helper), `display`/`print` |
| `operations.jl` | the aggregator of the files below |
| `operations/models.jl` | `MarketDataSet`, `UnderlyingKey`, `underlying_key`, `underlying_names`, `number_type` |
| `operations/options.jl` | `Position`, `PositionTerm`, `combine`, `is_null_weight`, `maturity`, `payoff` of a position |
| `operations/portfolios.jl` | `Portfolio`, `positions_on` |
| `references/portfolios.md` | positions, portfolios, market data sets |
| `references/models.md` | `get_parameters`/`set_parameters!` rules ("Parameters") |
| `references/autodiff.md` | the Zygote rule of `set_parameters!`, Enzyme and positions |

## Process

- Parameters through the generated `parameter_names`/`parameter_values`, their number from `parameter_count(T)`; never
  a runtime Symbol.
- `get_parameters` is a `NamedTuple` (D-023); only optimizers flatten it, through `parameter_vector`.
- A model with non-scalar parameters (LogNormalMixture, ShiftedProcess) needs its own vector `set_parameters!` and
  `parameter_tangent` methods; ShiftedProcess also its own `get_parameters` and NamedTuple `set_parameters!` (flat merge).
- Weights that are exactly zero drop their leg (never for dual numbers).

## Outputs

Parameter NamedTuples and vectors, rebuilt models, positions and portfolios priced by stage 05. Checked by `test/models/parameters.jl`,
`test/ad/chain_rules.jl`, `test/portfolio/*.jl`.

## Verify (Kaimon)

Setup: `using FinancialMonteCarlo`; `bs = BlackScholesProcess(0.2)`.

| Check | Expect |
|:--|:--|
| `FinancialMonteCarlo.get_parameters(bs)` | `(σ = 0.2,)`, `@allocated` 0 |
| `FinancialMonteCarlo.parameter_vector(FinancialMonteCarlo.get_parameters(bs))` | `[0.2]` |
| `FinancialMonteCarlo.set_parameters!(bs, (σ = 0.3,))` | `BlackScholesProcess(0.3)`, inferred |
| `FinancialMonteCarlo.get_parameters(ShiftedProcess(bs, 0.1))` | `(σ = 0.2, α = 0.1)` |
