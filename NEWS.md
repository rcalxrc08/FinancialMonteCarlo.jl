# News

Release notes of FinancialMonteCarlo.jl (sections: Breaking changes, New features, Performance, Bug fixes). Older
releases: the GitHub releases page.

## 0.12.0 (unreleased)

### Breaking changes

- `get_parameters(x)` returns a `NamedTuple` named and ordered as the fields, `(σ = 0.2,)` for a `BlackScholesProcess`,
  instead of a flat `Vector` (#117, D-023). A tuple field stays a tuple (`(η = (0.2, 0.3), λ = (0.4,))` for a
  `LogNormalMixture`); a `ShiftedProcess` gives the flat merge of its model's parameters and `α`. Code that indexed the
  vector or handed it to an optimizer calls `FinancialMonteCarlo.parameter_vector(get_parameters(x))`.

### New features

- `set_parameters!(model, params::NamedTuple)`: rebuild a model by name; parameters not named keep their values.
  `set_parameters!(model, ::AbstractVector)` stays, with its reverse rule.
- `FinancialMonteCarlo.parameter_vector(params)`: the parameters flattened into one vector of their promoted type, in
  order (the start of an optimizer).

### Performance

- `get_parameters` allocates nothing (was 2-8 allocations); the NamedTuple round trip `set_parameters!(m,
  get_parameters(m))` allocates nothing for every model (was up to 9 allocations for a shifted mixture).
