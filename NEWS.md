# News

Release notes of FinancialMonteCarlo.jl (sections: Breaking changes, New features, Performance, Bug fixes). Older
releases: the GitHub releases page.

## 0.12.2 (2026-12-23)

### New features

- Pricing plans (#94): `plan = init(method, model, underlying, zero_rate)`, `solve(plan, payoffs)`,
  `with_model(plan, model)`, `with_market(plan, underlying, zero_rate)`. `init` and `solve` are the functions of
  CommonSolve.jl (a new dependency). `solve` gives the prices of `pricer`, which is unchanged. The Monte Carlo methods keep
  nothing in their plans yet; a package with its own methods says what to keep with `FinancialMonteCarlo.plan_structure`,
  `plan_values`, `plan_price` and `widen!`.

## 0.12.1 (2026-12-22)

### New features

- `MultivariateBlackScholesProcess(ρ, models...)`: correlated Black-Scholes, the first multivariate model whose paths are
  paths (#86). Every payoff can be priced on it, path-dependent and early exercise ones included, on a component or on a
  basket, with every sampling, rate and dividend curves, the parallel modes and every AD back-end.

### Bug fixes

- `GaussianCopulaNVariateLogProcess` left the first column of the correlated paths at 0 instead of the spot: a barrier or
  an Asian payoff on them was wrong for this reason too.
- In `CudaMode` a payoff on a component of a multivariate model was a `MethodError`.

### Documentation

- The Gaussian copulas are models of one date, not of the paths (#23): what they guarantee and what they do not, with
  measurements, is in the bestiary.

## 0.12.0 (2026-12-17)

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
