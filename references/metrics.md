# Stage 05: metrics

_The pricing pipeline, control variates, variance and intervals, output types._ (Layer 3 reference.)

## Core pipeline (`metrics/pricer.jl`)

Every metric reduces to: `pricer(process, zeroCurve, mcConfig, payoff)` → `set_seed!` → `simulate(process, zeroCurve,
mcConfig, maturity(payoff))` returns an `Nsim × (Nstep+1)` path matrix → `payoff(S, payoff, zeroCurve, mcConfig, T)`
returns discounted per-path payoffs → `mean`. `pricer` is overloaded for: a single payoff, an array of payoffs, a
`Position`, an `AbstractSmile`, a vectorial process with `Array{Position}`, and a `MarketDataSet` with a `Portfolio`.
`delta`, `rho`, `variance`, `confinter`, `distribution` build on top (delta/rho are bump-and-reprice using
`Accessors.@set` on the immutable model structs). Their bumps are in `metrics/bump.jl` (#134): both prices in the float type of the
price, the bumped input converted with a zero bump, `1e-7` by default in `Float64` and `sqrt(eps)` of the scale elsewhere. At
S0 = 100 in `Float32` the bump of the spot is 0.035: the rounding of a mean is ~1e-6, 3e-5 on the delta, and the error of the forward difference is
Γ h / 2, 3e-4. With `cbrt(eps)`, 0.49, it was 5e-3.

## Pricing plans (`plan.jl`, #94, D-025)

`init(method, model, und, zero_rate)` returns a `PricingPlan`, `solve(plan, payoffs)` prices with it, `with_model` and
`with_market` return a plan on other inputs. Two layers besides the inputs: the `structure`, a constant for
differentiation kept by both (grids, FFT plans, sizes per maturity), and the `values`, a function of the parameters of the
model, recomputed by `with_model`. The methods of this package have neither: `solve` is `pricer`.

What the Monte Carlo methods could keep, measured (10,000 paths, 50 steps, one thread of a cloud container, 2026-12-22):
Black-Scholes prices in 3.4 ms, of which the normals 0.8 and the payoff of a European option 0.005; Heston 5.9 ms and
variance gamma 17.8, normals 0.8 in both. Keeping the normals (4 MB) saves 5-25% of a price on new parameters; keeping
the paths makes one more European payoff on the same model 600 times cheaper, which the array of payoffs already does.

## Control variates (`pricer_cv.jl`)

`ControlVariates(variate, pilot, sampling; price)` takes the exact discounted price of the control (`control_price`: the
given one, the forward's closed form, else the pilot mean, which cancels most of the reduction, #75); the pilot only
estimates the coefficient `c`. `control_variate_setup` runs the pilot (once, outside the batches) and returns `c`,
`E[V]` and the main configuration (the inner sampling); `control_variate_values` simulates the main run once and returns
the per-path values `Y = X + c (V - E[V])`, the payoff and the control each with its concrete type (#88, D-022). The
price is `mean(Y)` (equal to the former `mean(X) + c (mean(V) - E[V])` up to rounding); `payoff_moments` and the
batched `mean_and_variance` take the moments of `Y`, so `variance`/`confinter` report the reduced variance;
`paths_per_draw(::ControlVariates)` is that of the inner sampling.

## Variance and intervals (`variance.jl`, `confinterval.jl`)

The moments are those of the independent samples (`independent_samples`, `sample_count`): the paths, or with
`AntitheticMC` the averages of the pairs, path i and i + Nsim/2 (#76: the pairs are correlated, positively for an even
payoff, where treating them as independent gave intervals 30% too narrow). `variance` is per path (`per_path_variance`:
the sample variance of the samples times `paths_per_draw`), so `variance / Nsim` is the variance of the price in every
sampling; `confinter` uses `sample_count - 1` degrees of freedom; the batches pool the moments of their samples (each
batch holds whole pairs, `batch_sizes`). With `SobolMC` neither is an error estimate (docstrings).

## Output types (`output_type.jl`)

Output element types come from `price_type(inputs...)`, a number type (`typeof(zero(T1) + zero(T2) + …)` over the
inputs' `number_type`s), used to allocate path/price arrays of the right (possibly Dual) type: never hardcode `Float64`
buffers. It works on types only (no array traversal, so GPU arrays and ReverseDiff tapes are untouched);
`AbstractPayoff{T}` carries its type; for a model, an engine, an underlying, a rate and a curve one generated method promotes the
number types of the fields (D-029), with a method per leaf: numbers, arrays of numbers, `Distribution` (`Int8`, not
counted), `MonteCarloDiffEqModel` (`Float64`). There is no catch-all, so a field of an unknown type is a `MethodError`. `get_matrix_type(mcConfig, process, T)` takes that type.

Results must be inferred also for an array of payoffs of different types (abstract element type): take the element type
from `price_type` and annotate the comprehension (`pricer`, `payoff_moments`).

## Known biases

- #82: arrays of payoffs and positions price a maturity off the time grid at the nearest node (5-7% error).
- #74: pathwise (AD) Greeks of barrier options are biased (`@test_broken` in `test/models/barrier_closed_form.jl`).
- #55: Heston Monte Carlo is biased by ~10% when the Feller condition is badly violated.
- First- and second-order AD "works" for every payoff, including ones where it is meaningless (binary, barrier);
  second-order results are mostly useless.
- #28: European payoffs do not need the whole path matrix (performance).
