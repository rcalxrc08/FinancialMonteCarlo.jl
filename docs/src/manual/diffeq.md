# Use an SDE as a model

If your model is not in [the list](models.md), write its stochastic differential equation with [StochasticDiffEq.jl](https://github.com/SciML/StochasticDiffEq.jl). The package then prices every contract for one asset on it. It is slower than a model of the package, and has no GPU and no antithetic or Sobol sampling.

## Black–Scholes as an example

The drift must be the risk-neutral one, the rate minus the dividends, because the package does not change it:

```julia
using FinancialMonteCarlo, StochasticDiffEq

S0, r, d, σ, T = 100.0, 0.02, 0.01, 0.2, 1.0
drift(u, p, t) = (r - d) * u
diffusion(u, p, t) = σ * u
problem = EnsembleProblem(SDEProblem(drift, diffusion, S0, (0.0, T)))
model = FinancialMonteCarlo.MonteCarloDiffEqModel(problem)

mc = MonteCarloConfiguration(10_000, 30)
pricer(model, Underlying(S0, d), ZeroRate(r), mc, EuropeanOption(T, 100.0))
```

The asset and the rate are still arguments: the package discounts with the rate, which must be a number and not a curve. The equation is solved with the `SOSRI` method, with the time steps of the configuration.

## Jumps, and an equation for the log-price

The second argument of `MonteCarloDiffEqModel` is a function applied to the solution, here to go from the log-return to the price. The jumps are those of the [Kou model](models.md#Kou), written with JumpProcesses.jl:

```julia
using JumpProcesses, Random
p, λ, λ₊, λ₋ = 0.3, 5.0, 30.0, 20.0

log_drift(u, _, t) = r - d - σ^2 / 2 - λ * (p / (λ₊ - 1) - (1 - p) / (λ₋ + 1))
log_diffusion(u, _, t) = σ
intensity(u, _, t) = λ
function jump!(integrator)
    rng = JumpProcesses.SciMLBase.get_rng(integrator)
    integrator.u += rand(rng) < p ? randexp(rng) / λ₊ : -randexp(rng) / λ₋
end

sde = SDEProblem(log_drift, log_diffusion, 0.0, (0.0, T))
jumps = JumpProblem(sde, Direct(), ConstantRateJump(intensity, jump!))
model = FinancialMonteCarlo.MonteCarloDiffEqModel(EnsembleProblem(jumps), x -> S0 * exp(x))
pricer(model, Underlying(S0, d), ZeroRate(r), mc, EuropeanOption(T, 100.0))
```

The solver adds a step at each jump, and the package reads the path at the dates of the configuration. If the model is [in the list](models.md), take it from there: it is faster.

Take the random numbers of a jump from `get_rng(integrator)`, as here. Then the price depends only on the seed of the configuration.

!!! note "Versions"
    DifferentialEquations.jl 8 does not contain the stochastic solvers: load StochasticDiffEq, and JumpProcesses for the jumps. With StochasticDiffEq 6 the seed has no effect, and every call gives another price.
