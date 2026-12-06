# Triggered by StochasticDiffEq, which has the SDE solvers since DifferentialEquations 8 is OrdinaryDiffEq only (#64):
# DifferentialEquations 7 loads it, with 8 the user loads it. The initial condition is that of the SDE problem: the
# underlying is not read.
module FinancialMonteCarloStochasticDiffEqExt

using StochasticDiffEq: EnsembleThreads, SOSRI, solve, SciMLBase
using FinancialMonteCarlo: AbstractUnderlying, MonteCarloConfiguration, MonteCarloDiffEqModel, ZeroRate, check_maturity, host_rng
import FinancialMonteCarlo: simulate!

# The noise and the jumps of every trajectory come from the generator of the configuration (#98): SciMLBase 3 draws one
# seed per trajectory from the master `rng` before the threads start, so a price is reproducible after set_seed! and
# independent of the number of threads. SciMLBase 2 (StochasticDiffEq 6) has no master generator for an ensemble (it
# would hand the same one to every thread): the solver's own generator, unseeded, as before.
ensemble_rng(mcBaseData::MonteCarloConfiguration) = pkgversion(SciMLBase) >= v"3" ? (rng = host_rng(mcBaseData),) : (;)

function simulate!(X, mcProcess::MonteCarloDiffEqModel, ::AbstractUnderlying, rfCurve::ZeroRate, mcBaseData::MonteCarloConfiguration, T::numb) where {numb <: Number}
    Nsim = mcBaseData.Nsim
    Nstep = mcBaseData.Nstep
    Dt = T / Nstep
    check_maturity(T)
    diffeqmodel = mcProcess.model
    sol = solve(diffeqmodel, SOSRI(), EnsembleThreads(); trajectories = Nsim, dt = Dt, adaptive = false, ensemble_rng(mcBaseData)...)
    X .= [path.u[j] for path in sol.u, j = 1:(Nstep+1)]
    f(x) = mcProcess.final_trasform(x)
    @. X = f(X)
    nothing
end

end
