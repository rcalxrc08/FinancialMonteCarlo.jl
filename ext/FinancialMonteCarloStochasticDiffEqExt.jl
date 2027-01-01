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

# After a jump, or an event of a callback, the solver goes on with steps of dt from there and misses the dates of the grid, unless they are its `tstops`, which make
# a solution 13% slower. It saves the state before and after the event too, so the position of a state does not give its date (#181).
moves_steps(problem) = problem isa SciMLBase.AbstractJumpProblem || haskey(problem.kwargs, :callback)
# The states of one path at the dates of the grid: the last one at each date. The times of the solver are sums of dt, so they can be off by rounding.
function read_path!(row, times, states, dates)
    tolerance = step(dates) / 1000
    i = firstindex(times)
    for (j, date) in enumerate(dates)
        while i < lastindex(times) && times[i+1] <= date + tolerance
            i += 1
        end
        row[j] = states[i]
    end
    return row
end

function simulate!(X, mcProcess::MonteCarloDiffEqModel, ::AbstractUnderlying, rfCurve::ZeroRate, mcBaseData::MonteCarloConfiguration, T::Number)
    Nsim = mcBaseData.Nsim
    Nstep = mcBaseData.Nstep
    Dt = T / Nstep
    check_maturity(T)
    diffeqmodel = mcProcess.model
    dates = range(zero(Dt), T, length = Nstep + 1)
    sol = solve(diffeqmodel, SOSRI(), EnsembleThreads(); trajectories = Nsim, dt = Dt, adaptive = false, tstops = moves_steps(diffeqmodel.prob) ? dates : (), ensemble_rng(mcBaseData)...)
    for (n, path) in enumerate(sol.u)
        read_path!(view(X, n, :), path.t, path.u, dates)
    end
    f = mcProcess.final_trasform
    @. X = f(X)
    nothing
end

end
