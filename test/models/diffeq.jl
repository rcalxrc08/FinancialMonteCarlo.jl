include("../testutils.jl")
using StochasticDiffEq, JumpProcesses, Random

# Pricing straight from an SDE definition through the StochasticDiffEq extension (DifferentialEquations 8 has no SDE
# solvers, #64): EnsembleProblem and SDEProblem from StochasticDiffEq, the jumps from JumpProcesses.
@testset "StochasticDiffEq models" begin
    @testset "Black-Scholes SDE" begin
        drift(u, p, t) = (r - d) * u
        diffusion(u, p, t) = sigma * u
        prob = EnsembleProblem(SDEProblem(drift, diffusion, S0, (0.0, T)))
        model = FinancialMonteCarlo.MonteCarloDiffEqModel(prob)
        check_prices(model, und, rfCurve, mc_small, standard_payoffs())
    end

    @testset "Kou jump diffusion (log price)" begin
        p1, lam, lamp, lamm = 0.3, 5.0, 30.0, 20.0
        drift(u, p, t) = r - d - sigma^2 / 2.0 - lam * (p1 / (lamp - 1) - (1 - p1) / (lamm + 1))
        diffusion(u, p, t) = sigma
        rate(u, p, t) = lam * T
        # the jump sizes from the generator of the trajectory (JumpProcesses 10), seeded from the configuration (#98)
        affect!(integrator) = (rng = JumpProcesses.SciMLBase.get_rng(integrator); integrator.u += rand(rng) < p1 ? randexp(rng) / lamp : -randexp(rng) / lamm)
        jump_prob = JumpProblem(SDEProblem(drift, diffusion, 0.0, (0.0, T)), Direct(), ConstantRateJump(rate, affect!))
        model = FinancialMonteCarlo.MonteCarloDiffEqModel(EnsembleProblem(jump_prob), x -> S0 * exp(x))
        payoffs = standard_payoffs()
        check_prices(model, und, rfCurve, mc, (fwd = payoffs.fwd,), (fwd = 98.8436678850961,); toll = 0.8)
        check_prices(model, und, rfCurve, mc_small, Base.structdiff(payoffs, NamedTuple{(:fwd,)}))
        # noise, jump times and jump sizes all from the configuration: the same price twice (#98)
        @test pricer(model, und, rfCurve, mc_small, payoffs.eu) == pricer(model, und, rfCurve, mc_small, payoffs.eu)
    end
end
