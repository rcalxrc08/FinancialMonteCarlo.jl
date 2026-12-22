using Test, FinancialMonteCarlo, CUDA, ForwardDiff;
const FMC = FinancialMonteCarlo

S0, K, r, T, d = 100.0, 100.0, 0.02, 1.0, 0.01
Nsim, Nstep, toll = 100_000, 30, 0.35
und = Underlying(S0, d)
payoffs = (EuropeanOption(T, K), BarrierOptionDownOut(T, K, 80.0), AsianFixedStrikeOption(T, K))
models = [BachelierProcess(20.0), LogNormalMixture((0.15, 0.3), (0.5,)), ShiftedProcess(LogNormalMixture((0.15, 0.3), (0.5,)), 0.2), ShiftedProcess(BlackScholesProcess(0.2), 0.3), ShiftedProcess(KouProcess(0.2, 3.0, 0.5, 25.0, 30.0), 0.2), ShiftedProcess(VarianceGammaProcess(0.2, -0.1, 0.2), 0.2)]

@testset "$(nameof(typeof(model)))" for model in models
    @testset "$(nameof(typeof(method))), $(typeof(rfCurve))" for method in (FMC.StandardMC(), FMC.AntitheticMC()), rfCurve in (ZeroRate(r), ZeroRate(FinancialMonteCarlo.Curve([0.01, 0.02], T)))
        mc = MonteCarloConfiguration(Nsim, Nstep; sampling = method, mode = FMC.CudaMode(), seed = 1)
        mc_cpu = MonteCarloConfiguration(Nsim, Nstep; sampling = method, seed = 3)
        @test FMC.simulate(model, und, rfCurve, mc, T) isa CuMatrix{Float64}
        for payoff_ in payoffs
            @test abs(pricer(model, und, rfCurve, mc, payoff_) - pricer(model, und, rfCurve, mc_cpu, payoff_)) < toll
        end
    end
end

# The correlated Black-Scholes model (#86): a matrix of paths per component on the device, a basket and a path-dependent
# payoff of a component, and the derivatives of ForwardDiff
@testset "MultivariateBlackScholesProcess, $(nameof(typeof(method))), $(nameof(typeof(rfCurve.r)))" for method in (FMC.StandardMC(), FMC.AntitheticMC()), rfCurve in (ZeroRate(r), ZeroRate(FinancialMonteCarlo.Curve([0.01, 0.02], T)))
    model, unds = MultivariateBlackScholesProcess((0.2, 0.3, 0.25), (0.5, -0.2, 0.3)), (und, Underlying(90.0), und)
    basket = EuropeanOptionND(T, 290.0)
    mc = MonteCarloConfiguration(Nsim, Nstep; sampling = method, mode = FMC.CudaMode(), seed = 1)
    mc_cpu = MonteCarloConfiguration(Nsim, Nstep; sampling = method, seed = 3)
    @test FMC.simulate(model, unds, rfCurve, mc, T) isa Vector{<:CuMatrix{Float64}}
    within(price, reference, variance_) = abs(price - reference) < 5 * sqrt(2 * variance_ / Nsim)
    @test within(pricer(model, unds, rfCurve, mc, basket), pricer(model, unds, rfCurve, mc_cpu, basket), variance(model, unds, rfCurve, mc_cpu, basket))
    names = ("A", "B", "C")
    asian = AsianFixedStrikeOption(T, 90.0)
    @test within(pricer(names → (model, unds), rfCurve, mc, "B" → asian), pricer(names → (model, unds), rfCurve, mc_cpu, "B" → asian), variance(BlackScholesProcess(0.3), unds[2], rfCurve, mc_cpu, asian))
    # the derivative in the correlation of a pair, against the host
    price(ρ, config) = pricer(MultivariateBlackScholesProcess((0.2, 0.3, 0.25), (ρ, -0.2, 0.3)), unds, rfCurve, config, basket)
    @test ForwardDiff.derivative(ρ -> price(ρ, mc), 0.5) ≈ ForwardDiff.derivative(ρ -> price(ρ, mc_cpu), 0.5) rtol = 0.1
end
