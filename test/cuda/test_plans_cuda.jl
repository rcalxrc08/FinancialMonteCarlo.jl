using Test, FinancialMonteCarlo, CUDA, ForwardDiff, Mooncake
const FMC = FinancialMonteCarlo

# The pricing plans on the GPU (#94): solve on a plan of a method in CudaMode is pricer on the same draws, and stays there.
CUDA.allowscalar(false)
und, rfCurve = Underlying(100.0, 0.01), ZeroRate(0.02)
smile = FMC.EuropeanOptionSmile(1.0, [90.0, 100.0, 110.0], [true, true, false])
surface = FMC.EuropeanOptionSurface([0.5, 1.0], [[90.0, 100.0], [100.0]], [[false, true], [true]])
payoffs = (EuropeanOption(1.0, 100.0), AmericanOption(1.0, 100.0, false), AsianFloatingStrikeOption(1.0), [Forward(1.0), EuropeanOption(1.0, 90.0)], smile, surface)
gpu(sampling = FMC.StandardMC()) = MonteCarloConfiguration(20_000, 10; sampling, mode = FMC.CudaMode(), seed = 1)

@testset "plans in CudaMode, $(nameof(typeof(model))), $(nameof(typeof(sampling)))" for model in (BlackScholesProcess(0.2), HestonProcess(0.2, 0.2, 0.0, 0.2, 0.2, 0.2), KouProcess(0.2, 1.0, 0.3, 30.0, 20.0)), sampling in (FMC.StandardMC(), FMC.AntitheticMC())
    mc = gpu(sampling)
    plan = init(mc, model, und, rfCurve)
    @test isnothing(plan.structure) && isnothing(plan.values)
    for payoff_ in payoffs
        price, reference = solve(plan, payoff_), pricer(model, und, rfCurve, mc, payoff_)
        @test typeof(price) == typeof(reference)
        @test Array(collect(price)) ≈ Array(collect(reference)) rtol = 1e-12
    end
    @test solve(plan, smile) isa CuVector{Float64}
    @test solve(plan, surface) isa CuVector{Float64}
    # another market on the same plan
    und2, rfCurve2 = Underlying(95.0, 0.0), ZeroRate(0.03)
    @test Array(solve(with_market(plan, und2, rfCurve2), smile)) ≈ Array(pricer(model, und2, rfCurve2, mc, smile)) rtol = 1e-12
end

@testset "derivatives through a plan in CudaMode" begin
    mc = gpu()
    plan = init(mc, BlackScholesProcess(0.2), und, rfCurve)
    # the surface on the device for Mooncake: with the strikes on the host pricer throws (#135)
    for payoff_ in (EuropeanOption(1.0, 100.0), smile, FMC.to_mode(surface, FMC.CudaMode()))
        on_plan(σ) = sum(solve(with_model(plan, BlackScholesProcess(σ)), payoff_))
        reference = ForwardDiff.derivative(σ -> sum(pricer(BlackScholesProcess(σ), und, rfCurve, mc, payoff_)), 0.2)
        @test ForwardDiff.derivative(on_plan, 0.2) ≈ reference rtol = 1e-10
        cache = Mooncake.prepare_gradient_cache(on_plan, 0.2)
        @test Mooncake.value_and_gradient!!(cache, on_plan, 0.2)[2][2] ≈ reference rtol = 1e-10
    end
end
