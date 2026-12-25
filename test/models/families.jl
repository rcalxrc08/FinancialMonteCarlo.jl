include("../testutils.jl")
using Statistics: var

# What the supertype of a model and scales_with_forward promise to the packages that rely on them (#145), on the paths
const FMC = FinancialMonteCarlo
const heston = HestonProcess(0.3, 0.2, 0.0, 1.5, -0.6, 0.16) # the variance goes from 0.04 to 0.16
const mixture = LogNormalMixture((0.1, 0.4), (0.5,))
const levy_models = [BlackScholesProcess(0.2), KouProcess(0.2, 3.0, 0.3, 9.0, 5.0), MertonProcess(0.2, 3.0, -0.05, 0.1), VarianceGammaProcess(0.2, -0.03, 0.16), NormalInverseGaussianProcess(0.2, -0.03, 0.16)]
const other_models = [BachelierProcess(20.0), heston, mixture, ShiftedProcess(BlackScholesProcess(0.2), 0.3), ShiftedProcess(heston, 0.3), ShiftedProcess(BachelierProcess(20.0), 0.3)]

@testset "LevyProcess" begin
    @test all(model -> model isa FMC.LevyProcess, levy_models)
    @test !any(model -> model isa FMC.LevyProcess, other_models)
    # the law of an increment does not depend on when it is: the variances of the log return of the first and of the last step
    function last_over_first(model)
        config = MonteCarloConfiguration(50_000, 10)
        FMC.set_seed!(config)
        S = FMC.simulate(model, und, rfCurve, config, 1.0)
        return var(@views log.(S[:, end] ./ S[:, end-1])) / var(@views log.(S[:, 2] ./ S[:, 1]))
    end
    @testset "$(nameof(typeof(model)))" for model in levy_models
        @test last_over_first(model) ≈ 1 atol = 0.1
    end
    @test last_over_first(heston) > 2
end

@testset "scales_with_forward: $(nameof(typeof(model)))" for model in [levy_models; other_models]
    # S / F on the grid, on one market and on two others, from the same random numbers: simulate does not reseed
    function martingale(und, zero_rate)
        FMC.set_seed!(mc_small)
        S = FMC.simulate(model, und, zero_rate, mc_small, T)
        carry = [FMC.integral(zero_rate.r, t) - FMC.integral(und.d, t) for t in range(0, T; length = Nstep_small + 1)]
        return S ./ (und.S0 .* exp.(carry'))
    end
    M = martingale(und, rfCurve)
    markets = ((Underlying(130.0, 0.03), ZeroRate(-0.01)), (Underlying(70.0, 0.0), ZeroRate(FMC.Curve([0.0, 0.01, 0.05], T))))
    scales = @inferred FMC.scales_with_forward(model)
    @test scales == !(model isa BachelierProcess || model isa ShiftedProcess && model.model isa BachelierProcess)
    @test all(market -> isapprox(martingale(market...), M; rtol = 1e-10), markets) == scales
end

@testset "scales_with_forward is false unless a model says so" begin
    @test !FMC.scales_with_forward(MultivariateBlackScholesProcess((0.2, 0.3), (0.4,)))
end
