include("../testutils.jl")
using ChainRulesTestUtils
using FinancialMonteCarlo.ChainRulesCore: ChainRulesCore, NoTangent

# The reverse rules of the package (#80), against finite differences: integral of a curve, with_parameters, to_mode
@testset "ChainRules" begin
    @testset "integral of a curve, x = $x" for x in (0.1, 0.6, 0.7, 1.5, 3.0) # not on a node, where the integral has a kink
        curve = RateCurve([0.01, 0.03, 0.02, 0.05], [0.2, 0.5, 1.0, 2.0])
        test_rrule(FinancialMonteCarlo.integral, curve, x)
        test_rrule(FinancialMonteCarlo.integral, RateCurve([0.02], [1.0]), x)
        test_rrule(FinancialMonteCarlo.integral, ImpliedCurve([0.01, 0.03, 0.02, 0.05], [0.2, 0.5, 1.0, 2.0]), x)
        test_rrule(FinancialMonteCarlo.integral, ImpliedCurve([0.02], [1.0]), x)
    end
    # at 0, a node of the first curve: the derivative in x is the value of the curve
    @testset "integral of a curve at 0" for curve in (RateCurve([0.02, 0.03], [0.0, 1.0]), RateCurve([0.02, 0.03], [0.5, 1.0]))
        @test last(ChainRulesCore.rrule(FinancialMonteCarlo.integral, curve, 0.0)[2](1.0)) == 0.02
    end
    models = (BlackScholesProcess(sigma), HestonProcess(0.3, 0.2, 0.0, 1.5, -0.5, 0.04), LogNormalMixture((0.2, 0.3), (0.6,)), ShiftedProcess(LogNormalMixture((0.2, 0.3, 0.25), (0.4, 0.3)), 0.1), ShiftedProcess(BlackScholesProcess(sigma), 0.2), MultivariateBlackScholesProcess((0.2, 0.3), (0.4,)))
    @testset "with_parameters $(nameof(typeof(model)))" for model in models
        test_rrule(with_parameters, model, FinancialMonteCarlo.parameter_vector(get_parameters(model)) .* 1.01)
    end
    # the nodes of a curve from a vector (#109): the pullback gives the tangent back as a vector
    test_rrule(FinancialMonteCarlo.static_nodes, Val(3) ⊢ NoTangent(), [0.01, 0.02, 0.03])
    # on the host modes to_mode is the identity, and so is its pullback (#108); the device modes opt out (#114)
    @testset "to_mode $(nameof(typeof(mode)))" for mode in (FinancialMonteCarlo.SerialMode(), MultiThreading(2))
        test_rrule(FinancialMonteCarlo.to_mode, [0.9, 1.0, 1.1], mode ⊢ NoTangent())
        test_rrule(FinancialMonteCarlo.to_mode, 0.5, mode ⊢ NoTangent())
    end
    # an opt-out, not a method returning nothing: Zygote takes such a method for a rule and fails on it (#114)
    opt_out(mode) = parentmodule(which(ChainRulesCore.no_rrule, Tuple{typeof(FinancialMonteCarlo.to_mode), Vector{Float64}, typeof(mode)})) === FinancialMonteCarlo
    @test opt_out(CudaMode())
    @test !opt_out(FinancialMonteCarlo.SerialMode())
end
