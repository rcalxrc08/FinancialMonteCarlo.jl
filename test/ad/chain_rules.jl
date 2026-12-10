include("../testutils.jl")
using ChainRulesTestUtils
using FinancialMonteCarlo.ChainRulesCore: ChainRulesCore, NoTangent

# The reverse rules of the package (#80), against finite differences: integral of a curve, set_parameters!, to_mode
@testset "ChainRules" begin
    @testset "integral of a curve, x = $x" for x in (0.1, 0.6, 0.7, 1.5, 3.0) # not on a node, where the integral has a kink
        curve = FinancialMonteCarlo.Curve([0.01, 0.03, 0.02, 0.05], [0.2, 0.5, 1.0, 2.0])
        test_rrule(FinancialMonteCarlo.integral, curve, x)
        test_rrule(FinancialMonteCarlo.integral, FinancialMonteCarlo.Curve([0.02], [1.0]), x)
    end
    models = (BlackScholesProcess(sigma), HestonProcess(0.3, 0.2, 0.0, 1.5, -0.5, 0.04), LogNormalMixture((0.2, 0.3), (0.6,)), ShiftedProcess(LogNormalMixture((0.2, 0.3, 0.25), (0.4, 0.3)), 0.1), ShiftedProcess(BlackScholesProcess(sigma), 0.2))
    @testset "set_parameters! $(nameof(typeof(model)))" for model in models
        test_rrule(FinancialMonteCarlo.set_parameters!, model, FinancialMonteCarlo.get_parameters(model) .* 1.01)
    end
    # the nodes of a curve from a vector (#109): the pullback gives the tangent back as a vector
    test_rrule(FinancialMonteCarlo.static_nodes, Val(3) ⊢ NoTangent(), [0.01, 0.02, 0.03])
    # on the host modes to_mode is the identity, and so is its pullback (#108); the device modes have no rule
    @testset "to_mode $(nameof(typeof(mode)))" for mode in (FinancialMonteCarlo.SerialMode(), FinancialMonteCarlo.MultiThreading(2))
        test_rrule(FinancialMonteCarlo.to_mode, [0.9, 1.0, 1.1], mode ⊢ NoTangent())
        test_rrule(FinancialMonteCarlo.to_mode, 0.5, mode ⊢ NoTangent())
    end
    @test ChainRulesCore.rrule(FinancialMonteCarlo.to_mode, [1.0], FinancialMonteCarlo.CudaMode()) === nothing
end
