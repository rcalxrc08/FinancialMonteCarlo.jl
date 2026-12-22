include("../testutils.jl")
using ForwardDiff

# get_parameters / set_parameters! round trip for every model, by name and through the flat vector of an optimizer; all
# must be inferred (callers such as calibration loops rely on it), with Float64 and with dual parameters.
const FMC = FinancialMonteCarlo
allocations_of_get(model) = @allocated FMC.get_parameters(model)
@testset "get_parameters and set_parameters!" begin
    models = [BlackScholesProcess(sigma), HestonProcess(0.2, 0.2, 0.1, 1.5, -0.5, 0.04), KouProcess(0.2, 3.0, 0.3, 9.0, 5.0), MertonProcess(0.2, 3.0, -0.05, 0.1), VarianceGammaProcess(0.2, -0.03, 0.16), NormalInverseGaussianProcess(0.2, -0.03, 0.16), LogNormalMixture((0.2, 0.3, 0.25), (0.3, 0.4)), MultivariateBlackScholesProcess((0.2, 0.3, 0.25), (0.3, 0.4, -0.2)), BachelierProcess(20.0), ShiftedProcess(HestonProcess(0.2, 0.2, 0.1, 1.5, -0.5, 0.04), 0.1), ShiftedProcess(LogNormalMixture((0.2, 0.3, 0.25), (0.3, 0.4)), 0.1), BrownianMotion(0.2, 0.01)]
    @testset "$(nameof(typeof(model)))" for model in models
        params = @inferred FMC.get_parameters(model)
        @test params isa NamedTuple
        @test isbits(params)
        # measured inside a function after a warm-up call: on Julia 1.10 @allocated at testset scope counts the call itself
        allocations_of_get(model)
        @test allocations_of_get(model) == 0
        @test (@inferred FMC.set_parameters!(model, params)) == model
        flat = @inferred FMC.parameter_vector(params)
        @test flat isa Vector{Float64}
        # known from the type, as a constant (it sizes the ForwardDiff chunk of FinancialCalibrator, FinancialCalibrator#36)
        @test (@inferred FMC.parameter_count(typeof(model))) == length(flat)
        new_model = @inferred FMC.set_parameters!(model, flat)
        @test FMC.get_parameters(new_model) === params
        dual_params = ForwardDiff.Dual{Nothing}.(flat, 1.0)
        dual_model = @inferred FMC.set_parameters!(model, dual_params)
        @test (@inferred FMC.parameter_vector(@inferred FMC.get_parameters(dual_model))) == dual_params
        @test FMC.get_parameters(@inferred FMC.set_parameters!(model, FMC.get_parameters(dual_model))) === FMC.get_parameters(dual_model)
        @test_throws DimensionMismatch FMC.set_parameters!(model, [flat; flat])
        @test_throws ArgumentError FMC.set_parameters!(model, (not_a_parameter = 1.0,))
    end
    # by name, a parameter left out keeps its value
    heston = HestonProcess(0.2, 0.2, 0.1, 1.5, -0.5, 0.04)
    @test FMC.get_parameters(FMC.set_parameters!(heston, (ρ = -0.3,))) === merge(FMC.get_parameters(heston), (ρ = -0.3,))
    @test FMC.get_parameters(heston).ρ == -0.5
    @test_throws DomainError FMC.set_parameters!(heston, (ρ = -1.5,))
end

@testset "get_parameters of payoffs and copulas" begin
    @test (@inferred FMC.get_parameters(EuropeanOption(T, K))) === (T = T, K = K, isCall = true)
    @test (@inferred FMC.parameter_vector(FMC.get_parameters(EuropeanOption(T, K)))) == [T, K, 1.0]
    @test (@inferred FMC.parameter_vector(FMC.get_parameters(EuropeanOption(Float32(T), Float32(K))))) isa Vector{Float32}
    @test FMC.parameter_vector(FMC.get_parameters(BermudanOption([T / 2, T], K))) == [T, T / 2, T, K, 1.0]
    @test isempty(@inferred FMC.get_parameters(Spot()))
    bs = BlackScholesProcess(sigma)
    copula = GaussianCopulaNVariateProcess(bs, bs, 0.4)
    @test keys(@inferred FMC.get_parameters(copula)) == (:rho,)
    @test FMC.parameter_vector(FMC.get_parameters(copula)) == [1.0, 0.4, 0.4, 1.0]
    @test FMC.parameter_count(typeof(EuropeanOption(T, K))) == 3
    # an array parameter: the count is known only at run time
    @test_throws ArgumentError FMC.parameter_count(typeof(copula))
    @test_throws ArgumentError FMC.parameter_count(typeof(BermudanOption([T / 2, T], K)))
end
