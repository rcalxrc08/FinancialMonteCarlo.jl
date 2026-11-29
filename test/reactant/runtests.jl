# Models, set_parameters! and smiles with traced numbers (Reactant, #91), against the concrete numbers. Not run on CI
# (Reactant takes minutes to precompile); run it locally after a change to the validations, set_parameters! or the
# Reactant extension:
#     julia --project=test/reactant -e 'import Pkg; Pkg.instantiate(); include("test/reactant/runtests.jl")'
# The XLA backend comes from the environment variable REACTANT_BACKEND ("cpu" by default, "cuda" on Linux with a GPU).
using Test, Reactant, FinancialMonteCarlo

const BACKEND = get(ENV, "REACTANT_BACKEND", "cpu")
Reactant.set_default_backend(BACKEND)

const MODELS = (BlackScholesProcess(0.2), BachelierProcess(20.0), LogNormalMixture((0.2, 0.3), (0.4,)), ShiftedProcess(LogNormalMixture((0.2, 0.25, 0.3), (0.2, 0.3)), -0.1), ShiftedProcess(BlackScholesProcess(0.2), 0.1), HestonProcess(0.3, 0.2, 0.0, 1.5, -0.5, 0.04), VarianceGammaProcess(0.2, -0.1, 0.2), NormalInverseGaussianProcess(0.2, -0.03, 0.16), MertonProcess(0.2, 3.0, -0.05, 0.1), KouProcess(0.2, 3.0, 0.3, 9.0, 5.0))

# the model rebuilt from traced parameters (the constructors validate traced numbers), returned with concrete fields.
# Not get_parameters inside the trace: vcat of a traced vector and a traced number fails in Reactant 0.2.309
# (ShiftedProcess's get_parameters, EnzymeAD/Reactant.jl#3857), so the result is compared outside
traced_model(model, p) = FinancialMonteCarlo.set_parameters!(model, p)
# a smile with traced strikes and the call flags on the host
traced_smile_strikes(K) = FinancialMonteCarlo.EuropeanOptionSmile(1.0, K, [false, true, true]).K
traced_volatility(σ) = BlackScholesProcess(σ).σ

@testset "Reactant ($BACKEND)" begin
    @testset "set_parameters! / $(nameof(typeof(model)))" for model in MODELS
        p = FinancialMonteCarlo.get_parameters(model) .* 1.01
        out = @jit(traced_model(model, Reactant.to_rarray(p)))
        @test Float64.(FinancialMonteCarlo.get_parameters(out)) ≈ FinancialMonteCarlo.get_parameters(FinancialMonteCarlo.set_parameters!(model, p)) rtol = 1e-15
    end
    @testset "constructor" begin
        @test @jit(traced_volatility(Reactant.ConcreteRNumber(0.3))) ≈ 0.3
        # not checked when traced (no value while tracing), checked on concrete numbers
        @test isnan(@jit(traced_volatility(Reactant.ConcreteRNumber(NaN))))
        @test_throws DomainError BlackScholesProcess(-0.3)
    end
    @testset "smile" begin
        K = [90.0, 100.0, 110.0]
        @test Array(@jit(traced_smile_strikes(Reactant.to_rarray(K)))) == K
    end
end
