include("../testutils.jl")
using RandomNumbers, ForwardDiff

const VG_REF = (fwd = 99.09861035102614, eu = 8.368903690692187, barrier = 7.469024475794258, asian_float = 4.779663836736272)

@testset "Variance Gamma" begin
    theta1, k1 = 0.01, 0.03
    model = VarianceGammaProcess(sigma, theta1, k1)

    @testset "standard (Xoroshiro128Plus rng)" begin
        mc_xoro = MonteCarloConfiguration(Nsim, Nstep; seed = 1, rng = RandomNumbers.Xorshifts.Xoroshiro128Plus())
        check_prices(model, und, rfCurve, mc_xoro, standard_payoffs(), VG_REF; toll = 0.8)
    end

    @testset "antithetic" begin
        check_prices(model, und, rfCurve, mc_anti, standard_payoffs(), VG_REF; toll = 0.8)
    end

    @testset "time dependent rates and dividends" begin
        r_vec = [0.00, 0.02]
        model_curve = VarianceGammaProcess(sigma, theta1, k1)
        und_curve = Underlying(S0, FinancialMonteCarlo.Curve([0.0, 0.02], T))
        und_curve_3 = Underlying(S0, FinancialMonteCarlo.Curve([0.0, 0.01, 0.02], T))
        implied_curve = ZeroRate(FinancialMonteCarlo.ImpliedCurve(r_vec, T))
        @test occursin("VarianceGammaProcess", capture_stdout(() -> display(model_curve)))
        @test occursin("VarianceGammaProcess", capture_stdout(() -> print(model_curve)))
        @testset "forward with $(name)" for (name, u, rf, cfg) in [("scalar rate", und_curve, ZeroRate(r_vec[end]), mc), ("implied curve", und_curve, implied_curve, mc), ("zero curve", und_curve, ZeroRate(FinancialMonteCarlo.Curve(r_vec, T)), mc), ("3-point dividend curve", und_curve_3, implied_curve, mc), ("antithetic", und_curve, implied_curve, mc_anti)]
            @test isfinite(pricer(model_curve, u, rf, cfg, Forward(T)))
        end
        payoffs = merge(standard_payoffs(), (binary_eu = BinaryEuropeanOption(T, K),))
        check_prices(model_curve, und_curve, implied_curve, mc, payoffs)
    end

    @testset "drift and subordinator law with explicit parameters" begin
        dt = T / Nstep
        @test FinancialMonteCarlo.compute_drift(model) == FinancialMonteCarlo.compute_drift(model, sigma, theta1, k1)
        @test FinancialMonteCarlo.compute_subordinator_law(model, dt) == FinancialMonteCarlo.compute_subordinator_law(model, k1, dt)
        @test FinancialMonteCarlo.compute_drift(model, Float32(sigma), Float32(theta1), Float32(k1)) isa Float32
        @test FinancialMonteCarlo.compute_subordinator_law(model, Float32(k1), Float32(dt)) isa FinancialMonteCarlo.Gamma{Float32}
        # the draws of a Float32 law are Float32 (the buffers of draw_subordinator!, used by VibratoMonteCarlo too)
        @test FinancialMonteCarlo.subordinator_type(FinancialMonteCarlo.compute_subordinator_law(model, Float32(k1), Float32(dt))) === Float32
        @test FinancialMonteCarlo.subordinator_type(FinancialMonteCarlo.compute_subordinator_law(model, k1, dt)) === Float64
        model_dual = VarianceGammaProcess(sigma, theta1, ForwardDiff.Dual(k1, 1.0))
        @test FinancialMonteCarlo.compute_subordinator_law(model_dual, dt) isa FinancialMonteCarlo.Gamma{<:ForwardDiff.Dual}
        @test FinancialMonteCarlo.compute_subordinator_law(model_dual, ForwardDiff.value(model_dual.κ), dt) isa FinancialMonteCarlo.Gamma{Float64}
    end

    @testset "parameter validation" begin
        @test_throws DomainError VarianceGammaProcess(-sigma, theta1, k1)
        @test_throws DomainError VarianceGammaProcess(sigma, theta1, -k1)
        @test_throws DomainError VarianceGammaProcess(sigma, 10000.0, k1)
    end
end
