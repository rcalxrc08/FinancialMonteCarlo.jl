include("../testutils.jl")
using DualNumbers
using FinancialToolbox: blsdelta, blsrho

# Finite-difference greeks are checked against dual-number derivatives on the same seed.
@testset "Greeks" begin
    @testset "delta" begin
        name_1, name_2 = "ENJ", "ABPL"
        basket_name = (name_1, name_2, "TESL")
        rho_1 = [1.0 0.0 0.1; 0.0 1.0 0.0; 0.1 0.0 1.0]
        model_enj = BlackScholesProcess(sigma)
        und_dual = Underlying(dual(S0, 1.0), d)
        basket = MultivariateBlackScholesProcess(rho_1, model_enj, model_enj, model_enj)
        am = AmericanOption(T, K)
        portfolio_basket = basket_name → EuropeanOptionND(T, K)
        portfolio_single = name_1 → am
        # the spot of name_1 is a dual number: the derivative of the price in it is the delta
        basket_market(u1) = basket_name → (basket, (u1, und, und))

        delta_basket = FinancialMonteCarlo.delta(basket_market(und), rfCurve, mc, portfolio_basket, name_1, 1e-7)
        delta_single = FinancialMonteCarlo.delta(name_1 → (model_enj, und), rfCurve, mc, portfolio_single, name_1, 1e-7)
        dual_basket = pricer(basket_market(und_dual), rfCurve, mc, portfolio_basket).epsilon
        dual_single = pricer(name_1 → (model_enj, und_dual), rfCurve, mc, portfolio_single).epsilon

        @test abs(dual_basket - delta_basket) < 1e-4
        @test abs(dual_single - delta_single) < 1e-4
        @test abs(dual_single - FinancialMonteCarlo.delta(model_enj, und, rfCurve, mc, am, 1e-7)) < 1e-4
        @test abs(dual_single - FinancialMonteCarlo.delta(model_enj, und, rfCurve, mc, am * 1.0, 1e-7)) < 1e-4
        @test abs(dual_single - FinancialMonteCarlo.delta(model_enj, und, rfCurve, mc, [am], 1e-7)[1]) < 1e-4

        @test_throws ArgumentError FinancialMonteCarlo.delta(name_1 → (model_enj, und), rfCurve, mc, portfolio_single, "ENJ_ABPL", 1e-7)
        @test FinancialMonteCarlo.delta(name_1 → (model_enj, und), rfCurve, mc, portfolio_single, "MISSING", 1e-7) == 0.0
    end

    @testset "rho" begin
        dr = 1e-7
        der_toll = 1e-2
        model = BlackScholesProcess(sigma)
        rf_dual = ZeroRate(dual(r, 1.0))

        @testset "$(name)" for (name, payoff_, cfg, toll) in [("european", EuropeanOption(T, K), mc, 0.8), ("american", AmericanOption(T, K), mc, 0.8), ("european antithetic", EuropeanOption(T, K), mc_anti, 0.6)]
            price = pricer(model, und, rf_dual, cfg, payoff_)
            @test abs(price - (payoff_ isa AmericanOption ? BS_CALL_REF.am : BS_CALL_REF.eu)) < toll
            @test abs(price.epsilon - rho(model, und, rfCurve, cfg, payoff_, dr)) < der_toll
            @test abs(price.epsilon - rho(model, und, rfCurve, cfg, [payoff_], dr)[1]) < der_toll
        end

        @testset "parallel shift of a curve" begin
            flat_curve = ZeroRate(RateCurve([r, r, r], T))
            @test rho(model, und, flat_curve, mc, EuropeanOption(T, K), 1e-5) ≈ rho(model, und, rfCurve, mc, EuropeanOption(T, K), 1e-5) rtol = 1e-3
            @test rho(model, und, ZeroRate(ImpliedCurve([r, r, r], T)), mc, AsianFixedStrikeOption(T, K), 1e-5) ≈ rho(model, und, rfCurve, mc, AsianFixedStrikeOption(T, K), 1e-5) rtol = 1e-6
        end
    end

    # both prices in the float type of the price, with a bump that it resolves (#134)
    @testset "Float32" begin
        model_32, und_32, curve_32 = BlackScholesProcess(Float32(sigma)), Underlying(Float32(S0), Float32(d)), ZeroRate(Float32(r))
        eu_32 = EuropeanOption(Float32(T), Float32(K))
        delta_ref, rho_ref = blsdelta(S0, K, r, T, sigma, d), blsrho(S0, K, r, T, sigma, d)
        delta_32, rho_32 = delta(model_32, und_32, curve_32, mc, eu_32), rho(model_32, und_32, curve_32, mc, eu_32)
        @test delta_32 isa Float32 && rho_32 isa Float32
        # five standard errors of the pathwise estimators
        @test delta_32 ≈ delta_ref atol = 0.03
        @test rho_32 ≈ rho_ref atol = 2.5
        # on the same paths, whose number type is that of the prices
        smile_32 = EuropeanOptionSmile(Float32(T), Float32[K, K+10], [true, false])
        deltas = delta(model_32, und_32, curve_32, mc, smile_32)
        @test deltas isa Vector{Float32}
        @test deltas[1] ≈ delta_32 rtol = 1e-3
        @test delta("A" → (model_32, und_32), curve_32, mc, "A" → eu_32, "A") ≈ delta_32 rtol = 1e-3
        @test rho(model_32, und_32, ZeroRate(RateCurve(Float32[r, r, r], Float32(T))), mc, eu_32) ≈ rho_32 rtol = 1e-2
        # a given Float64 bump
        @test delta(model_32, und_32, curve_32, mc, eu_32, 0.05) isa Float32
        @test delta(model_32, und_32, curve_32, mc, eu_32, 0.05) ≈ delta_32 rtol = 1e-2
        @test rho(model_32, und_32, curve_32, mc, eu_32, 1e-3) ≈ rho_32 rtol = 1e-2
        # a spot of zero has no scale
        @test delta(model_32, Underlying(0.0f0, Float32(d)), curve_32, mc_small, Forward(Float32(T))) ≈ exp(-d * T) rtol = 0.1
    end

    # one Float32 among Float64 inputs: the prices are Float64
    @testset "a Float32 input" begin
        eu = EuropeanOption(T, K)
        model = BlackScholesProcess(sigma)
        @test delta(model, Underlying(Float32(S0), d), rfCurve, mc, eu) == delta(model, und, rfCurve, mc, eu)
        @test rho(model, und, ZeroRate(Float32(r)), mc, eu) ≈ rho(model, und, rfCurve, mc, eu) rtol = 1e-4
        # everything but the strike: the paths are Float32 unless the spot is converted in both prices (the normals still are: not the same paths)
        @test delta(BlackScholesProcess(Float32(sigma)), Underlying(Float32(S0), Float32(d)), ZeroRate(Float32(r)), mc, EuropeanOption(Float32(T), K)) ≈ blsdelta(S0, K, r, T, sigma, d) atol = 0.03
    end
end
