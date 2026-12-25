include("../testutils.jl")
using Statistics: cor

# Pricing through a MarketDataSet/Portfolio must match pricing the model directly on the same seed.
@testset "Multivariate" begin
    bs() = BlackScholesProcess(sigma)
    eu_nd = EuropeanOptionND(T, K)

    @testset "bivariate correlated Black-Scholes" begin
        model = MultivariateBlackScholesProcess(bs(), bs(), 0.4)
        @test occursin("MultivariateBlackScholesProcess", capture_stdout(() -> display(model)))
        market = ("ENJ", "ABPL") → (model, (und, und))
        @test abs(pricer(market, rfCurve, mc_small, ("ENJ", "ABPL") → eu_nd) - pricer(model, (und, und), rfCurve, mc_small, eu_nd)) < 1e-8
        # a basket and the payoffs of its components on the same paths: a position per subset of the components
        single = AsianFixedStrikeOption(T, K)
        portfolio = (("ENJ", "ABPL") → eu_nd) + ("ABPL" → 2.0 * single)
        S = (FinancialMonteCarlo.set_seed!(mc_small); simulate(model, (und, und), rfCurve, mc_small, T))
        @test pricer(market, rfCurve, mc_small, portfolio) ≈ sum(payoff(S, eu_nd, rfCurve, mc_small)) / Nsim_small + 2 * sum(payoff(S[2], single, rfCurve, mc_small)) / Nsim_small
    end

    # The log returns at maturity follow the correlation of the Brownian motions
    @testset "correlation at maturity, rho = $rho" for rho in (-0.5, 0.0, 0.75)
        mc_corr = MonteCarloConfiguration(5_000, 2)
        FinancialMonteCarlo.set_seed!(mc_corr)
        S = simulate(MultivariateBlackScholesProcess(bs(), bs(), rho), (und, und), rfCurve, mc_corr, T)
        @test abs(cor(log.(S[1][:, end]), log.(S[2][:, end])) - rho) < 0.05
        @test all(s -> all(==(S0), s[:, 1]), S) # the paths start from the spot
    end

    # Several payoffs on one component, in a market with a name that the portfolio does not use
    @testset "single name legs" begin
        model = MultivariateBlackScholesProcess(bs(), bs(), 0.4)
        market = (("ENJ", "ABPL") → (model, (und, und))) + ("notneeded" → (bs(), und))
        legs = (EuropeanOption(T, K), AmericanOption(T, K), BarrierOptionDownOut(T, K, D))
        portfolio = ("ENJ" → 1.0 * legs[1]) + ("ENJ" → 1.0 * legs[2]) + ("ENJ" → -1.0 * (-1.0) * legs[3])
        S = (FinancialMonteCarlo.set_seed!(mc_small); simulate(model, (und, und), rfCurve, mc_small, T))
        @test pricer(market, rfCurve, mc_small, portfolio) ≈ sum(leg -> sum(payoff(S[1], leg, rfCurve, mc_small)), legs) / Nsim_small
    end

    @testset "trivariate" begin
        name, unds = ("ENJ", "ABPL", "TESL"), (und, und, und)
        for model in (MultivariateBlackScholesProcess([1.0 0.0 0.1; 0.0 1.0 0.0; 0.1 0.0 1.0], bs(), bs(), bs()), MultivariateBlackScholesProcess(bs(), bs(), bs()))
            @test abs(pricer(name → (model, unds), rfCurve, mc_small, name → eu_nd) - only(pricer(model, unds, rfCurve, mc_small, [eu_nd]))) < 1e-8
        end
    end

    # #38: the models of a market data set are simulated from one stream, not each from the same seed
    @testset "independent underlyings" begin
        eu = EuropeanOption(T, K)
        market = ("A" → (bs(), und)) + ("B" → (bs(), und))
        portfolio = ("A" → eu) + ("B" → eu)
        @test pricer(market, rfCurve, mc_small, portfolio) != 2 * pricer(bs(), und, rfCurve, mc_small, eu)
        # the same as pricing the models one after the other, the second continuing the numbers of the first
        mc_once = MonteCarloConfiguration(Nsim_small, Nstep_small; reseed = false)
        FinancialMonteCarlo.reseed!(mc_once.rng)
        @test pricer(market, rfCurve, mc_small, portfolio) ≈ pricer(bs(), und, rfCurve, mc_once, eu) + pricer(bs(), und, rfCurve, mc_once, eu)
        # reproducible, and common random numbers for the bumps of delta
        @test pricer(market, rfCurve, mc_small, portfolio) == pricer(market, rfCurve, mc_small, portfolio)
        @test abs(FinancialMonteCarlo.delta(market, rfCurve, mc_small, portfolio, "A") - FinancialMonteCarlo.delta(bs(), und, rfCurve, mc_small, eu)) < 1e-4
        mc_sobol = MonteCarloConfiguration(Nsim_small, Nstep_small; sampling = FinancialMonteCarlo.SobolMC())
        @test_throws ArgumentError pricer(market, rfCurve, mc_sobol, portfolio)
        @test isfinite(pricer(market, rfCurve, mc_sobol, "A" → eu)) # one model: no stream to share
    end
end
