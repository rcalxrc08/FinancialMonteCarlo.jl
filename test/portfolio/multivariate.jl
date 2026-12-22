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

    @testset "bivariate Gaussian copula" begin
        model = GaussianCopulaNVariateProcess(bs(), bs(), 0.4)
        @test GaussianCopulaNVariateProcess(bs(), bs()).rho == GaussianCopulaNVariateProcess(bs(), bs(), 0.0).rho
        @test !isempty(FinancialMonteCarlo.get_parameters(model))
        # set_parameters! rebuilds the copula from its fields (Accessors.setproperties: the constructor from rho and the
        # tuple of the models)
        rebuilt = FinancialMonteCarlo.set_parameters!(model, (rho = [1.0 0.2; 0.2 1.0],))
        @test rebuilt.rho == [1.0 0.2; 0.2 1.0] && rebuilt.models == model.models
        @test occursin("GaussianCopulaNVariateProcess", capture_stdout(() -> display(model)))
        @test abs(pricer(("ENJ", "ABPL") → (model, (und, und)), rfCurve, mc_small, ("ENJ", "ABPL") → eu_nd) - pricer(model, (und, und), rfCurve, mc_small, eu_nd)) < 1e-8
    end

    # The log returns at maturity of two Black-Scholes legs are Gaussian, so their correlation is the copula's
    @testset "$(nameof(Process)) follows the correlation" for Process in (GaussianCopulaNVariateProcess, GaussianCopulaNVariateLogProcess, MultivariateBlackScholesProcess)
        mc_corr = MonteCarloConfiguration(5_000, 2)
        @testset "rho = $rho" for rho in (-0.5, 0.0, 0.75)
            FinancialMonteCarlo.set_seed!(mc_corr)
            S = simulate(Process(bs(), bs(), rho), (und, und), rfCurve, mc_corr, T)
            @test abs(cor(log.(S[1][:, end]), log.(S[2][:, end])) - rho) < 0.05
            @test !issorted(S[1][:, end])
            @test all(s -> all(==(S0), s[:, 1]), S) # the paths start from the spot (the log copula started from 0, #86)
        end
    end

    # With Black-Scholes marginals the law of a single date is the one of the correlated Black-Scholes model (#86): the
    # terminal prices agree, within the Monte Carlo error of the copulas
    @testset "$(nameof(Process)) at maturity is correlated Black-Scholes" for Process in (GaussianCopulaNVariateProcess, GaussianCopulaNVariateLogProcess)
        bs_2, und_2 = BlackScholesProcess(0.3), Underlying(90.0)
        basket = EuropeanOptionND(T, 190.0)
        reference = pricer(MultivariateBlackScholesProcess(bs(), bs_2, 0.5), (und, und_2), rfCurve, MonteCarloConfiguration(2^16, 1; sampling = FinancialMonteCarlo.SobolMC()), basket)
        mc_date = MonteCarloConfiguration(20_000, 1)
        model = Process(bs(), bs_2, 0.5)
        @test abs(pricer(model, (und, und_2), rfCurve, mc_date, basket) - reference) < 4 * sqrt(variance(model, (und, und_2), rfCurve, mc_date, basket) / mc_date.Nsim)
    end

    @testset "bivariate log copula: single name legs" begin
        model = GaussianCopulaNVariateLogProcess(bs(), bs(), 0.0)
        @test GaussianCopulaNVariateLogProcess(bs(), bs()).rho == model.rho
        mkt = (("ENJ", "ABPL") → (model, (und, und))) + ("notneeded" → (bs(), und))
        portfolio = "ENJ" → 1.0 * EuropeanOption(T, K)
        portfolio += "ENJ" → 1.0 * AmericanOption(T, K)
        portfolio += "ENJ" → -1.0 * (-1.0) * BarrierOptionDownOut(T, K, D)
        @test abs(pricer(mkt, rfCurve, mc_small, portfolio) - pricer("ENJ" → (bs(), und), rfCurve, mc_small, portfolio)) < 1e-8
    end

    @testset "trivariate $(nameof(Process))" for (Process, rho_) in [(GaussianCopulaNVariateProcess, [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0]), (GaussianCopulaNVariateLogProcess, [1.0 0.0 0.1; 0.0 1.0 0.0; 0.1 0.0 1.0])]
        name = ("ENJ", "ABPL", "TESL")
        model = Process(rho_, bs(), bs(), bs())
        @test abs(pricer(name → (model, (und, und, und)), rfCurve, mc_small, name → eu_nd) - sum(pricer(model, (und, und, und), rfCurve, mc_small, [eu_nd]))) < 1e-8
        if Process === GaussianCopulaNVariateLogProcess
            @test isfinite(pricer(name → (Process(bs(), bs(), bs()), (und, und, und)), rfCurve, mc_small, name → eu_nd))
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
