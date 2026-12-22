include("../testutils.jl")
using Statistics: cor, std
using ForwardDiff

# The correlated Black-Scholes model (#86): the joint law of its paths is known, at every date.
@testset "Multivariate Black-Scholes" begin
    FMC = FinancialMonteCarlo
    samplings = (FMC.StandardMC(), FMC.AntitheticMC(), FMC.SobolMC())
    bs_1, bs_2 = BlackScholesProcess(0.2), BlackScholesProcess(0.3)
    und_1, und_2 = Underlying(S0, 0.01), Underlying(90.0)
    curve = ZeroRate(FMC.Curve([0.01, 0.02], T))
    ρ_4 = [1.0 0.2 -0.3 0.1; 0.2 1.0 0.4 0.0; -0.3 0.4 1.0 0.6; 0.1 0.0 0.6 1.0]
    model_4 = MultivariateBlackScholesProcess(ρ_4, bs_1, bs_2, bs_1, bs_2)
    paths(model, unds, rate, config) = (FMC.set_seed!(config); simulate(model, unds, rate, config, T))
    log_returns(S, from = 1, to = size(S, 2)) = log.(S[:, to] ./ S[:, from])

    @testset "constructors and parameters" begin
        @test model_4.ρ == (0.2, -0.3, 0.1, 0.4, 0.0, 0.6)
        @test isbits(model_4)
        @test FMC.get_parameters(model_4) == (σ = (0.2, 0.3, 0.2, 0.3), ρ = model_4.ρ)
        @test MultivariateBlackScholesProcess(bs_1, bs_2, 0.5) == MultivariateBlackScholesProcess([1.0 0.5; 0.5 1.0], bs_1, bs_2) == MultivariateBlackScholesProcess((0.2, 0.3), (0.5,))
        @test MultivariateBlackScholesProcess(bs_1, bs_2) == MultivariateBlackScholesProcess(bs_1, bs_2, 0.0)
        @test MultivariateBlackScholesProcess((0.2f0, 0.3), (0.5f0,)).σ isa NTuple{2, Float64}
        @test_throws DomainError MultivariateBlackScholesProcess(bs_1, bs_2, 1.5)
        @test_throws DomainError MultivariateBlackScholesProcess([1.0 0.5; 0.4 1.0], bs_1, bs_2) # not symmetric
        @test_throws DomainError MultivariateBlackScholesProcess([2.0 0.5; 0.5 2.0], bs_1, bs_2) # a covariance
        @test_throws DomainError MultivariateBlackScholesProcess((0.2, 0.3, 0.2), (0.9, 0.9, -0.9)) # not positive definite
        @test_throws DomainError MultivariateBlackScholesProcess((0.2, -0.3), (0.5,))
        @test_throws DimensionMismatch MultivariateBlackScholesProcess((0.2, 0.3), (0.5, 0.1))
        @test_throws DimensionMismatch MultivariateBlackScholesProcess(ρ_4, bs_1, bs_2)
        @test_throws DimensionMismatch pricer(model_4, (und_1, und_2), rfCurve, mc_small, EuropeanOptionND(T, K))
        @test_throws ArgumentError "ENJ" → model_4
    end

    # one component is Black-Scholes, path for path
    @testset "one component, $(nameof(typeof(sampling))), $(nameof(typeof(rate.r)))" for sampling in samplings, rate in (rfCurve, curve)
        config = MonteCarloConfiguration(Nsim_small, Nstep_small; sampling = sampling)
        @test only(paths(MultivariateBlackScholesProcess(bs_1), (und_1,), rate, config)) == paths(bs_1, und_1, rate, config)
    end

    @testset "joint law of the increments, $(nameof(typeof(sampling)))" for sampling in samplings
        config = MonteCarloConfiguration(50_000, 2; sampling = sampling)
        unds = (und_1, und_2, und_1, und_2)
        S = @inferred paths(model_4, unds, rfCurve, config)
        first_half, second_half = map(s -> log_returns(s, 1, 2), S), map(s -> log_returns(s, 2, 3), S)
        # five standard errors of a sample correlation, 1 / √n: with antithetic variates n is the number of pairs
        toll = 5 / sqrt(sampling isa FMC.AntitheticMC ? config.Nsim / 2 : config.Nsim)
        # over each step the correlation is ρ and the standard deviation σ √dt
        for increments in (first_half, second_half)
            @test maximum(abs, cor(reduce(hcat, increments)) - ρ_4) < toll
            @test map(std, increments) ≈ collect(model_4.σ) .* sqrt(T / 2) rtol = 0.02
        end
        # and the increments of the two steps are independent, within a component and across: the copulas fail here (#23)
        @test maximum(abs, cor(reduce(hcat, first_half), reduce(hcat, second_half))) < toll
        # the discounted prices, dividends included, are martingales
        for (s, u) in zip(S, unds), (j, t) in ((2, T / 2), (3, T))
            @test sum(s[:, j]) / config.Nsim ≈ u.S0 * exp((r - u.d) * t) rtol = 0.01
        end
    end

    # Margrabe: the second asset is the numeraire, so an exchange option is a Black-Scholes call of volatility
    # √(σ₁² + σ₂² - 2 ρ σ₁ σ₂), the dividend of the second asset being the rate
    @testset "exchange option, ρ = $ρ" for ρ in (-0.5, 0.0, 0.8)
        config = MonteCarloConfiguration(2^16, 1; sampling = FMC.SobolMC())
        reference(x) = blsprice(S0, 90.0, 0.0, T, sqrt(x[1]^2 + x[2]^2 - 2 * x[3] * x[1] * x[2]), 0.01)
        function exchange(x)
            S_1, S_2 = paths(MultivariateBlackScholesProcess((x[1], x[2]), (x[3],)), (und_1, und_2), rfCurve, config)
            return exp(-r * T) * sum(max.(S_1[:, end] .- S_2[:, end], 0)) / config.Nsim
        end
        x = [0.2, 0.3, ρ]
        @test exchange(x) ≈ reference(x) rtol = 1e-3
        # the derivatives in the volatilities and in the correlation
        @test ForwardDiff.gradient(exchange, x) ≈ ForwardDiff.gradient(reference, x) rtol = 5e-3
    end

    # Path-dependent payoffs on a component have the price of the single name: what the copulas cannot do
    @testset "path-dependent payoffs on a component" begin
        market = ("A", "B") → (MultivariateBlackScholesProcess(bs_1, bs_2, 0.7), (und_1, und_2))
        for payoff_ in (AsianFixedStrikeOption(T, K), BarrierOptionDownOut(T, 90.0, 75.0), AmericanOption(T, 90.0, false))
            price = pricer(market, rfCurve, mc, "B" → payoff_)
            half_width = 4 * sqrt(2 * variance(bs_2, und_2, rfCurve, mc, payoff_) / Nsim)
            @test abs(price - pricer(bs_2, und_2, rfCurve, MonteCarloConfiguration(Nsim, Nstep; seed = 7), payoff_)) < half_width
        end
    end
end
