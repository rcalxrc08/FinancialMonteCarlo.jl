include("../testutils.jl")

@testset "Sobol quasi Monte Carlo" begin
    mc_sobol = MonteCarloConfiguration(Nsim, Nstep; sampling = SobolMC())

    # sobol_skip! sets the state in closed form: the same state, and points, as Sobol.skip drawing every skipped point
    @testset "skip in closed form, dimension $dim" for dim in (1, 2, 7, 100)
        Sobol = FinancialMonteCarlo.Sobol
        for n in (0, 1, 2, 3, 8, 1023, 1024, 409_600)
            reference, fast = Sobol.SobolSeq(dim), Sobol.SobolSeq(dim)
            skip(reference, n)
            FinancialMonteCarlo.sobol_skip!(fast, n)
            @test (fast.x, fast.b, fast.n) == (reference.x, reference.b, reference.n)
            @test all(Sobol.next!(fast) == Sobol.next!(reference) for _ = 1:50)
        end
    end

    # AS241 against StatsFuns' norminvcdf on the central range, both tails and the far tail (r > 5) (#96)
    @testset "normal quantiles, $T" for T in (Float64, Float32)
        u = T[1e-300, 1e-20, 1e-12, 1e-5, 0.01, 0.07, 0.074, 0.076, 0.3, 0.5, 0.7, 0.924, 0.926, 0.99, 1-1e-5, 1-1e-12]
        u = T == Float32 ? filter(x -> 0 < x < 1, unique(u)) : u
        u = [u; T.(range(0.001, 0.999, length = 1001))]
        z = FinancialMonteCarlo.normal_quantiles!(similar(u), u)
        @test eltype(z) == T
        @test all(@. abs(z - FinancialMonteCarlo.norminvcdf(u)) <= 32 * eps(max(abs(z), one(T))))
    end

    # The table of the number of jumps ends where the tail is below sqrt(eps): in Float32 about 1 path in 3000 has more, and draws them from the generator
    @testset "more jumps than the table, Float32" begin
        λ, μ, δ = 1.5, -0.1, 0.15
        # Merton's series: n jumps give a lognormal law
        m = exp(μ + δ^2 / 2) - 1
        call = sum(0:40) do n
            weight = exp(n * log(λ * (1 + m) * T) - λ * (1 + m) * T - sum(log, 1:n; init = 0.0))
            weight * blsprice(S0, K, r - λ * m + n * log(1 + m) / T, T, sqrt(sigma^2 + n * δ^2 / T), d)
        end
        mc32 = MonteCarloConfiguration(2^16, 1; sampling = SobolMC())
        price = pricer(MertonProcess(Float32(sigma), Float32(λ), Float32(μ), Float32(δ)), Underlying(Float32(S0), Float32(d)), ZeroRate(Float32(r)), mc32, EuropeanOption(Float32(T), Float32(K)))
        @test price isa Float32
        @test abs(price - call) < 0.02
    end

    # the kernels of any other number type: the same points as Float64. The quantile of some BigFloat never returned (JuliaMath/SpecialFunctions.jl#557)
    @testset "BigFloat, $(nameof(typeof(model(1.0))))" for model in (F -> BlackScholesProcess(oftype(F, sigma)), F -> MertonProcess(oftype(F, sigma), oftype(F, 1.5), oftype(F, -0.1), oftype(F, 0.15)))
        price(F) = pricer(model(one(F)), Underlying(F(S0), F(d)), ZeroRate(F(r)), MonteCarloConfiguration(Nsim_small, Nstep_small; sampling = SobolMC()), EuropeanOption(F(T), F(K)))
        @test price(BigFloat) isa BigFloat
        @test abs(price(BigFloat) - price(Float64)) < 1e-10
    end

    @testset "Black-Scholes" begin
        model = BlackScholesProcess(sigma)
        payoffs = merge(standard_payoffs(), (binary_eu = BinaryEuropeanOption(T, K),))
        check_prices(model, und, rfCurve, mc_sobol, payoffs, BS_CALL_REF; toll = 0.8)
        model_curve = BlackScholesProcess(sigma)
        @test isfinite(pricer(model_curve, Underlying(S0, RateCurve([0.009999, 0.01], T)), rfCurve, mc_sobol, Forward(T)))
    end

    @testset "Heston" begin
        model = HestonProcess(sigma, 0.2, 0.01, 0.01, 0.0, 0.03)
        heston_ref = (fwd = 98.8790717426047, eu = 7.9813557592924, barrier = 7.006564636309922, asian_float = 4.242256952013707)
        check_prices(model, und, rfCurve, mc_sobol, standard_payoffs(), heston_ref; toll = 0.8)
        @test isfinite(pricer(model, und, ZeroRate(ImpliedCurve([0.01], [0.5])), mc_sobol, Forward(T)))
        # a flat rate curve gives the same forward as the scalar rate
        @test abs(pricer(model, und, ZeroRate(RateCurve([r, r, r], T)), mc_sobol, Forward(T)) - S0 * exp(-d * T)) < 0.2
    end

    @testset "Variance Gamma" begin
        model = VarianceGammaProcess(sigma, 0.01, 0.03)
        vg_ref = (fwd = 99.09861035102614, eu = 8.368903690692187, barrier = 7.469024475794258, asian_float = 4.779663836736272)
        check_prices(model, und, rfCurve, mc_sobol, standard_payoffs(), vg_ref; toll = 0.8)
        model_curve = VarianceGammaProcess(sigma, 0.01, 0.03)
        @test abs(pricer(model_curve, Underlying(S0, RateCurve([0.009999, 0.01], T)), rfCurve, mc_sobol, Forward(T)) - vg_ref.fwd) < 0.8
    end
end
