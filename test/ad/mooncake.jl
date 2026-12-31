include("../testutils.jl")
include("../plan_method.jl")
using Mooncake, ForwardDiff, Random

@testset "Mooncake" begin
    mc_xo = MonteCarloConfiguration(100, Nstep_small; rng = Xoshiro())

    @testset "curves from vectors (#109)" begin
        # curves built from vectors inside the function: one dynamic dispatch on the number of nodes, then static code (#109)
        times = [0.0, 0.5, 1.0, 2.0]
        curve_cases = (x -> FinancialMonteCarlo.integral(RateCurve(x, 2.0), 0.7), x -> FinancialMonteCarlo.integral(RateCurve(x, times), 1.3), x -> FinancialMonteCarlo.integral(RateCurve([0.01, 0.02, 0.03, 0.02], x), 1.3), x -> FinancialMonteCarlo.integral(ImpliedCurve(x, [0.5, 1.0, 2.0, 3.0]), 1.7), x -> FinancialMonteCarlo.integral(Underlying(S0, RateCurve(x, 2.0)).d, 0.7))
        x_cases = ([0.01, 0.02, 0.03, 0.02], [0.01, 0.02, 0.03, 0.02], [0.0, 0.4, 1.1, 2.0], [0.01, 0.012, 0.015, 0.02], [0.01, 0.02, 0.03, 0.02])
        @testset "case $k" for (k, (f, x)) in enumerate(zip(curve_cases, x_cases))
            g_ref = ForwardDiff.gradient(f, x)
            cache = Mooncake.prepare_gradient_cache(f, x)
            @test Mooncake.value_and_gradient!!(cache, f, x)[2][2] ≈ g_ref rtol = 1e-10
            forward = Mooncake.prepare_derivative_cache(f, x)
            @test [Mooncake.value_and_derivative!!(forward, (f, Mooncake.zero_tangent(f)), (x, Float64.(1:4 .== i)))[2] for i = 1:4] ≈ g_ref rtol = 1e-10
        end
    end

    @testset "Kou European call: gradient matches ForwardDiff" begin
        # x = [S0, σ, λ, p, λ₊, λ₋, r, d, T]
        x0 = [S0, sigma, 5.0, 0.3, 30.0, 20.0, r, d, T]
        f(x) = pricer(KouProcess(x[2], x[3], x[4], x[5], x[6]), Underlying(x[1], x[8]), ZeroRate(x[7]), mc_xo, EuropeanOption(x[9], K))
        cache = Mooncake.prepare_gradient_cache(f, x0)
        price, (_, g) = Mooncake.value_and_gradient!!(cache, f, x0)
        @test price ≈ f(x0)
        @test g ≈ ForwardDiff.gradient(f, x0) rtol = 1e-8
        @test 0 < g[1] < 1 # delta
        @test g[2] > 0 # vega
    end

    @testset "two-leg position built inside the function (#36)" begin
        f(x) = pricer(BlackScholesProcess(x[2]), Underlying(x[1], d), ZeroRate(r), mc_xo, 2 * EuropeanOption(T, x[3]) - EuropeanOption(T, x[3], false))
        x0 = [S0, sigma, K]
        cache = Mooncake.prepare_gradient_cache(f, x0)
        _, (_, g) = Mooncake.value_and_gradient!!(cache, f, x0)
        @test g ≈ ForwardDiff.gradient(f, x0) rtol = 1e-8
    end

    @testset "a surface of options (#83, #120)" begin
        # the surface of test/metrics/surfaces.jl, whose ForwardDiff gradient is checked there against the smiles
        surface = EuropeanOptionSurface([0.25, 0.5, 1.0], [[90.0, 100.0], [80.0, 100.0, 120.0], [100.0]], [[false, true], [false, true, true], [true]])
        f(x) = sum(pricer(BlackScholesProcess(x[2]), Underlying(x[1], d), ZeroRate(x[3]), mc_xo, surface))
        x0 = [S0, sigma, r]
        cache = Mooncake.prepare_gradient_cache(f, x0)
        @test Mooncake.value_and_gradient!!(cache, f, x0)[2][2] ≈ ForwardDiff.gradient(f, x0) rtol = 1e-8
    end

    @testset "through a plan (#94)" begin
        # the default plan, and a method with a plan of its own, whose structure has no tangent
        option = EuropeanOption(T, K)
        @testset "$(nameof(typeof(method)))" for method in (mc_xo, MidpointMethod(2_000))
            plan = init(method, BlackScholesProcess(sigma), und, rfCurve)
            on_plan(σ) = solve(with_model(plan, BlackScholesProcess(σ)), option)
            ref = ForwardDiff.derivative(σ -> pricer(BlackScholesProcess(σ), und, rfCurve, method, option), sigma)
            cache = Mooncake.prepare_gradient_cache(on_plan, sigma)
            @test Mooncake.value_and_gradient!!(cache, on_plan, sigma)[2][2] ≈ ref rtol = 1e-10
            forward = Mooncake.prepare_derivative_cache(on_plan, sigma)
            @test Mooncake.value_and_derivative!!(forward, (on_plan, Mooncake.zero_tangent(on_plan)), (sigma, 1.0))[2] ≈ ref rtol = 1e-10
        end
    end

    @testset "the rules of the kernels: reverse and forward mode match ForwardDiff" begin
        # every kernel with a rule in the extension (bm_step!, exp_paths!, affine_carry!, add_carry!, heston_step!,
        # lnm_step!, add_jump_sizes!, path_range), antithetic, with a rate curve and three payoffs on the same paths
        x0 = [S0, sigma, r, d]
        mc_anti_xo = MonteCarloConfiguration(200, Nstep_small; sampling = AntitheticMC(), rng = Xoshiro())
        legs = EuropeanOption(T, K) + AsianFixedStrikeOption(T, K) + BarrierOptionDownOut(T, K, 85.0)
        models = (x -> BlackScholesProcess(x[2]), x -> BachelierProcess(100 * x[2]), x -> HestonProcess(0.5, x[2], 0.0, 2.0, -0.7, 0.04), x -> KouProcess(x[2], 3.0, 0.3, 30.0, 20.0), x -> MertonProcess(x[2], 3.0, -0.05, 0.1), x -> LogNormalMixture((x[2], 0.3), (0.5,)), x -> ShiftedProcess(BlackScholesProcess(x[2]), 0.2))
        @testset "model $k" for (k, build) in enumerate(models)
            f(x) = pricer(build(x), Underlying(x[1], x[4]), ZeroRate(RateCurve([x[3], 2 * x[3]], T)), mc_anti_xo, legs)
            g_ref = ForwardDiff.gradient(f, x0)
            cache = Mooncake.prepare_gradient_cache(f, x0)
            _, (_, g) = Mooncake.value_and_gradient!!(cache, f, x0)
            @test g ≈ g_ref rtol = 1e-10
            forward = Mooncake.prepare_derivative_cache(f, x0)
            @test [Mooncake.value_and_derivative!!(forward, (f, Mooncake.zero_tangent(f)), (x0, Float64.(1:4 .== i)))[2] for i = 1:4] ≈ g_ref rtol = 1e-10
        end
    end

    @testset "Float32: the normals drawn by blocks have a rule (D-037)" begin
        x0 = Float32[S0, sigma, r, d]
        @testset "$(nameof(typeof(sampling)))" for sampling in (FinancialMonteCarlo.StandardMC(), AntitheticMC())
            config = MonteCarloConfiguration(200, Nstep_small; sampling)
            f(x) = pricer(HestonProcess(0.5f0, x[2], 0.0f0, 2.0f0, -0.7f0, 0.04f0), Underlying(x[1], x[4]), ZeroRate(x[3]), config, EuropeanOption(1.0f0, 100.0f0))
            g_ref = ForwardDiff.gradient(f, x0)
            _, (_, g) = Mooncake.value_and_gradient!!(Mooncake.prepare_gradient_cache(f, x0), f, x0)
            @test g isa Vector{Float32}
            @test g ≈ g_ref rtol = 1e-3
            forward = Mooncake.prepare_derivative_cache(f, x0)
            @test [Mooncake.value_and_derivative!!(forward, (f, Mooncake.zero_tangent(f)), (x0, Float32.(1:4 .== i)))[2] for i = 1:4] ≈ g_ref rtol = 1e-3
        end
    end

    @testset "correlated Black-Scholes: a basket and a payoff of a component (#86)" begin
        # x = [S_1, σ_1, σ_2, ρ, r]: the correlated steps are one bm_step! per normal, so its rule covers them
        x0 = [S0, 0.2, 0.3, 0.5, r]
        und_2 = Underlying(90.0)
        @testset "$(nameof(typeof(sampling)))" for sampling in (AntitheticMC(), SobolMC())
            mc_nd = MonteCarloConfiguration(128, Nstep_small; sampling = sampling, rng = Xoshiro())
            function f(x)
                model, unds = MultivariateBlackScholesProcess((x[2], x[3]), (x[4],)), (Underlying(x[1], d), und_2)
                FinancialMonteCarlo.set_seed!(mc_nd)
                S = simulate(model, unds, ZeroRate(x[5]), mc_nd, T)
                return sum(payoff(S, EuropeanOptionND(T, 190.0), ZeroRate(x[5]), mc_nd)) + sum(payoff(S[2], AsianFixedStrikeOption(T, 90.0), ZeroRate(x[5]), mc_nd))
            end
            g_ref = ForwardDiff.gradient(f, x0)
            cache = Mooncake.prepare_gradient_cache(f, x0)
            @test Mooncake.value_and_gradient!!(cache, f, x0)[2][2] ≈ g_ref rtol = 1e-10
            forward = Mooncake.prepare_derivative_cache(f, x0)
            @test [Mooncake.value_and_derivative!!(forward, (f, Mooncake.zero_tangent(f)), (x0, Float64.(1:5 .== i)))[2] for i = 1:5] ≈ g_ref rtol = 1e-10
        end
    end

    @testset "SobolMC: the points have a rule (#97)" begin
        # Sobol.next! bitcasts integers to floats: the point is drawn by the primal, with a zero tangent
        x0 = [S0, sigma, r, d]
        mc_sobol = MonteCarloConfiguration(128, Nstep_small; sampling = SobolMC())
        legs = EuropeanOption(T, K) + AsianFixedStrikeOption(T, K)
        models = (x -> BlackScholesProcess(x[2]), x -> HestonProcess(0.5, x[2], 0.0, 2.0, -0.7, 0.04), x -> KouProcess(x[2], 3.0, 0.3, 30.0, 20.0), x -> MertonProcess(x[2], 3.0, -0.05, 0.1), x -> LogNormalMixture((x[2], 0.3), (0.5,)), x -> VarianceGammaProcess(x[2], 0.1, 0.2))
        @testset "model $k" for (k, build) in enumerate(models)
            f(x) = pricer(build(x), Underlying(x[1], x[4]), ZeroRate(x[3]), mc_sobol, legs)
            g_ref = ForwardDiff.gradient(f, x0)
            cache = Mooncake.prepare_gradient_cache(f, x0)
            price, (_, g) = Mooncake.value_and_gradient!!(cache, f, x0)
            @test price ≈ f(x0)
            @test g ≈ g_ref rtol = 1e-10
            forward = Mooncake.prepare_derivative_cache(f, x0)
            @test [Mooncake.value_and_derivative!!(forward, (f, Mooncake.zero_tangent(f)), (x0, Float64.(1:4 .== i)))[2] for i = 1:4] ≈ g_ref rtol = 1e-10
        end
    end

    @testset "early exercise: the exercise times are constants (#155)" begin
        # x = [S0, σ, r, K]: the derivative is that of the discounted payout at fixed exercise times
        f(x) = sum(option -> pricer(BlackScholesProcess(x[2]), Underlying(x[1], d), ZeroRate(x[3]), mc_xo, option), (AmericanOption(T, x[4], false), BermudanOption([T / 2, T], x[4], false)))
        x0 = [S0, sigma, r, 1.05 * K]
        g_ref = ForwardDiff.gradient(f, x0)
        cache = Mooncake.prepare_gradient_cache(f, x0)
        @test Mooncake.value_and_gradient!!(cache, f, x0)[2][2] ≈ g_ref rtol = 1e-10
        forward = Mooncake.prepare_derivative_cache(f, x0)
        @test [Mooncake.value_and_derivative!!(forward, (f, Mooncake.zero_tangent(f)), (x0, Float64.(1:4 .== i)))[2] for i = 1:4] ≈ g_ref rtol = 1e-10
    end

    @testset "a surface built inside the function (#155)" begin
        # its validation compares the offsets of the ragged arrays with a foreigncall, which Mooncake does not trace
        f(x) = sum(EuropeanOptionSurface(x[1:2], [x[3:4], x[5:5]], [[true, false], [true]]).T) + x[3]^2
        x0 = [0.5, 1.0, 90.0, 110.0, 100.0]
        cache = Mooncake.prepare_gradient_cache(f, x0)
        @test Mooncake.value_and_gradient!!(cache, f, x0)[2][2] ≈ [1, 1, 180, 0, 0]
    end

    @testset "default rng: seeding has a rule, refills go through" begin
        # 2000 paths draw past the 1002 numbers cached by the MersenneTwister.
        x0 = [S0, sigma, r, d]
        mc_default = MonteCarloConfiguration(2000, Nstep_small)
        f(x) = pricer(BlackScholesProcess(x[2]), Underlying(x[1], x[4]), ZeroRate(x[3]), mc_default, EuropeanOption(T, K))
        cache = Mooncake.prepare_gradient_cache(f, x0)
        _, (_, g) = Mooncake.value_and_gradient!!(cache, f, x0)
        @test g ≈ ForwardDiff.gradient(f, x0) rtol = 1e-10
    end
end
