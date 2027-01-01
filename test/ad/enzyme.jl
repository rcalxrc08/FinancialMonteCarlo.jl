include("../testutils.jl")
include("../plan_method.jl")
using Enzyme, ForwardDiff, Random

@testset "Enzyme" begin
    @testset "curves from vectors (#109)" begin
        # curves built from vectors inside the function: one dynamic dispatch on the number of nodes, then static code (#109)
        times = [0.0, 0.5, 1.0, 2.0]
        curve_cases = (x -> FinancialMonteCarlo.integral(RateCurve(x, 2.0), 0.7), x -> FinancialMonteCarlo.integral(RateCurve(x, times), 1.3), x -> FinancialMonteCarlo.integral(RateCurve([0.01, 0.02, 0.03, 0.02], x), 1.3), x -> FinancialMonteCarlo.integral(ImpliedCurve(x, [0.5, 1.0, 2.0, 3.0]), 1.7), x -> FinancialMonteCarlo.integral(Underlying(S0, RateCurve(x, 2.0)).d, 0.7))
        x_cases = ([0.01, 0.02, 0.03, 0.02], [0.01, 0.02, 0.03, 0.02], [0.0, 0.4, 1.1, 2.0], [0.01, 0.012, 0.015, 0.02], [0.01, 0.02, 0.03, 0.02])
        @testset "case $k" for (k, (f, x)) in enumerate(zip(curve_cases, x_cases))
            g_ref = ForwardDiff.gradient(f, x)
            @test Enzyme.gradient(Enzyme.Reverse, Enzyme.Const(f), x)[1] ≈ g_ref rtol = 1e-10
            @test collect(Enzyme.gradient(Enzyme.Forward, Enzyme.Const(f), x)[1]) ≈ g_ref rtol = 1e-10
        end
    end

    @testset "Kou European call: gradient matches ForwardDiff" begin
        # The default MersenneTwister: its scalar draws (jump times and sizes) are inactive in the extension.
        # x = [S0, σ, λ, p, λ₊, λ₋, r, d, T]
        x0 = [S0, sigma, 5.0, 0.3, 30.0, 20.0, r, d, T]
        mc_kou = MonteCarloConfiguration(100, Nstep_small)
        f(x) = pricer(KouProcess(x[2], x[3], x[4], x[5], x[6]), Underlying(x[1], x[8]), ZeroRate(x[7]), mc_kou, EuropeanOption(x[9], K))
        g_ref = ForwardDiff.gradient(f, x0)
        g = Enzyme.gradient(Enzyme.Reverse, Enzyme.Const(f), x0)[1]
        @test g ≈ g_ref rtol = 1e-8
        @test collect(Enzyme.gradient(Enzyme.Forward, Enzyme.Const(f), x0)[1]) ≈ g_ref rtol = 1e-8
        @test 0 < g[1] < 1 # delta
        @test g[2] > 0 # vega
    end

    @testset "two-leg position and a surface built inside the function (#36, #40, #83)" begin
        mc_xo = MonteCarloConfiguration(200, Nstep_small; rng = Xoshiro())
        f(x) = pricer(BlackScholesProcess(x[2]), Underlying(x[1], d), ZeroRate(r), mc_xo, 2 * EuropeanOption(T, x[3]) - EuropeanOption(T, x[3], false))
        x0 = [S0, sigma, K]
        # on Julia 1.10 Enzyme cannot prove statically that the integer weights stored next to the active payoffs are
        # inactive, and asks for runtime activity
        mode = VERSION < v"1.11" ? Enzyme.set_runtime_activity(Enzyme.Reverse) : Enzyme.Reverse
        @test Enzyme.gradient(mode, Enzyme.Const(f), x0)[1] ≈ ForwardDiff.gradient(f, x0) rtol = 1e-10
        # a surface of options (#83, #120), that of test/metrics/surfaces.jl, whose ForwardDiff gradient is checked there
        # against the smiles; the constant smiles next to the active prices also need runtime activity on Julia 1.10
        surface = EuropeanOptionSurface([0.25, 0.5, 1.0], [[90.0, 100.0], [80.0, 100.0, 120.0], [100.0]], [[false, true], [false, true, true], [true]])
        f_surface(x) = sum(pricer(BlackScholesProcess(x[2]), Underlying(x[1], d), ZeroRate(x[3]), mc_xo, surface))
        x1 = [S0, sigma, r]
        @test Enzyme.gradient(mode, Enzyme.Const(f_surface), x1)[1] ≈ ForwardDiff.gradient(f_surface, x1) rtol = 1e-8
    end

    @testset "through a plan (#94)" begin
        # the default plan, and a method with a plan of its own: its structure is constant (inactive_type), without
        # runtime activity; the plan given as a constant or built inside the function
        option = EuropeanOption(T, K)
        reference = ForwardDiff.derivative(σ -> pricer(BlackScholesProcess(σ), und, rfCurve, mc_small, option), sigma)
        cases = ((mc_small, reference), (MidpointMethod(2_000), ForwardDiff.derivative(σ -> pricer(BlackScholesProcess(σ), und, rfCurve, MidpointMethod(2_000), option), sigma)))
        @testset "$(nameof(typeof(method)))" for (method, ref) in cases
            plan = init(method, BlackScholesProcess(sigma), und, rfCurve)
            on_plan(σ, plan) = solve(with_model(plan, BlackScholesProcess(σ)), option)
            from_scratch(σ) = solve(init(method, BlackScholesProcess(σ), und, rfCurve), option)
            @test Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(on_plan), Enzyme.Active, Enzyme.Active(sigma), Enzyme.Const(plan))[1][1] ≈ ref rtol = 1e-10
            @test Enzyme.autodiff(Enzyme.Forward, Enzyme.Const(on_plan), Enzyme.Duplicated(sigma, 1.0), Enzyme.Const(plan))[1] ≈ ref rtol = 1e-10
            @test Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(from_scratch), Enzyme.Active, Enzyme.Active(sigma))[1][1] ≈ ref rtol = 1e-10
        end
    end

    @testset "the rules of the kernels: reverse and forward mode match ForwardDiff" begin
        # every kernel with a rule in the extension (bm_step!, exp_paths!, affine_carry!, add_carry!, heston_step!,
        # lnm_step!, add_jump_sizes!, path_range), antithetic, with a rate curve and three payoffs on the same paths
        x0 = [S0, sigma, r, d]
        mc_anti_xo = MonteCarloConfiguration(200, Nstep_small; sampling = AntitheticMC(), rng = Xoshiro())
        # the three payoffs priced one by one: a position of payoffs of different types holds them in an abstract vector,
        # which Enzyme does not differentiate (#65)
        legs = (EuropeanOption(T, K), AsianFixedStrikeOption(T, K), BarrierOptionDownOut(T, K, 85.0))
        models = (x -> BlackScholesProcess(x[2]), x -> BachelierProcess(100 * x[2]), x -> HestonProcess(0.5, x[2], 0.0, 2.0, -0.7, 0.04), x -> KouProcess(x[2], 3.0, 0.3, 30.0, 20.0), x -> MertonProcess(x[2], 3.0, -0.05, 0.1), x -> LogNormalMixture((x[2], 0.3), (0.5,)), x -> ShiftedProcess(BlackScholesProcess(x[2]), 0.2))
        @testset "model $k" for (k, build) in enumerate(models)
            f(x) = sum(leg -> pricer(build(x), Underlying(x[1], x[4]), ZeroRate(RateCurve([x[3], 2 * x[3]], T)), mc_anti_xo, leg), legs)
            g_ref = ForwardDiff.gradient(f, x0)
            @test Enzyme.gradient(Enzyme.Reverse, Enzyme.Const(f), x0)[1] ≈ g_ref rtol = 1e-10
            @test collect(Enzyme.gradient(Enzyme.Forward, Enzyme.Const(f), x0)[1]) ≈ g_ref rtol = 1e-10
        end
    end

    @testset "forward mode: the rule of exp_paths!, one direction and runtime activity (D-036)" begin
        # the spot, the volatility and the strike active in turn, the others constant, in both types: the paths have no derivative in the strike
        @testset "$P" for (P, rtol) in ((Float64, 1e-10), (Float32, 1.0f-3))
            config = MonteCarloConfiguration(200, Nstep_small; rng = Xoshiro())
            f(s0, σ, k) = pricer(BlackScholesProcess(σ), Underlying(s0, P(d)), ZeroRate(P(r)), config, EuropeanOption(P(T), k))
            s0, σ, k = P(S0), P(sigma), P(K)
            delta, vega, in_strike = ForwardDiff.derivative(s -> f(s, σ, k), s0), ForwardDiff.derivative(v -> f(s0, v, k), σ), ForwardDiff.derivative(x -> f(s0, σ, x), k)
            for mode in (Enzyme.Forward, Enzyme.set_runtime_activity(Enzyme.Forward))
                @test Enzyme.autodiff(mode, Enzyme.Const(f), Enzyme.Duplicated(s0, one(P)), Enzyme.Const(σ), Enzyme.Const(k))[1] ≈ delta rtol = rtol
                @test Enzyme.autodiff(mode, Enzyme.Const(f), Enzyme.Const(s0), Enzyme.Duplicated(σ, one(P)), Enzyme.Const(k))[1] ≈ vega rtol = rtol
                @test Enzyme.autodiff(mode, Enzyme.Const(f), Enzyme.Const(s0), Enzyme.Const(σ), Enzyme.Duplicated(k, one(P)))[1] ≈ in_strike rtol = rtol
            end
        end
    end

    @testset "Float32: the normals drawn by blocks have a rule (D-037)" begin
        x0 = Float32[S0, sigma, r, d]
        @testset "$(nameof(typeof(sampling)))" for sampling in (FinancialMonteCarlo.StandardMC(), AntitheticMC())
            config = MonteCarloConfiguration(200, Nstep_small; sampling)
            f(x) = pricer(HestonProcess(0.5f0, x[2], 0.0f0, 2.0f0, -0.7f0, 0.04f0), Underlying(x[1], x[4]), ZeroRate(x[3]), config, EuropeanOption(1.0f0, 100.0f0))
            g_ref = ForwardDiff.gradient(f, x0)
            @test Enzyme.gradient(Enzyme.Reverse, Enzyme.Const(f), x0)[1] ≈ g_ref rtol = 1e-3
            @test collect(Enzyme.gradient(Enzyme.Forward, Enzyme.Const(f), x0)[1]) ≈ g_ref rtol = 1e-3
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
            @test Enzyme.gradient(Enzyme.Reverse, Enzyme.Const(f), x0)[1] ≈ g_ref rtol = 1e-10
            @test collect(Enzyme.gradient(Enzyme.Forward, Enzyme.Const(f), x0)[1]) ≈ g_ref rtol = 1e-10
        end
    end

    @testset "models on a dividend curve, without runtime activity (#79)" begin
        # the nodes of a Curve are SVectors: an Underlying on a curve is isbits, so a model built from active parameters
        # and passed with it holds no constant heap memory next to the active numbers (EnzymeRuntimeActivityError with
        # Vector nodes)
        underlying = Underlying(S0, ImpliedCurve([0.01, 0.012, 0.015], [0.5, 1.0, 2.0]))
        @noinline escape(m, u) = m.σ * u.S0 # the model escapes into a call, as in every pricer
        f_one(x) = escape(BlackScholesProcess(x[1]), underlying)
        @test Enzyme.gradient(Enzyme.Reverse, Enzyme.Const(f_one), [sigma])[1] ≈ [S0]
        # nested models rebuilt by with_parameters, as FinancialCalibrator's vol_errors does
        shifted = ShiftedProcess(LogNormalMixture((0.2, 0.3), (0.6,)), 0.1)
        @noinline escape_mixture(m, u) = m.model.η[1] * u.S0 + m.model.λ[1] * m.α
        f_nested(x) = escape_mixture(with_parameters(shifted, x), underlying)
        x0 = FinancialMonteCarlo.parameter_vector(get_parameters(shifted))
        @test Enzyme.gradient(Enzyme.Reverse, Enzyme.Const(f_nested), x0)[1] ≈ ForwardDiff.gradient(f_nested, x0) rtol = 1e-12
        # a price on the curve
        mc_xo = MonteCarloConfiguration(500, Nstep_small; rng = Xoshiro())
        f_price(x) = pricer(BlackScholesProcess(x[2]), Underlying(x[1], underlying.d), ZeroRate(x[3]), mc_xo, EuropeanOption(T, K))
        x1 = [S0, sigma, r]
        @test Enzyme.gradient(Enzyme.Reverse, Enzyme.Const(f_price), x1)[1] ≈ ForwardDiff.gradient(f_price, x1) rtol = 1e-10
    end

    @testset "early exercise: the exercise times are constants (#155)" begin
        # x = [S0, σ, r, K]: the derivative is that of the discounted payout at fixed exercise times
        mc_xo = MonteCarloConfiguration(200, Nstep_small; rng = Xoshiro())
        f(x) = sum(option -> pricer(BlackScholesProcess(x[2]), Underlying(x[1], d), ZeroRate(x[3]), mc_xo, option), (AmericanOption(T, x[4], false), BermudanOption([T / 2, T], x[4], false)))
        x0 = [S0, sigma, r, 1.05 * K]
        g_ref = ForwardDiff.gradient(f, x0)
        @test Enzyme.gradient(Enzyme.Reverse, Enzyme.Const(f), x0)[1] ≈ g_ref rtol = 1e-10
        @test collect(Enzyme.gradient(Enzyme.Forward, Enzyme.Const(f), x0)[1]) ≈ g_ref rtol = 1e-10
    end

    @testset "the rate alone in a Heston model" begin
        # the paths have a derivative and the variance has none
        mc_xo = MonteCarloConfiguration(50, Nstep_small; rng = Xoshiro())
        f(x) = pricer(HestonProcess(0.3, 0.2, 0.0, 2.0, -0.5, 0.04), Underlying(S0, d), ZeroRate(x[1]), mc_xo, EuropeanOption(T, K))
        g_ref = ForwardDiff.gradient(f, [r])
        @test Enzyme.gradient(Enzyme.Reverse, Enzyme.Const(f), [r])[1] ≈ g_ref rtol = 1e-10
        @test Enzyme.gradient(Enzyme.set_runtime_activity(Enzyme.Reverse), Enzyme.Const(f), [r])[1] ≈ g_ref rtol = 1e-10
    end

    @testset "rules on an array that is constant only at run time" begin
        # With set_runtime_activity it comes to a rule with itself as its shadow: the rule must not write there (the data of the caller), nor read
        # an adjoint from it. p = [volatility, drift]; the array is the data x, or a buffer that depends on p.
        pick(constant, x, buffer) = constant ? x : buffer
        function read_by_the_step(p, x, constant)
            path = zeros(eltype(p), length(x))
            FinancialMonteCarlo.bm_step!(path, zero(path), p[2], p[1], pick(constant, x, fill(p[1], length(x)))::typeof(path))
            return sum(abs2, path)
        end
        function written_by_the_step(p, x, constant)
            path = zeros(eltype(p), length(x))
            FinancialMonteCarlo.bm_step!(pick(constant, x, path)::typeof(path), zero(path), p[2], p[1], fill(p[1], length(x)))
            return p[1] * p[2] + sum(abs2, path)
        end
        p, normals = [0.3, 0.1], [0.5, -1.0, 2.0]
        reverse_mode = Enzyme.set_runtime_activity(Enzyme.Reverse)
        @testset "$f, constant = $constant" for f in (read_by_the_step, written_by_the_step), constant in (true, false)
            x = copy(normals)
            g_ref = ForwardDiff.gradient(q -> f(q, x .+ zero(eltype(q)), constant), p)
            @test Enzyme.gradient(reverse_mode, f, p, Enzyme.Const(x), Enzyme.Const(constant))[1] ≈ g_ref rtol = 1e-12
            expected = f === written_by_the_step && constant ? fill(p[2] + p[1]^2, 3) : normals
            @test x ≈ expected rtol = 1e-14
        end
    end

    @testset "Black-Scholes, Xoshiro" begin
        x0 = [S0, sigma, r, d]
        mc_xo = MonteCarloConfiguration(2000, Nstep_small; rng = Xoshiro())
        f(x) = pricer(BlackScholesProcess(x[2]), Underlying(x[1], x[4]), ZeroRate(x[3]), mc_xo, EuropeanOption(T, K))
        g = Enzyme.gradient(Enzyme.Reverse, Enzyme.Const(f), x0)[1]
        @test g ≈ ForwardDiff.gradient(f, x0) rtol = 1e-10
    end
end
