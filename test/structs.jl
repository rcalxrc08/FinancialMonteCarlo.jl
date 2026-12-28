include("testutils.jl")

# A payoff with no `payoff` method, to check the generic fallback errors out.
# An adaptor that negates the strikes, to check Adapt.adapt_structure of a smile does not validate it again (#73).
struct NegatedStrikes end
FinancialMonteCarlo.Adapt.adapt_storage(::NegatedStrikes, x::AbstractVector{Float64}) = -x

struct UnpricedPayoff <: FinancialMonteCarlo.AbstractPayoff{Float64}
    T::Float64
end

@testset "Structs" begin
    Kneg = -K
    Tneg = -T

    @testset "MonteCarloConfiguration" begin
        FMC = FinancialMonteCarlo
        @test MonteCarloConfiguration(Nsim, Nstep; seed = 1).rng.seed == 1
        @test MonteCarloConfiguration(Nsim, Nstep).mode isa FMC.SerialMode
        @test_throws DomainError MonteCarloConfiguration(-Nsim, Nstep)
        @test_throws DomainError MonteCarloConfiguration(Nsim, -Nstep)
        @test_throws ArgumentError MonteCarloConfiguration(Nsim + 1, Nstep; sampling = AntitheticMC())
        @test_throws ArgumentError MonteCarloConfiguration(Nsim, Nstep; sampling = SobolMC(), mode = CudaMode())
        # the mode is part of the method
        mc_mt = MonteCarloConfiguration(Nsim, Nstep; seed = 3, mode = MultiThreading(2))
        @test FMC.execution_mode(mc_mt) === MultiThreading(2)
        mc_serial = FMC.with_mode(mc_mt, FMC.SerialMode())
        @test FMC.execution_mode(mc_serial) === FMC.SerialMode()
        @test (mc_serial.Nsim, mc_serial.Nstep, mc_serial.rng.seed) == (Nsim, Nstep, 3)
        @test [state.seed for state in FMC.with_mode(mc_serial, MultiThreading(2)).rng] == [4, 5]
        # the names and positional constructors of version 0.5 are gone (#77)
        @test !isdefined(FMC, :SobolMode) && !isdefined(FMC, :BaseMode) && !isdefined(FMC, :AbstractMonteCarloMethod)
        @test_throws MethodError MonteCarloConfiguration(Nsim, Nstep, AntitheticMC())
    end

    @testset "Underlying and curves" begin
        rf_curve = ZeroRate(RateCurve([0.00, 0.02], T))
        @test RateCurve([0.0, 0.1], [0.0, 0.1]) isa RateCurve{2, Float64, Float64}
        @test_throws DomainError Underlying(-S0)
        @test_throws DomainError Underlying(-S0, rf_curve.r)

        # trapezoidal inside the nodes, flat outside them
        c = ZeroRate(RateCurve([0.01, 0.02, 0.05], 1.0)).r # nodes at 0, 0.5, 1
        @test FinancialMonteCarlo.integral(c, 1.0) ≈ 0.025
        @test FinancialMonteCarlo.integral(c, 2.0) ≈ 0.025 + 0.05
        c_late = RateCurve([0.03, 0.05], [0.5, 1.0])
        @test FinancialMonteCarlo.integral(c_late, 0.25) ≈ 0.03 * 0.25
        @test FinancialMonteCarlo.integral(c_late, 1.0) ≈ 0.03 * 0.5 + 0.04 * 0.5
        @test FinancialMonteCarlo.integral(RateCurve([0.03], [1.0]), 2.0) ≈ 0.06

        # arithmetic with numbers on the values; between curves only + and -, lazy and exact (#81)
        c1, c2, c3 = RateCurve([0.01, 0.02], 1.0), RateCurve([0.03, 0.03, 0.03], 1.0), RateCurve([0.01, 0.02], [0.5, 1.0])
        @test (c1 + 1).values ≈ [1.01, 1.02] && (1 - c1).values ≈ [0.99, 0.98] && (2 * c1).values ≈ [0.02, 0.04] && (c1 / 2).values ≈ [0.005, 0.01]
        @test c3 - c2 isa FinancialMonteCarlo.CurveDifference && c3 + c2 isa FinancialMonteCarlo.CurveDifference
        for t in (0.0, 0.25, 0.5, 0.7, 1.0, 1.5)
            @test FinancialMonteCarlo.integral(c3 - c2, t) ≈ FinancialMonteCarlo.integral(c3, t) - FinancialMonteCarlo.integral(c2, t)
            @test FinancialMonteCarlo.integral(c3 + c2, t) ≈ FinancialMonteCarlo.integral(c3, t) + FinancialMonteCarlo.integral(c2, t)
            @test FinancialMonteCarlo.integral(c3 - c2 - 0.01, t) ≈ FinancialMonteCarlo.integral(c3, t) - FinancialMonteCarlo.integral(c2, t) - 0.01 * t
            @test FinancialMonteCarlo.integral(0.01 + (c3 - c2), t) ≈ FinancialMonteCarlo.integral(c3, t) - FinancialMonteCarlo.integral(c2, t) + 0.01 * t
            @test FinancialMonteCarlo.integral(-(c3 - c2), t) ≈ FinancialMonteCarlo.integral(c2, t) - FinancialMonteCarlo.integral(c3, t)
            @test FinancialMonteCarlo.value_at(c1 - c3, t) ≈ FinancialMonteCarlo.value_at(c1, t) - FinancialMonteCarlo.value_at(c3, t)
        end
        @test_throws MethodError c1 * c2
        @test_throws MethodError c1 / c2
        # a drift r - d with a dividend curve finer than the rate curve keeps its sign
        model = BlackScholesProcess(sigma)
        @test pricer(model, Underlying(S0, RateCurve([0.0, 0.0, 0.0], T)), ZeroRate(RateCurve([0.05, 0.05], T)), mc_small, Forward(T)) ≈ S0 rtol = 0.02
        @test_throws ArgumentError RateCurve([0.01, 0.02], [1.0, 0.5])
        # a curve is read by its nodes, and compared by them
        @test collect(keys(c3)) == [0.5, 1.0] && collect(values(c3)) == [0.01, 0.02] && length(c3) == 2
        @test isequal(c3, RateCurve([0.01, 0.02], [0.5, 1.0])) && hash(c3) == hash(RateCurve([0.01, 0.02], [0.5, 1.0])) && !isequal(c3, c1)
        @test FinancialMonteCarlo.Curve === RateCurve # the name before 0.13, deprecated (#138)
        @test sprint(show, c3) == "RateCurve(0.5 => 0.01, 1.0 => 0.02)"
        # numbers around a difference of curves: the drift r - d of a model, shifted
        for shifted in (0.03 - (c1 - c2), -((c1 - c2) - 0.03), 0.03 + (c2 - c1), (c2 - c1) + 0.03)
            @test FinancialMonteCarlo.integral(shifted, 0.7) ≈ 0.03 * 0.7 - FinancialMonteCarlo.integral(c1, 0.7) + FinancialMonteCarlo.integral(c2, 0.7)
        end
        # a type of the package, not a Dictionary with arithmetic defined on it (#42)
        @test parentmodule(RateCurve) === FinancialMonteCarlo
        # isbits (#79), and inferred from tuples
        @test isbits(BlackScholesProcess(sigma)) && isbits(ZeroRate(RateCurve([0.01, 0.02], T))) && isbits(Underlying(S0, c3))
        # one type each, the curve or the number a type parameter (#72)
        @test Underlying(S0) isa Underlying{Float64, Float64} && Underlying(S0, c3) isa Underlying{Float64, typeof(c3)}
        @test ZeroRate(r) isa ZeroRate{Float64} && ZeroRate(c3) isa ZeroRate{typeof(c3)}
        @test !isdefined(FinancialMonteCarlo, :ZeroRateCurve) && !isdefined(FinancialMonteCarlo, :UnderlyingScalar) && !isdefined(FinancialMonteCarlo, :ImpliedZeroRate)
        @test (@inferred ImpliedCurve((0.01, 0.02), (1.0, 2.0))) == ImpliedCurve([0.01, 0.02], [1.0, 2.0])
        @test (@inferred RateCurve((0.01, 0.02), (0.5, 1.0))) == c3
        @test (@inferred ZeroRate(RateCurve((0.01, 0.02), 1.0))).r == c1
        @test FinancialMonteCarlo.integral(RateCurve((0.01,), 1.0), 2.0) ≈ 0.02
    end

    # zero rates quoted at maturities: the integral is r T at each of them, linear in between (#161)
    @testset "implied curves" begin
        quotes, maturities = [0.02, 0.022, 0.018], [0.5, 1.0, 2.0]
        curve = ImpliedCurve(quotes, maturities)
        @test FinancialMonteCarlo.integral.(Ref(curve), maturities) ≈ quotes .* maturities
        @test FinancialMonteCarlo.integral(curve, 0.0) == 0
        @test FinancialMonteCarlo.integral(curve, 0.25) ≈ 0.02 * 0.25 # before the first maturity, its quote
        @test FinancialMonteCarlo.integral(curve, 0.75) ≈ (0.02 * 0.5 + 0.022 * 1.0) / 2
        @test FinancialMonteCarlo.integral(curve, 3.0) ≈ 0.036 + (0.036 - 0.022) # after the last one, the rate of the last interval
        @test_throws DomainError FinancialMonteCarlo.integral(curve, -1.0)
        @test all(FinancialMonteCarlo.value_at.(Ref(curve), (0.0, 0.4, 0.7, 1.5, 3.0)) .≈ (0.02, 0.02, 0.024, 0.014, 0.014))
        # equal quotes are a constant rate, along the whole path
        flat = ImpliedCurve(fill(r, 4), [0.1, 0.4, 0.5, 2.0])
        for payoff_ in (AsianFixedStrikeOption(T, K), BarrierOptionDownOut(T, K, D), AmericanOption(T, K))
            @test pricer(BlackScholesProcess(sigma), Underlying(S0, flat), ZeroRate(2 * flat), mc_small, payoff_) ≈ pricer(BlackScholesProcess(sigma), Underlying(S0, r), ZeroRate(2 * r), mc_small, payoff_) rtol = 1e-10
        end
        # a quote moves only the two intervals next to it
        moved = ImpliedCurve(quotes .+ [0.001, 0.0, 0.0], maturities)
        @test FinancialMonteCarlo.value_at(moved, 0.7) < FinancialMonteCarlo.value_at(curve, 0.7) && FinancialMonteCarlo.value_at(moved, 1.5) ≈ FinancialMonteCarlo.value_at(curve, 1.5)
        # the quotes are read, compared and shown, and combine with numbers and other curves
        @test collect(keys(curve)) == maturities && collect(values(curve)) == quotes && length(curve) == 3 && isbits(curve)
        @test curve == ImpliedCurve(quotes, maturities) && hash(curve) == hash(ImpliedCurve(quotes, maturities)) && curve != RateCurve(quotes, maturities) && !isequal(curve, RateCurve(quotes, maturities))
        @test sprint(show, curve) == "ImpliedCurve(0.5 => 0.02, 1.0 => 0.022, 2.0 => 0.018)"
        for t in (0.3, 0.8, 2.5)
            @test FinancialMonteCarlo.integral(2 * curve + 0.01, t) ≈ 2 * FinancialMonteCarlo.integral(curve, t) + 0.01 * t
            @test FinancialMonteCarlo.integral(-curve, t) ≈ -FinancialMonteCarlo.integral(curve, t)
            @test FinancialMonteCarlo.integral(curve - RateCurve([0.01, 0.02], 1.0), t) ≈ FinancialMonteCarlo.integral(curve, t) - FinancialMonteCarlo.integral(RateCurve([0.01, 0.02], 1.0), t)
        end
        @test (@inferred ImpliedCurve((0.02, 0.022, 0.018), (0.5, 1.0, 2.0))) == curve
        @test ImpliedCurve([0.01, 0.02], 2.0) == ImpliedCurve([0.01, 0.02], [1.0, 2.0])
        @test ImpliedCurve(Float32[0.01, 0.02], Float32[1, 2]) isa ImpliedCurve{2, Float32, Float32} && FinancialMonteCarlo.integral(ImpliedCurve(Float32[0.01, 0.02], Float32[1, 2]), 1.5f0) isa Float32
        @test_throws ArgumentError ImpliedCurve([0.01, 0.02], [0.0, 1.0]) # a zero rate has a maturity
        @test_throws ArgumentError ImpliedCurve([0.01, 0.02], [2.0, 1.0])
        @test_throws ArgumentError ImpliedCurve([0.01], [1.0, 2.0])
        @test_throws ArgumentError ImpliedCurve(Float64[], Float64[])
    end

    @testset "market data and portfolios" begin
        model = MultivariateBlackScholesProcess(BlackScholesProcess(sigma), BlackScholesProcess(sigma), 0.0)
        mkt = ("eni", "aap") → model
        @test_throws ArgumentError mkt + mkt
        @test_throws ArgumentError mkt + ("aap" → BlackScholesProcess(sigma)) # a name appears once
        @test_throws ArgumentError "ENJ" → model # a multivariate model needs one name per component
        @test_throws ArgumentError ("a", "b", "c") → model
        @test_throws ArgumentError ("a", "b") → Forward(1.0) # a single name payoff needs a single name
        @test_throws ArgumentError "ENI" → EuropeanOptionND(T, K) # a basket payoff needs a tuple of names (#36)
        # names joined by `_` are deprecated: they become the tuple of the names
        @test (@test_deprecated "eni_aap" → model) == mkt
        @test_throws ArgumentError "c_i" → Forward(1.0) # deprecated, and the tuple of two names is not a single name
    end

    @testset "payoffs: negative maturity" begin
        @test_throws DomainError Forward(Tneg)
        @test_throws DomainError EuropeanOption(Tneg, K)
        @test_throws DomainError EuropeanOptionND(Tneg, K)
        @test_throws DomainError AmericanOption(Tneg, K)
        @test_throws DomainError BermudanOption([Tneg], K)
        @test_throws DomainError BinaryAmericanOption(Tneg, K)
        @test_throws DomainError BinaryEuropeanOption(Tneg, K)
        @test_throws DomainError BarrierOptionDownOut(Tneg, K, D)
        @test_throws DomainError BarrierOptionUpOut(Tneg, K, D)
        @test_throws DomainError BarrierOptionUpIn(Tneg, K, D)
        @test_throws DomainError BarrierOptionDownIn(Tneg, K, D)
        @test_throws DomainError AsianFloatingStrikeOption(Tneg)
        @test_throws DomainError AsianFixedStrikeOption(Tneg, K)
        @test_throws DomainError DoubleBarrierOption(Tneg, K, K * 10, D)
    end

    @testset "payoffs: negative strike or barrier" begin
        @test_throws DomainError EuropeanOption(T, Kneg)
        @test_throws DomainError EuropeanOptionND(T, Kneg)
        @test_throws DomainError AmericanOption(T, Kneg)
        @test_throws DomainError BermudanOption([T], Kneg)
        @test_throws DomainError BinaryEuropeanOption(T, Kneg)
        @test_throws DomainError BinaryAmericanOption(T, Kneg)
        @test_throws DomainError AsianFixedStrikeOption(T, Kneg)
        for Barrier in (BarrierOptionDownOut, BarrierOptionDownIn, BarrierOptionUpIn, BarrierOptionUpOut)
            @test_throws DomainError Barrier(T, Kneg, D)
            @test_throws DomainError Barrier(T, K, Kneg)
        end
        @test_throws DomainError DoubleBarrierOption(T, K, K, Kneg)
        @test_throws DomainError DoubleBarrierOption(T, Kneg, K, K)
        @test_throws DomainError DoubleBarrierOption(T, K, Kneg, K)
    end

    @testset "payoffs: misc" begin
        @test FinancialMonteCarlo.maturity(Spot()) == 0.0
        @test 2.0 * EuropeanOption(T, K) == EuropeanOption(T, K) + 1.0 * EuropeanOption(T, K)
        @test 2.0 * EuropeanOption(T, K) == EuropeanOption(T, K) + EuropeanOption(T, K)
        @test_throws ErrorException payoff([1.0 1.0; 1.0 1.0], UnpricedPayoff(1.0), rfCurve, mc_anti)
    end

    @testset "smiles" begin
        K_vec = [90.0, 100.0, 110.0]
        K_vec_w = [90.0, 100.0, 110.0, 111.0]
        K_vec_w2 = [90.0, 100.0, -111.0]
        isCall_vec = [true, false, true]
        for Smile in (EuropeanOptionSmile, BinaryEuropeanOptionSmile)
            @test FinancialMonteCarlo.maturity(Smile(T, K_vec, isCall_vec)) == T
            @test_throws "K and isCall must have the same length" Smile(T, K_vec_w, isCall_vec)
            @test_throws "Strikes must be positive" Smile(T, K_vec_w2, isCall_vec)
            @test_throws "Maturity must be positive" Smile(-1.0, K_vec, isCall_vec)
            # strikes and flags are vectors (#37): a range or a view works, a matrix does not
            smile_range = Smile(T, 90.0:10.0:110.0, view(isCall_vec, :))
            S = simulate(BlackScholesProcess(sigma), und, rfCurve, mc_small, T)
            @test payoff(S, smile_range, rfCurve, mc_small) == payoff(S, Smile(T, K_vec, isCall_vec), rfCurve, mc_small)
            @test_throws MethodError Smile(T, reshape(K_vec, 1, :), reshape(isCall_vec, 1, :))
            # to_mode moves the arrays without checking the smile again (#73): an adaptor that negates the strikes passes
            smile = Smile(T, K_vec, isCall_vec)
            @test FinancialMonteCarlo.to_mode(smile, FinancialMonteCarlo.SerialMode()).K == K_vec
            @test FinancialMonteCarlo.Adapt.adapt(NegatedStrikes(), smile).K == -K_vec
        end
    end

    @testset "one-dimensional inputs are vectors (#37)" begin
        @test BermudanOption(0.5:0.25:1.0, K).T_ex == [0.5, 0.75, 1.0]
        @test_throws MethodError BermudanOption([0.5 1.0], K)
        @test FinancialMonteCarlo.integral(ZeroRate(RateCurve(0.01:0.01:0.02, T)).r, T) ≈ FinancialMonteCarlo.integral(ZeroRate(RateCurve([0.01, 0.02], T)).r, T)
        @test_throws MethodError ZeroRate(RateCurve([0.01 0.02], T))
        model = BlackScholesProcess(sigma)
        @test with_parameters(model, view([0.3, 1.0], 1:1)).σ == 0.3
    end
end
