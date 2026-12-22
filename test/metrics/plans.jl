include("../testutils.jl")
include("../plan_method.jl")
using ForwardDiff, Random
const FMC = FinancialMonteCarlo

# The plans (#94): solve(init(method, model, und, zero_rate), payoffs) is pricer(model, und, zero_rate, method, payoffs),
# for the methods that keep nothing (those of this package) and for one that does (test/plan_method.jl).
# The Mooncake and Enzyme derivatives through a plan are in ad/mooncake.jl and ad/enzyme.jl.
@testset "Plans" begin
    @testset "the verbs are those of CommonSolve" begin
        @test all(f -> nameof(parentmodule(f)) === :CommonSolve, (init, solve))
    end

    @testset "the default plan prices as pricer" begin
        model, model′ = BlackScholesProcess(sigma), BlackScholesProcess(0.3)
        smile = FMC.EuropeanOptionSmile(T, [90.0, 100.0, 110.0], [true, true, false])
        surface = FMC.EuropeanOptionSurface([0.5, 1.0], [[90.0, 100.0], [100.0]], [[false, true], [true]])
        payoffs = (EuropeanOption(T, K), AmericanOption(T, K, false), [Forward(T), AsianFloatingStrikeOption(T)], smile, surface, 2 * EuropeanOption(T, K) - EuropeanOption(T, 110.0))
        methods = (mc_small, mc_small_anti, MonteCarloConfiguration(Nsim_small, Nstep_small; mode = FMC.MultiThreading()), MonteCarloConfiguration(Nsim_small, Nstep_small; sampling = FMC.ControlVariates(Forward(T), mc_small)))
        @testset "method $i" for (i, method) in enumerate(methods)
            plan = @inferred init(method, model, und, rfCurve)
            @test isnothing(plan.structure) && isnothing(plan.values)
            for payoff_ in payoffs
                # the control variates price single payoffs, and the smiles through them
                i == 4 && !(payoff_ isa Union{EuropeanOption, AmericanOption}) && continue
                @test solve(plan, payoff_) == pricer(model, und, rfCurve, method, payoff_)
                @test solve(with_model(plan, model′), payoff_) == pricer(model′, und, rfCurve, method, payoff_)
                @test solve(with_market(plan, Underlying(90.0, 0.02), ZeroRate(0.03)), payoff_) == pricer(model, Underlying(90.0, 0.02), ZeroRate(0.03), method, payoff_)
            end
            @test !FMC.widen!(plan, EuropeanOption(T, K))
        end
        plan = init(mc_small, model, und, rfCurve)
        @test @inferred(solve(plan, EuropeanOption(T, K))) isa Float64
        @test @inferred(solve(plan, smile)) isa Vector{Float64}
        @test @inferred(solve(with_model(plan, BlackScholesProcess(ForwardDiff.Dual(0.2, 1.0))), EuropeanOption(T, K))) isa ForwardDiff.Dual
        # a plan is a scalar under broadcasting
        options = [EuropeanOption(t, K) for t in (0.5, 1.0)]
        @test solve.(plan, options) == pricer.(model, und, rfCurve, mc_small, options)
        @test sprint(show, plan) isa String
        # the first plan is unchanged
        with_model(plan, model′)
        @test plan.model === model
        # Float32 in, Float32 out
        plan32 = init(mc_small, BlackScholesProcess(0.2f0), Underlying(100.0f0, 0.01f0), ZeroRate(0.02f0))
        @test @inferred(solve(plan32, EuropeanOption(1.0f0, 100.0f0))) isa Float32
    end

    @testset "a multivariate model" begin
        model = MultivariateBlackScholesProcess(BlackScholesProcess(0.2), BlackScholesProcess(0.3), 0.4)
        unds = (Underlying(S0, d), Underlying(110.0))
        plan = init(mc_small, model, unds, rfCurve)
        payoff_ = EuropeanOptionND(T, K)
        @test solve(plan, payoff_) == pricer(model, unds, rfCurve, mc_small, payoff_)
        @test solve(with_market(plan, reverse(unds), rfCurve), payoff_) == pricer(model, reverse(unds), rfCurve, mc_small, payoff_)
    end

    @testset "a method with a plan of its own" begin
        method, model, option = MidpointMethod(20_000), BlackScholesProcess(sigma), EuropeanOption(T, K)
        plan = @inferred init(method, model, und, rfCurve)
        @test @inferred(solve(plan, option)) == pricer(model, und, rfCurve, method, option)
        @test solve(plan, option) ≈ BS_CALL_REF.eu rtol = 1e-6
        # payoffs of any maturities on one plan
        options = [EuropeanOption(t, k) for t in (0.5, 1.0), k in (90.0, 110.0)]
        @test solve.(plan, options) == pricer.(model, und, rfCurve, method, options)
        # one choice per maturity, kept when the model or the market changes
        @test plan.structure.choices[] == 2
        moved = with_model(plan, BlackScholesProcess(0.4))
        @test moved.structure === plan.structure
        @test solve(moved, option) ≈ blsprice(S0, K, r, T, 0.4, d) rtol = 1e-6
        @test with_market(plan, Underlying(90.0), rfCurve).values === plan.values
        @test plan.structure.choices[] == 2
        # widened where the parameters ask for more, only once, and never back
        chosen = plan.structure.half_widths[T]
        @test any(FMC.widen!.(moved, options))
        @test plan.structure.half_widths[T] > chosen
        @test !any(FMC.widen!.(moved, options)) && !any(FMC.widen!.(plan, options))
        # derivatives, with the structure constant
        price(σ) = solve(with_model(plan, BlackScholesProcess(σ)), option)
        reference(σ) = blsprice(S0, K, r, T, σ, d)
        @test ForwardDiff.derivative(price, sigma) ≈ ForwardDiff.derivative(reference, sigma) rtol = 1e-5
    end
end
