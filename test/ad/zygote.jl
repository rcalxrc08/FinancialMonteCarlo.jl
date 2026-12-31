include("../testutils.jl")
include("../plan_method.jl")
using ForwardDiff
using Zygote: Zygote
using FinancialMonteCarlo.ChainRulesCore: ChainRulesCore

# kept once for each maturity: chosen from the values, not differentiated
ChainRulesCore.@non_differentiable chosen_half_width(::Any, ::Any, ::Any)
# the smile of a maturity, whose strikes are taken out of the surface
function FinancialMonteCarlo.plan_price(model, und, zero_rate, method::MidpointMethod, structure::MidpointStructure, values, smile::FinancialMonteCarlo.EuropeanOptionSmile)
    return map(k -> FinancialMonteCarlo.plan_price(model, und, zero_rate, method, structure, values, EuropeanOption(smile.T, k)), smile.K)
end

# Zygote is for the models, the curves and the pricing methods without simulation (D-010): here a surface on a plan of its own, whose reverse rule is in metrics/plan.jl (#168).
@testset "Zygote" begin
    Ts, strikes = [0.5, 1.0, 2.5], [[90.0, 100.0], [110.0], [80.0, 95.0, 120.0]]
    isCall = [trues(length(K)) for K in strikes] # the only ones of MidpointMethod
    plan = init(MidpointMethod(20_000), BlackScholesProcess(0.2), Underlying(100.0), ZeroRate(0.02))
    curves = ("ImpliedCurve" => v -> ImpliedCurve(v, (0.5, 1.0, 2.5)), "constant" => v -> v[1])
    @testset "$n maturities, $curve_name" for n in (1, 3), (curve_name, curve) in curves
        surface = EuropeanOptionSurface(Ts[1:n], strikes[1:n], isCall[1:n])
        # squares, so that each price has a weight of its own
        function total(x)
            market = with_market(with_model(plan, BlackScholesProcess(x[1])), Underlying(x[2], curve((x[3], x[4], x[5]))), ZeroRate(curve((x[6], x[7], x[8]))))
            return sum(abs2, solve(market, surface)) / 100
        end
        x = [0.2, 100.0, 0.01, 0.02, 0.015, 0.01, 0.03, 0.025]
        value, back = Zygote.pullback(total, x)
        reference = ForwardDiff.gradient(total, x)
        @test abs(value - total(x)) <= 1e-13 * value
        @test maximum(abs, only(back(1.0)) - reference) <= 1e-11 * maximum(abs, reference)
    end
    @testset "in the maturities and the strikes" begin
        surface = EuropeanOptionSurface(Ts, strikes, isCall)
        moved = only(Zygote.gradient(s -> sum(abs2, solve(plan, s)), surface))
        reference(T, K) = sum(abs2, blsprice.(100.0, K, 0.02, T, 0.2, 0.0))
        @test maximum(abs, moved.T - [ForwardDiff.derivative(T -> reference(T, K), T) for (T, K) in zip(Ts, strikes)]) <= 1e-3 * maximum(abs, moved.T)
        @test maximum(abs, reduce(vcat, moved.K) - reduce(vcat, [ForwardDiff.gradient(K -> reference(T, K), K) for (T, K) in zip(Ts, strikes)])) <= 1e-3 * maximum(abs, reduce(vcat, moved.K))
    end
end
