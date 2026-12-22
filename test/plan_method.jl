# A pricing method with a plan of its own (#94), for test/metrics/plans.jl and the AD files: the Black-Scholes price of a
# European option by a midpoint rule on the normal, as the methods of FinancialFFT take part in a plan. The structure keeps
# the nodes, the half-width chosen for each maturity and a counter of the choices; the values are the parameters of the
# model at the nodes.
using FinancialToolbox: FinancialToolbox

struct MidpointMethod <: FinancialMonteCarlo.AbstractMethod
    N::Int
end
Base.broadcastable(method::MidpointMethod) = Ref(method)
struct MidpointStructure{num <: Real} <: FinancialMonteCarlo.AbstractPlanStructure
    z::Vector{num}
    half_widths::Dict{num, num}
    choices::Base.RefValue{Int}
end
# grows with the volatility: a tolerance that asks for more where the parameters move
half_width(model, T) = 6 + 10 * FinancialToolbox.PrimalValues.innermost_value(model.σ) * sqrt(T)
function chosen_half_width(structure, model, T)
    return get!(structure.half_widths, T) do
        structure.choices[] += 1
        half_width(model, T)
    end
end

midpoint_nodes(N) = [(2 * i - 1 - N) / N for i = 1:N] # in (-1, 1)
function midpoint_price(σz, z, σ, A, und, zero_rate, payoff_)
    T, h = payoff_.T, 2 * A / length(z)
    rT, dT = FinancialMonteCarlo.integral(zero_rate.r, T), FinancialMonteCarlo.integral(und.d, T)
    S = @. und.S0 * exp(rT - dT - σ^2 * T / 2 + sqrt(T) * A * σz)
    return exp(-rT) * h / sqrt(2 * pi) * sum(@. exp(-(A * z)^2 / 2) * max(S - payoff_.K, 0))
end
function FinancialMonteCarlo.pricer(model::BlackScholesProcess, und::FinancialMonteCarlo.AbstractUnderlying, zero_rate::FinancialMonteCarlo.AbstractZeroRateCurve, method::MidpointMethod, payoff_::EuropeanOption)
    z = midpoint_nodes(method.N)
    return midpoint_price(model.σ .* z, z, model.σ, half_width(model, payoff_.T), und, zero_rate, payoff_)
end
FinancialMonteCarlo.plan_structure(method::MidpointMethod, model, und, zero_rate) = MidpointStructure(midpoint_nodes(method.N), Dict{Float64, Float64}(), Ref(0))
FinancialMonteCarlo.plan_values(::MidpointMethod, structure::MidpointStructure, model) = model.σ .* structure.z
function FinancialMonteCarlo.plan_price(model, und, zero_rate, ::MidpointMethod, structure::MidpointStructure, values, payoff_::EuropeanOption)
    return midpoint_price(values, structure.z, model.σ, chosen_half_width(structure, model, payoff_.T), und, zero_rate, payoff_)
end
function FinancialMonteCarlo.widen!(model, und, zero_rate, ::MidpointMethod, structure::MidpointStructure, payoff_::EuropeanOption)
    required, chosen = half_width(model, payoff_.T), chosen_half_width(structure, model, payoff_.T)
    required <= chosen && return false
    structure.half_widths[payoff_.T] = required
    return true
end
