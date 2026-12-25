"""
    GeometricBrownianMotion(σ, μ, x0)

Engine simulating the geometric Brownian motion ``dX_t = μ_t X_t\\,dt + σ X_t\\,dW_t``, ``X_0 = x_0``.

# Arguments
- `σ`: volatility, must be positive.
- `μ`: drift, a number or a curve (see [`FinancialMonteCarlo.Curve`](@ref)).
- `x0`: initial value.
"""
struct GeometricBrownianMotion{num <: Number, R <: Rate, num2 <: Number} <: AbstractMonteCarloEngine
    σ::num
    μ::R
    x0::num2
    function GeometricBrownianMotion(σ::num, μ::R, x0::num2) where {num <: Number, R <: Rate, num2 <: Number}
        check_volatility(σ)
        return new{num, R, num2}(σ, μ, x0)
    end
end

export GeometricBrownianMotion;

function simulate!(X, mcProcess::GeometricBrownianMotion, mcBaseData::AbstractMonteCarloConfiguration, T::Number)
    check_maturity(T)
    σ = mcProcess.σ
    μ = mcProcess.μ - σ^2 / 2
    simulate!(X, BrownianMotion(σ, μ), mcBaseData, T)
    exp_paths!(X, mcProcess.x0)

    nothing
end
