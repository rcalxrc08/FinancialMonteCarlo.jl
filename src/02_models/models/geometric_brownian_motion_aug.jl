"""
    GeometricBrownianMotionVec(σ, μ, x0)

Engine simulating a geometric Brownian motion with time dependent drift. Built by
[`GeometricBrownianMotion`](@ref) when the drift is a curve.

# Arguments
- `σ`: volatility, must be positive.
- `μ`: drift curve.
- `x0`: initial value.
"""
struct GeometricBrownianMotionVec{num <: Number, C <: AbstractCurve, num2 <: Number} <: AbstractMonteCarloEngine
    σ::num
    μ::C
    x0::num2
    function GeometricBrownianMotionVec(σ::num, μ::C, x0::num2) where {num <: Number, C <: AbstractCurve, num2 <: Number}
        check_volatility(σ)
        return new{num, C, num2}(σ, μ, x0)
    end
end

function GeometricBrownianMotion(σ::num, μ::C, x0::num2) where {num <: Number, C <: AbstractCurve, num2 <: Number}
    return GeometricBrownianMotionVec(σ, μ, x0)
end

export GeometricBrownianMotionVec;

function simulate!(X, mcProcess::Union{GeometricBrownianMotion, GeometricBrownianMotionVec}, mcBaseData::AbstractMonteCarloConfiguration, T::Number)
    check_maturity(T)
    σ = mcProcess.σ
    μ = mcProcess.μ - σ^2 / 2
    simulate!(X, BrownianMotion(σ, μ), mcBaseData, T)
    exp_paths!(X, mcProcess.x0)

    nothing
end
