"""
    GeometricBrownianMotion(σ, μ, x0)

Engine simulating the geometric Brownian motion ``dX_t = μ X_t\\,dt + σ X_t\\,dW_t``, ``X_0 = x_0``.
If `μ` is a curve a [`GeometricBrownianMotionVec`](@ref) with time dependent drift is returned.

# Arguments
- `σ`: volatility, must be positive.
- `μ`: drift.
- `x0`: initial value.
"""
struct GeometricBrownianMotion{num <: Number, num1 <: Number, num2 <: Number} <: AbstractMonteCarloEngine
    σ::num
    μ::num1
    x0::num2
    function GeometricBrownianMotion(σ::num, μ::num1, x0::num2) where {num <: Number, num1 <: Number, num2 <: Number}
        check_volatility(σ)
        return new{num, num1, num2}(σ, μ, x0)
    end
end

export GeometricBrownianMotion;
