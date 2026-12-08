"""
    SubordinatedBrownianMotionVec(σ, drift, θ, subordinator)

[`SubordinatedBrownianMotion`](@ref) with a time dependent deterministic drift.

# Arguments
- `σ`: volatility, must be positive.
- `drift`: drift curve in calendar time.
- `θ`: drift in subordinated time.
- `subordinator`: univariate continuous `Distribution` of the subordinator increment over one time step.
"""
struct SubordinatedBrownianMotionVec{num <: Number, C <: AbstractCurve, num2 <: Number, Distr <: Distribution{Univariate, Continuous}, numtype <: Number} <: AbstractMonteCarloEngine{numtype}
    sigma::num
    drift::C
    θ::num2
    subordinator_::Distr
    function SubordinatedBrownianMotionVec(sigma::num, drift::C, θ::num2, dist::Distr) where {num <: Number, num2 <: Number, C <: AbstractCurve, Distr <: Distribution{Univariate, Continuous}}
        check_volatility(sigma)
        zero_typed = zero_of_types(num, number_type(drift), num2)
        return new{num, C, num2, Distr, typeof(zero_typed)}(sigma, drift, θ, dist)
    end
end

function SubordinatedBrownianMotion(σ::num, drift::C, θ::num2, subordinator_::Distr) where {num <: Number, num2 <: Number, C <: AbstractCurve, Distr <: Distribution{Univariate, Continuous}}
    return SubordinatedBrownianMotionVec(σ, drift, θ, subordinator_)
end

const AnySubordinatedBrownianMotion = Union{SubordinatedBrownianMotion, SubordinatedBrownianMotionVec}

"""
    subordinator_type(law)

The number type of the draws of the subordinator `law` (a univariate continuous `Distribution`, the Gamma of Variance
Gamma or the inverse Gaussian of NIG): the type of its median. A law with `Float32` parameters draws `Float32`
increments, on the host (`rand`) and on the GPU (the sampler kernels draw in the element type of their buffer), so a
`Float32` model is simulated in `Float32`. Used to size the buffers of `draw_subordinator!`.

# Arguments
- `law`: the distribution of the subordinator increment.
"""
subordinator_type(law::Distribution{Univariate, Continuous}) = typeof(quantile(law, 1 // 2))

# The drifts, the type of the subordinator increments and the zero carrying the derivatives of the inputs
function subordinated_setup(mcProcess::AnySubordinatedBrownianMotion, mcBaseData::MonteCarloConfiguration, T::Number)
    check_maturity(T)
    drifts = step_drifts(mcProcess.drift, T / mcBaseData.Nstep, mcBaseData.Nstep)
    type_sub = subordinator_type(mcProcess.subordinator_)
    return drifts, type_sub, mcProcess.sigma * zero(type_sub) * 0 * drift_of_step(drifts, 1)
end

function simulate!(X, mcProcess::AnySubordinatedBrownianMotion, mcBaseData::MonteCarloConfiguration, T::Number)
    sigma = mcProcess.sigma
    θ = mcProcess.θ
    drifts, type_sub, isDualZero = subordinated_setup(mcProcess, mcBaseData, T)
    fill!(view(X, :, 1), isDualZero)
    sides = path_sides(X, mcBaseData)
    N = draws_per_side(sides)
    dt_s = draw_buffer(mcBaseData, type_sub, N)
    Z = draw_buffer(mcBaseData, typeof(get_rng_type(isDualZero)), N)
    @inbounds for j = 1:mcBaseData.Nstep
        draw_subordinator!(dt_s, mcProcess.subordinator_, mcBaseData)
        draw_normals!(Z, mcBaseData)
        drift = drift_of_step(drifts, j)
        foreach(sides) do (X_, sign_)
            sigma_step = sign_ * sigma
            # SUBORDINATED BROWNIAN MOTION (dt_s=time change)
            @views @muladd @. X_[:, j+1] = X_[:, j] + drift + θ * dt_s + sigma_step * sqrt(dt_s) * Z
        end
    end
    return
end
