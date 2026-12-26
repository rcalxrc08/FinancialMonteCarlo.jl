"""
    BrownianMotion(σ, μ)

Engine simulating the Brownian motion with drift ``X_t = \\int_0^t μ(s)\\,ds + σ W_t``, ``X_0 = 0``: ``μ t + σ W_t`` for a
constant drift.

# Arguments
- `σ`: volatility, must be positive.
- `μ`: drift, a number or a curve (see [`FinancialMonteCarlo.Curve`](@ref)).
"""
struct BrownianMotion{num <: Number, R <: Rate} <: AbstractMonteCarloEngine
    σ::num
    μ::R
    function BrownianMotion(σ::num, μ::R) where {num <: Number, R <: Rate}
        check_volatility(σ)
        return new{num, R}(σ, μ)
    end
end

export BrownianMotion;

function simulate!(X, mcProcess::BrownianMotion, mcBaseData::MonteCarloConfiguration, T::Number)
    σ = mcProcess.σ
    μ = mcProcess.μ
    check_maturity(T)
    Nstep = mcBaseData.Nstep
    dt = T / Nstep
    stddev_bm = σ * sqrt(dt)
    drifts = step_drifts(μ, dt, Nstep)
    isDualZero = stddev_bm * 0 * drift_of_step(drifts, 1)
    fill!(view(X, :, 1), isDualZero)
    sides = path_sides(X, mcBaseData)
    Z = draw_buffer(mcBaseData, typeof(get_rng_type(isDualZero)), draws_per_side(sides))
    @inbounds for j = 1:Nstep
        drift = drift_of_step(drifts, j)
        draw_normals!(Z, mcBaseData)
        foreach(sides) do (X_, sign_)
            bm_step!(view(X_, :, j + 1), view(X_, :, j), drift, sign_ * stddev_bm, Z)
        end
    end
    return
end

# Sobol: one point of dimension Nstep per path
function simulate!(X, mcProcess::BrownianMotion, mcBaseData::SobolConfig, T::Number)
    Nstep = mcBaseData.Nstep
    σ = mcProcess.σ
    μ = mcProcess.μ
    check_maturity(T)
    dt = T / Nstep
    stddev_bm = σ * sqrt(dt)
    drifts = step_drifts(μ, dt, Nstep)
    isDualZero = stddev_bm * 0 * drift_of_step(drifts, 1)
    fill!(view(X, :, 1), isDualZero)
    on_sobol_paths(Nstep, mcBaseData, typeof(get_rng_type(isDualZero))) do i, normals
        @inbounds for j = 1:Nstep
            @muladd X[i, j+1] = X[i, j] + drift_of_step(drifts, j) + stddev_bm * normals[j]
        end
    end
    return
end
