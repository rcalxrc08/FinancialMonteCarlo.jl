"""
    SubordinatedBrownianMotion(σ, μ, θ, subordinator)

Engine simulating a Brownian motion with drift `θ` and volatility `σ` evaluated at a subordinator,
plus a deterministic drift `μ`: at every time step
``X_{t+Δt} = X_t + \\int_t^{t+Δt} μ(s)\\,ds + θ\\,Δτ + σ \\sqrt{Δτ}\\,Z``, with ``Δτ`` drawn from `subordinator`.

# Arguments
- `σ`: volatility, must be positive.
- `μ`: deterministic drift in calendar time, a number or a curve (see [`RateCurve`](@ref)).
- `θ`: drift in subordinated time.
- `subordinator`: univariate continuous `Distribution` of the subordinator increment over one time step. Its parameters can be
  differentiated for `Gamma`, `InverseGaussian` and the laws whose sampler is smooth in them, as `Exponential` and `LogNormal`;
  dual numbers in any other law are an `ArgumentError`.
"""
struct SubordinatedBrownianMotion{num <: Number, R <: Rate, num2 <: Number, Distr <: Distribution{Univariate, Continuous}} <: AbstractMonteCarloEngine
    σ::num
    μ::R
    θ::num2
    subordinator::Distr
    function SubordinatedBrownianMotion(σ::num, μ::R, θ::num2, subordinator::Distr) where {num <: Number, R <: Rate, num2 <: Number, Distr <: Distribution{Univariate, Continuous}}
        check_volatility(σ)
        return new{num, R, num2, Distr}(σ, μ, θ, subordinator)
    end
end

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
# Without the quantile, that the gamma law does not have for dual numbers (#99)
subordinator_type(law::LawWithPartials) = float(partype(law))

# The drifts, the type of the subordinator increments and the zero carrying the derivatives of the inputs
function subordinated_setup(mcProcess::SubordinatedBrownianMotion, mcBaseData::MonteCarloConfiguration, T::Number)
    check_maturity(T)
    differentiable_law(mcProcess.subordinator) # the error for a law without derivatives, before that of its quantile
    drifts = step_drifts(mcProcess.μ, T / mcBaseData.Nstep, mcBaseData.Nstep)
    type_sub = subordinator_type(mcProcess.subordinator)
    return drifts, type_sub, mcProcess.σ * zero(type_sub) * 0 * drift_of_step(drifts, 1)
end

function simulate!(X, mcProcess::SubordinatedBrownianMotion, mcBaseData::MonteCarloConfiguration, T::Number)
    σ = mcProcess.σ
    θ = mcProcess.θ
    drifts, type_sub, isDualZero = subordinated_setup(mcProcess, mcBaseData, T)
    fill!(view(X, :, 1), isDualZero)
    sides = path_sides(X, mcBaseData)
    N = draws_per_side(sides)
    dt_s = draw_buffer(mcBaseData, type_sub, N)
    Z = draw_buffer(mcBaseData, typeof(get_rng_type(isDualZero)), N)
    @inbounds for j = 1:mcBaseData.Nstep
        draw_subordinator!(dt_s, mcProcess.subordinator, mcBaseData)
        draw_normals!(Z, mcBaseData)
        drift = drift_of_step(drifts, j)
        foreach(sides) do (X_, sign_)
            σ_step = sign_ * σ
            # SUBORDINATED BROWNIAN MOTION (dt_s=time change)
            @views @muladd @. X_[:, j+1] = X_[:, j] + drift + θ * dt_s + σ_step * sqrt_increment(dt_s) * Z
        end
    end
    return
end

# Sobol: the points give the normals, the subordinator is drawn from the rng
function simulate!(X, mcProcess::SubordinatedBrownianMotion, mcBaseData::SobolConfig, T::Number)
    Nstep = mcBaseData.Nstep
    σ = mcProcess.σ
    θ = mcProcess.θ
    drifts, _, isDualZero = subordinated_setup(mcProcess, mcBaseData, T)
    fill!(view(X, :, 1), isDualZero)
    subordinator = differentiable_law(mcProcess.subordinator)
    on_sobol_paths(Nstep, mcBaseData, typeof(get_rng_type(isDualZero))) do i, normals
        @inbounds for j = 1:Nstep
            dt_s = draw_subordinator(subordinator, mcBaseData)
            @muladd X[i, j+1] = X[i, j] + drift_of_step(drifts, j) + θ * dt_s + σ * sqrt_increment(dt_s) * normals[j]
        end
    end
    return
end
