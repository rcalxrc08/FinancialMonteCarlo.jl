"""
    MultivariateBlackScholesProcess(ρ, model_1, …, model_n)
    MultivariateBlackScholesProcess(model_1, model_2, ρ₁₂)
    MultivariateBlackScholesProcess(model_1, …, model_n)
    MultivariateBlackScholesProcess((σ_1, …, σ_n), (ρ_12, ρ_13, …, ρ_23, …))

Correlated Black-Scholes model: each component is a [`BlackScholesProcess`](@ref) and their Brownian motions have
constant correlations,
```math
dS^i_t = (r_t - d^i_t) S^i_t\\,dt + σ_i S^i_t\\,dW^i_t, \\qquad d⟨W^i, W^j⟩_t = ρ_{ij}\\,dt.
```
The paths have the joint law of the model at all the dates of the grid, so payoffs that depend on the path or on an
early exercise are priced correctly, on a component and on a basket.

# Arguments
- `ρ`: correlation matrix, symmetric positive definite with ones on the diagonal, one row per model; the identity when
  omitted. For two models, the scalar `ρ₁₂`.
- `model_i`: the [`BlackScholesProcess`](@ref) of each component.

The model holds its parameters only, two tuples: the volatilities `σ` and the correlations `ρ` of the pairs ``i < j``,
row by row (``ρ_{12}, ρ_{13}, …, ρ_{1n}, ρ_{23}, …``). They are what [`FinancialMonteCarlo.get_parameters`](@ref)
returns, and the last constructor takes them.

# Examples
```julia
model = MultivariateBlackScholesProcess(BlackScholesProcess(0.2), BlackScholesProcess(0.3), 0.5)
underlyings = (Underlying(100.0, 0.01), Underlying(90.0))
pricer(model, underlyings, ZeroRate(0.02), MonteCarloConfiguration(10_000, 30), EuropeanOptionND(1.0, 190.0))
```
"""
struct MultivariateBlackScholesProcess{N, M, num <: Number, num2 <: Number, numtype <: Number} <: NDimensionalMonteCarloProcess{numtype}
    σ::NTuple{N, num}
    ρ::NTuple{M, num2}
    function MultivariateBlackScholesProcess(σ::Tuple{num, Vararg{num}}, ρ::Tuple{num2, Vararg{num2}}) where {num <: Number, num2 <: Number}
        check_multivariate_black_scholes(σ, ρ)
        return new{length(σ), length(ρ), num, num2, typeof(zero_of_types(num, num2))}(σ, ρ)
    end
    # one component: no correlation
    function MultivariateBlackScholesProcess(σ::Tuple{num}, ρ::Tuple{}) where {num <: Number}
        check_multivariate_black_scholes(σ, ρ)
        return new{1, 0, num, num, num}(σ, ρ)
    end
end

export MultivariateBlackScholesProcess;

function check_multivariate_black_scholes(σ, ρ)
    N = length(σ)
    check_dimension(2 * length(ρ) == N * (N - 1), "one correlation per pair of components: $N components, $(length(ρ)) correlations")
    check_domain(minimum(σ) > 0, σ, "Volatilities must be positive")
    check_domain(isposdef(correlation_matrix(σ, ρ)), ρ, "The correlation matrix must be positive definite")
end
ChainRulesCore.@non_differentiable check_multivariate_black_scholes(::Any, ::Any)

# Numbers of different types (a dual volatility next to a float one) are promoted
MultivariateBlackScholesProcess(σ::Tuple{Number, Vararg{Number}}, ρ::Tuple{Vararg{Number}}) = MultivariateBlackScholesProcess(promote(σ...), promote(ρ...))

function MultivariateBlackScholesProcess(ρ::AbstractMatrix{<:Number}, models::Vararg{BlackScholesProcess, N}) where {N}
    check_correlation(ρ, models)
    check_unit_diagonal(ρ)
    return MultivariateBlackScholesProcess(map(model -> model.σ, models), upper_triangle(ρ, Val(N)))
end
function MultivariateBlackScholesProcess(models::Vararg{BlackScholesProcess, N}) where {N}
    σ = map(model -> model.σ, models)
    return MultivariateBlackScholesProcess(σ, ntuple(_ -> zero(first(σ)), Val(div(N * (N - 1), 2))))
end
MultivariateBlackScholesProcess(model_1::BlackScholesProcess, model_2::BlackScholesProcess, ρ::Number) = MultivariateBlackScholesProcess((model_1.σ, model_2.σ), (ρ,))

# A correlation matrix given with the models of the components (#85: one @non_differentiable function, see checks.jl)
function check_correlation(ρ, models)
    check_dimension(size(ρ, 1) == size(ρ, 2), "The correlation matrix must be square")
    check_dimension(length(models) == size(ρ, 1), "One model per row of the correlation matrix")
    check_domain(isposdef(ρ), ρ, "The correlation matrix must be positive definite")
end
ChainRulesCore.@non_differentiable check_correlation(::Any, ::Any)
check_unit_diagonal(ρ) = check_domain(all(i -> isone(ρ[i, i]), axes(ρ, 1)), ρ, "The diagonal of a correlation matrix must be ones")
ChainRulesCore.@non_differentiable check_unit_diagonal(::Any)

component_count(::MultivariateBlackScholesProcess{N}) where {N} = N

# The pairs i < j row by row, (1, 2), (1, 3), …, (2, 3), …: the place of a pair in the tuple of the correlations, and the pair
# at a place
pair_index(i::Integer, j::Integer, N::Integer) = (i - 1) * N - div(i * (i + 1), 2) + j
function pair_at(k::Integer, N::Integer)
    i = 1
    while k > N - i
        k -= N - i
        i += 1
    end
    return i, i + k
end
upper_triangle(ρ, ::Val{N}) where {N} = ntuple(k -> ρ[pair_at(k, N)...], Val(div(N * (N - 1), 2)))

# The correlation matrix, static: its Cholesky factorization is unrolled Julia code, for every number type
function correlation_matrix(σ::NTuple{N, Number}, ρ::Tuple{Vararg{Number}}) where {N}
    unit = one(first((ρ..., first(σ))))
    return SMatrix{N, N}(ntuple(Val(N * N)) do k
        j, i = fldmod1(k, N)
        return i == j ? unit : ρ[pair_index(min(i, j), max(i, j), N)]
    end)
end

# The standard deviations of the increments of a step: row i has those of the component i along the independent normals
# 1, …, i, σ_i √dt L_ik with L Lᵀ = ρ
function step_factors(model::MultivariateBlackScholesProcess{N}, dt) where {N}
    L = cholesky(Symmetric(correlation_matrix(model.σ, model.ρ))).L
    return ntuple(i -> (stddev = model.σ[i] * sqrt(dt); ntuple(k -> stddev * L[i, k], i)), Val(N))
end
# The drifts of the log prices, as in Black-Scholes
log_drifts(model::MultivariateBlackScholesProcess, unds, rfCurve, dt, Nstep) = map((σ, und) -> step_drifts(rfCurve.r - dividend(und) - σ^2 / 2, dt, Nstep), model.σ, Tuple(unds))

# One step of a component on the paths of one side: dest = src + drift + Σ_k s_k Z_k, one bm_step! per normal, whose rules
# make the model differentiable by every back-end. The partial sums go to two buffers in turn: a kernel never reads the
# array that it writes.
correlated_step!(dest, src, drift, s::Tuple{Any}, Z, buffers) = bm_step!(dest, src, drift, first(s), first(Z))
function correlated_step!(dest, src, drift, s::Tuple, Z, (buffer, other))
    bm_step!(buffer, src, drift, first(s), first(Z))
    return correlated_step!(dest, buffer, zero(drift), Base.tail(s), Base.tail(Z), (other, buffer))
end

function simulate!(S, mcProcess::MultivariateBlackScholesProcess{N}, unds::UnderlyingTuple, rfCurve::AbstractZeroRateCurve, mcBaseData::MonteCarloConfiguration, T::Number) where {N}
    check_maturity(T)
    Nstep = mcBaseData.Nstep
    dt = T / Nstep
    factors = step_factors(mcProcess, dt)
    drifts = log_drifts(mcProcess, unds, rfCurve, dt, Nstep)
    paths = ntuple(i -> S[i], Val(N))
    numtype = eltype(eltype(S))
    foreach(X -> fill!(view(X, :, 1), zero(numtype)), paths)
    sides = map(X -> path_sides(X, mcBaseData), paths)
    Npaths = draws_per_side(first(sides))
    Z = ntuple(_ -> draw_buffer(mcBaseData, typeof(get_rng_type(zero(numtype))), Npaths), Val(N))
    buffers = (draw_buffer(mcBaseData, numtype, Npaths), draw_buffer(mcBaseData, numtype, Npaths))
    for j = 1:Nstep
        foreach(z -> draw_normals!(z, mcBaseData), Z)
        foreach(sides, drifts, factors) do sides_i, drifts_i, s
            drift = drift_of_step(drifts_i, j)
            foreach(sides_i) do (X_, sign_)
                correlated_step!(view(X_, :, j + 1), view(X_, :, j), drift, map(s_k -> sign_ * s_k, s), Z, buffers)
            end
        end
    end
    foreach((X, und) -> exp_paths!(X, und.S0), paths, Tuple(unds))
    return nothing
end

# Sobol: one point of dimension N Nstep per path, the N normals of a step next to each other
function simulate!(S, mcProcess::MultivariateBlackScholesProcess{N}, unds::UnderlyingTuple, rfCurve::AbstractZeroRateCurve, mcBaseData::SobolConfig, T::Number) where {N}
    check_maturity(T)
    Nstep = mcBaseData.Nstep
    dt = T / Nstep
    factors = step_factors(mcProcess, dt)
    drifts = log_drifts(mcProcess, unds, rfCurve, dt, Nstep)
    paths = ntuple(i -> S[i], Val(N))
    numtype = eltype(eltype(S))
    foreach(X -> fill!(view(X, :, 1), zero(numtype)), paths)
    on_sobol_paths(N * Nstep, mcBaseData, typeof(get_rng_type(zero(numtype)))) do i, normals
        for j = 1:Nstep
            foreach(paths, drifts, factors) do X, drifts_i, s
                @inbounds X[i, j+1] = add_normals(X[i, j] + drift_of_step(drifts_i, j), s, normals, N * (j - 1))
            end
        end
    end
    foreach((X, und) -> exp_paths!(X, und.S0), paths, Tuple(unds))
    return nothing
end
# x + Σ_k s_k z_{offset + k}
add_normals(x, ::Tuple{}, normals, offset) = x
@muladd add_normals(x, s::Tuple, normals, offset) = add_normals(x + first(s) * @inbounds(normals[offset+1]), Base.tail(s), normals, offset + 1)
