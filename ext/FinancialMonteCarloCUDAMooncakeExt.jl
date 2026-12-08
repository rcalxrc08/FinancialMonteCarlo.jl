module FinancialMonteCarloCUDAMooncakeExt

# Mooncake rules for the random draws on the GPU (#68). Mooncake cannot differentiate the draws themselves: CURAND reads
# a ScopedValue (`cuRAND.library_rng`) and a kernel launch bitcasts its device pointers. The rules run the draw and give
# its derivative in closed form; as the rules of FinancialMonteCarloMooncakeExt, the pullbacks restore the overwritten
# buffer (see the anatomy of a rule there).

using FinancialMonteCarlo, Mooncake, CUDA
using Mooncake: @is_primitive, MinimalCtx, CoDual, Dual, NoRData, RData, primal, tangent, zero_rdata, arrayify
using FinancialMonteCarlo: MonteCarloConfiguration, add_jump_sizes!, device_draws_and_partials!, draw_normals!, draw_subordinator!, lnm_step!, lnm_variance_and_partials
using Distributions: Gamma, InverseGaussian
using LinearAlgebra: dot
using MuladdMacro: @muladd

const IEEEFloat = Union{Float16, Float32, Float64}

# Standard normals: no parameter, no derivative. The adjoint of what they overwrite is zero.
@is_primitive MinimalCtx Tuple{typeof(draw_normals!), CuArray{<:IEEEFloat}, MonteCarloConfiguration}
function Mooncake.frule!!(::Dual{typeof(draw_normals!)}, Z::Dual{<:CuArray{<:IEEEFloat}}, mcBaseData::Dual{<:MonteCarloConfiguration})
    draw_normals!(primal(Z), primal(mcBaseData))
    fill!(tangent(Z), 0)
    return Z
end
function Mooncake.rrule!!(::CoDual{typeof(draw_normals!)}, Z::CoDual{<:CuArray{<:IEEEFloat}}, mcBaseData::CoDual{<:MonteCarloConfiguration})
    z, dz = primal(Z), tangent(Z)
    z_old = copy(z)
    draw_normals!(z, primal(mcBaseData))
    function draw_normals_pb!!(::NoRData)
        fill!(dz, 0)
        copyto!(z, z_old)
        return NoRData(), NoRData(), zero_rdata(primal(mcBaseData))
    end
    return Z, draw_normals_pb!!
end

# Subordinator increments drawn on the device (Gamma for variance gamma, InverseGaussian for normal inverse Gaussian):
# the pathwise derivative in the two parameters of the law, with the variates of the draw fixed, the one ForwardDiff
# computes with duals through the same kernel.
const DeviceLaw{P} = Union{Gamma{P}, InverseGaussian{P}}
@is_primitive MinimalCtx Tuple{typeof(draw_subordinator!), CuArray{P}, DeviceLaw{P}, MonteCarloConfiguration} where {P <: IEEEFloat}
@muladd function Mooncake.frule!!(::Dual{typeof(draw_subordinator!)}, X::Dual{<:CuArray{P}}, law::Dual{<:DeviceLaw{P}}, mcBaseData::Dual{<:MonteCarloConfiguration}) where {P <: IEEEFloat}
    x, dx = primal(X), tangent(X)
    d1, d2 = similar(x), similar(x)
    device_draws_and_partials!(x, d1, d2, primal(law), primal(mcBaseData))
    t1, t2 = Tuple(tangent(law).fields)
    @. dx = d1 * t1 + d2 * t2
    return X
end
function Mooncake.rrule!!(::CoDual{typeof(draw_subordinator!)}, X::CoDual{<:CuArray{P}}, law::CoDual{L}, mcBaseData::CoDual{<:MonteCarloConfiguration}) where {P <: IEEEFloat, L <: DeviceLaw{P}}
    x, dx = primal(X), tangent(X)
    x_old = copy(x)
    d1, d2 = similar(x), similar(x)
    device_draws_and_partials!(x, d1, d2, primal(law), primal(mcBaseData))
    function draw_subordinator_pb!!(::NoRData)
        dlaw = NamedTuple{fieldnames(L)}((dot(dx, d1), dot(dx, d2)))
        fill!(dx, 0)
        copyto!(x, x_old)
        return NoRData(), NoRData(), RData(dlaw), zero_rdata(primal(mcBaseData))
    end
    return X, draw_subordinator_pb!!
end

# The jumps of Kou and Merton on the device (#100): X[path[k], step[k]:end] += sizes[k], the sizes computed on the host.
# Linear in X and in the sizes: the forward rule adds the tangents of the sizes to the tangent of X; the reverse rule
# gives each size the sum of the cotangent of its row from its grid point on (a reverse cumulative sum on the device,
# read at the jumps), then restores X by subtracting the sizes, as the host rule of FinancialMonteCarloMooncakeExt.
@is_primitive MinimalCtx Tuple{typeof(add_jump_sizes!), CuMatrix{P}, Vector{Int32}, Vector{Int32}, Vector{P}} where {P <: IEEEFloat}
function Mooncake.frule!!(::Dual{typeof(add_jump_sizes!)}, X::Dual{<:CuMatrix{P}}, path::Dual{Vector{Int32}}, step::Dual{Vector{Int32}}, sizes::Dual{Vector{P}}) where {P <: IEEEFloat}
    p, st = primal(path), primal(step)
    add_jump_sizes!(primal(X), p, st, primal(sizes))
    add_jump_sizes!(tangent(X), p, st, tangent(sizes))
    return Mooncake.zero_dual(nothing)
end
function Mooncake.rrule!!(::CoDual{typeof(add_jump_sizes!)}, X::CoDual{<:CuMatrix{P}}, path::CoDual{Vector{Int32}}, step::CoDual{Vector{Int32}}, sizes::CoDual{Vector{P}}) where {P <: IEEEFloat}
    x, dx = primal(X), tangent(X)
    s, ds = primal(sizes), tangent(sizes)
    p, st = primal(path), primal(step)
    add_jump_sizes!(x, p, st, s)
    function add_jump_sizes_pb!!(::NoRData)
        if !isempty(p)
            tail_sums = reverse(cumsum(reverse(dx; dims = 2); dims = 2); dims = 2)
            ds .+= Array(tail_sums[CuArray(p .+ size(x, 1) .* (st .- 1))])
            add_jump_sizes!(x, p, st, -s)
        end
        return NoRData(), NoRData(), NoRData(), NoRData(), NoRData()
    end
    return Mooncake.zero_fcodual(nothing), add_jump_sizes_pb!!
end

# The Euler step of the lognormal mixture on the device (#100), with the closed-form partials of the host rule
# (lnm_variance_and_partials, lnm_step_adjoint! in adjoints.jl): Mooncake's own derivative of the device broadcast gave
# NaN. Per path, the contributions to the tangent or to the adjoints are computed in one broadcast, then summed.
const CuVectorLike{P} = Union{CuVector{P}, SubArray{P, 1, <:CuArray{P}}}
@muladd function lnm_partials(x, z, sign, t, h, carry, σ2_0, η, logw)
    σ2, py, pt, pη, pl = lnm_variance_and_partials(x, t, carry, σ2_0, η, logw)
    zi = sign * z
    sq = sqrt(σ2 * h)
    return σ2, py, pt, pη, pl, sq, zi * sq / (2 * σ2) - h / 2, zi * sq / (2 * h) - σ2 / 2
end
@muladd function lnm_tangent(x, dx, z, dz, sign, t, dt, h, dh, ddrift, carry, dcarry, σ2_0, dσ2_0, η, dη, logw, dlogw)
    _, py, pt, pη, pl, sq, q, qh = lnm_partials(x, z, sign, t, h, carry, σ2_0, η, logw)
    dσ2 = iszero(t) ? dσ2_0 : py * (dx - dcarry) + pt * dt + sum(map(*, pη, dη)) + sum(map(*, pl, dlogw))
    return dx + ddrift + sign * sq * dz + qh * dh + q * dσ2
end
# per path: the adjoints of x and z, then the terms of the scalar adjoints (h, σ2_0 or carry, t, η..., logw...)
@muladd function lnm_adjoint_terms(ȳ, x, z, sign, t, h, carry, σ2_0, η::NTuple{N}, logw::NTuple{N}) where {N}
    _, py, pt, pη, pl, sq, q, qh = lnm_partials(x, z, sign, t, h, carry, σ2_0, η, logw)
    qȳ = ȳ * q  # a new name: q is captured by the closures below, and rebinding it would box it
    return (ȳ + qȳ * py, ȳ * sign * sq, ȳ * qh, qȳ, -qȳ * py, qȳ * pt, map(p -> qȳ * p, pη)..., map(p -> qȳ * p, pl)...)
end
@is_primitive MinimalCtx Tuple{typeof(lnm_step!), CuVectorLike{P}, CuVectorLike{P}, CuVector{P}, Integer, P, P, P, P, P, NTuple{N, P}, NTuple{N, P}} where {N, P <: IEEEFloat}
function Mooncake.frule!!(::Dual{typeof(lnm_step!)}, dest::Dual{<:CuVectorLike{P}}, src::Dual{<:CuVectorLike{P}}, Z::Dual{<:CuVector{P}}, sign::Dual{<:Integer}, t::Dual{P}, h::Dual{P}, drift::Dual{P}, carry::Dual{P}, σ2_0::Dual{P}, η::Dual{NTuple{N, P}}, logw::Dual{NTuple{N, P}}) where {N, P <: IEEEFloat}
    y, dy = arrayify(dest)
    x, dx = arrayify(src)
    z, dz = arrayify(Z)
    sg = primal(sign)
    dy .= lnm_tangent.(x, dx, z, dz, sg, primal(t), tangent(t), primal(h), tangent(h), tangent(drift), primal(carry), tangent(carry), primal(σ2_0), tangent(σ2_0), (primal(η),), (tangent(η),), (primal(logw),), (tangent(logw),))
    lnm_step!(y, x, z, sg, primal(t), primal(h), primal(drift), primal(carry), primal(σ2_0), primal(η), primal(logw))
    return Mooncake.zero_dual(nothing)
end
function Mooncake.rrule!!(::CoDual{typeof(lnm_step!)}, dest::CoDual{<:CuVectorLike{P}}, src::CoDual{<:CuVectorLike{P}}, Z::CoDual{<:CuVector{P}}, sign::CoDual{<:Integer}, t::CoDual{P}, h::CoDual{P}, drift::CoDual{P}, carry::CoDual{P}, σ2_0::CoDual{P}, η::CoDual{NTuple{N, P}}, logw::CoDual{NTuple{N, P}}) where {N, P <: IEEEFloat}
    y, dy = arrayify(dest)
    x, dx = arrayify(src)
    z, dz = arrayify(Z)
    sg = primal(sign)
    t_, h_, μ, c, s0, η_, l_ = primal(t), primal(h), primal(drift), primal(carry), primal(σ2_0), primal(η), primal(logw)
    y_old, z_saved = copy(y), copy(z)
    lnm_step!(y, x, z, sg, t_, h_, μ, c, s0, η_, l_)
    function lnm_step_pb!!(::NoRData)
        terms = lnm_adjoint_terms.(dy, x, z_saved, sg, t_, h_, c, s0, (η_,), (l_,))
        total(k) = sum(v -> v[k], terms)
        dx .+= getindex.(terms, 1)
        dz .+= getindex.(terms, 2)
        ddrift, dh = sum(dy), total(3)
        zero_η = ntuple(_ -> zero(P), Val(N))
        dt, dcarry, dσ2_0, dη, dlogw = iszero(t_) ? (zero(P), zero(P), total(4), zero_η, zero_η) : (total(6), total(5), zero(P), ntuple(k -> total(6 + k), Val(N)), ntuple(k -> total(6 + N + k), Val(N)))
        fill!(dy, 0)
        y .= y_old
        return NoRData(), NoRData(), NoRData(), NoRData(), NoRData(), dt, dh, ddrift, dcarry, dσ2_0, dη, dlogw
    end
    return Mooncake.zero_fcodual(nothing), lnm_step_pb!!
end

end
