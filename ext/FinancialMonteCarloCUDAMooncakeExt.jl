module FinancialMonteCarloCUDAMooncakeExt

# Mooncake rules for the random draws on the GPU (#68). Mooncake cannot differentiate the draws themselves: CURAND reads
# a ScopedValue (`cuRAND.library_rng`) and a kernel launch bitcasts its device pointers. The rules run the draw and give
# its derivative in closed form; as the rules of FinancialMonteCarloMooncakeExt, the pullbacks restore the overwritten
# buffer (see the anatomy of a rule there).

using FinancialMonteCarlo, Mooncake, CUDA
using Mooncake: @is_primitive, MinimalCtx, CoDual, Dual, NoRData, RData, primal, tangent, zero_rdata
using FinancialMonteCarlo: MonteCarloConfiguration, device_draws_and_partials!, draw_normals!, draw_subordinator!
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

end
