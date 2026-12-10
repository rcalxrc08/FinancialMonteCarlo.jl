module FinancialMonteCarloCUDAExt

using CUDA
using ChainRulesCore
using Random
using Adapt
using Distributions: Gamma, InverseGaussian
using FinancialMonteCarlo: @muladd, AbstractCudaMode, BinaryEuropeanOption, EuropeanOption, integral, payout_strike, values_at_maturity, AbstractMonteCarloConfiguration, AbstractSmile, AbstractZeroRateCurve, AmericanPayoff, AsianPayoff, BarrierPayoff, BermudanPayoff, CudaMode, FiniteActivityProcess, HostAdaptor, MonteCarloConfiguration, PathDependentPayoff, get_rng_type, host_rng, lnm_euler, path_order, maturity, payoff_by_rows, smile_payoffs, to_mode
import FinancialMonteCarlo: add_jump_sizes!, lnm_step!, array_type, device_draws_and_partials!, draw_normals!, draw_subordinator!, mode_adaptor, payoff, seed_device!

# Everything the GPU changes, by the mode: where the arrays live and the generator to seed.
array_type(::AbstractCudaMode) = CuArray
# CuArray and not cu, that would convert to Float32
mode_adaptor(::AbstractCudaMode) = CuArray
Adapt.adapt_storage(::HostAdaptor, x::CuArray) = Array(x)
seed_device!(::AbstractCudaMode, seed::Integer) = CUDA.seed!(seed)

# And by the type of the arrays: the normals of a CuArray come from CURAND.
draw_normals!(Z::CuArray, ::MonteCarloConfiguration) = randn!(Z)

# One thread per element of x, which draws it with the generator of the device. The generator is seeded at every launch
# from the host generator of the configuration, so that set_seed! makes the draws reproducible (CUDA.seed! does not
# reach the generator of the kernels).
function device_sampler_kernel!(x, law, seed::UInt32, ::Type{U}) where {U}
    Random.seed!(Random.default_rng(), seed)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if i <= length(x)
        @inbounds x[i] = device_draw(law, U)
    end
    return
end
# The same draws (same seed, same variates) with their partial derivatives in the two parameters of the law, in d1 and
# d2: the pathwise derivative of the reverse rule of the Mooncake extension (#68), the one ForwardDiff gets from duals.
function device_partials_kernel!(x, d1, d2, law, seed::UInt32, ::Type{U}) where {U}
    Random.seed!(Random.default_rng(), seed)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if i <= length(x)
        @inbounds x[i], d1[i], d2[i] = device_draw_and_partials(law, U)
    end
    return
end
# kernel! and args are only passed on to @cuda: typed, so that the host side is compiled for them (#104).
function device_launch!(kernel!::K, x::CuArray, mcBaseData::MonteCarloConfiguration, args::Vararg{Any, N}) where {K, N}
    seed = rand(host_rng(mcBaseData), UInt32)
    U = typeof(get_rng_type(zero(eltype(x))))
    threads = 256
    @cuda threads = threads blocks = cld(length(x), threads) kernel!(x, args..., seed, U)
    return x
end
device_draws!(x::CuArray, law, mcBaseData::MonteCarloConfiguration) = device_launch!(device_sampler_kernel!, x, mcBaseData, law)
device_draws_and_partials!(x::CuArray, d1::CuArray, d2::CuArray, law, mcBaseData::MonteCarloConfiguration) = device_launch!(device_partials_kernel!, x, mcBaseData, d1, d2, law)

# Marsaglia and Tsang (2000): a gamma variate of shape α >= 1 by rejection, with acceptance above 95%; for α < 1 the
# variate of shape α + 1 times U^(1 / α). The variates are the accepted normal x and the uniform of the boost (one
# when α >= 1); the draw is θ d (1 + c x)^3, d = a - 1/3, c = 1 / sqrt(9 d), times the boost.
@muladd function gamma_variates(α, ::Type{U}) where {U}
    boost = α < 1
    d = (boost ? α + 1 : α) - 1 // 3
    c = 1 / sqrt(9 * d)
    while true
        x = randn(U)
        v = 1 + c * x
        v <= 0 && continue
        v = v * v * v
        u = rand(U)
        x2 = x * x
        if u < 1 - 331 // 10000 * x2 * x2 || log(u) < x2 / 2 + d * (1 - v + log(v))
            return x, d, c, boost ? rand(U) : one(U)
        end
    end
end
@muladd function device_draw(law::Gamma, ::Type{U}) where {U}
    x, d, c, b = gamma_variates(law.α, U)
    w = 1 + c * x
    return d * (w * w * w) * b^(1 / law.α) * law.θ
end
# With the variates fixed: d g / d a = w^3 - 3/2 c x w^2 (dc/dd = -c / 2d), and the boost adds -g log(b) / α^2.
@muladd function device_draw_and_partials(law::Gamma, ::Type{U}) where {U}
    α, θ = law.α, law.θ
    x, d, c, b = gamma_variates(α, U)
    w = 1 + c * x
    w2 = w * w
    v = w2 * w
    boost = b^(1 / α)
    g = d * v * boost
    dg = (v - 3 * c * x * w2 / 2) * boost - g * log(b) / (α * α)
    return g * θ, dg * θ, g
end
# Michael, Schucany and Haas (1976): an inverse Gaussian variate from one normal and one uniform.
@muladd function inverse_gaussian_root(μ, λ, y)
    s = sqrt(4 * μ * λ * y + μ * μ * y * y)
    return μ + μ * μ * y / (2 * λ) - μ / (2 * λ) * s, s
end
@muladd function device_draw(law::InverseGaussian, ::Type{U}) where {U}
    μ, λ = law.μ, law.λ
    ν = randn(U)
    x, _ = inverse_gaussian_root(μ, λ, ν * ν)
    return rand(U) <= μ / (μ + x) ? x : μ * μ / x
end
# The partials of the smaller root x in μ and λ; the other branch is μ^2 / x. At y = 0 (s = 0) the root is μ.
@muladd function device_draw_and_partials(law::InverseGaussian, ::Type{U}) where {U}
    μ, λ = law.μ, law.λ
    ν = randn(U)
    y = ν * ν
    x, s = inverse_gaussian_root(μ, λ, y)
    dx_dμ, dx_dλ = if s > 0
        ds_dμ = (2 * λ * y + μ * y * y) / s
        ds_dλ = 2 * μ * y / s
        1 + μ * y / λ - s / (2 * λ) - μ / (2 * λ) * ds_dμ, (μ * s - μ * μ * y) / (2 * λ * λ) - μ / (2 * λ) * ds_dλ
    else
        one(x), zero(x)
    end
    rand(U) <= μ / (μ + x) && return x, dx_dμ, dx_dλ
    z = μ * μ / x
    return z, 2 * μ / x - z / x * dx_dμ, -z / x * dx_dλ
end

# The subordinators of variance gamma and normal inverse Gaussian are drawn on the device; any other law on the host,
# with Distributions, and copied.
const DeviceLaw = Union{Gamma, InverseGaussian}
draw_subordinator!(dt_s::CuArray, law, mcBaseData::MonteCarloConfiguration) = copyto!(dt_s, rand(host_rng(mcBaseData), law, length(dt_s)))
draw_subordinator!(dt_s::CuArray, law::DeviceLaw, mcBaseData::MonteCarloConfiguration) = device_draws!(dt_s, law, mcBaseData)

# The jump times and sizes are drawn on the host as a list, sorted by path, and added by one kernel with a thread per
# element of X: it sums the jumps of its path up to its column, so that the writes are contiguous (a thread per path
# writing along its row was 4 times slower).
function jumps_kernel!(X, offsets, steps, sizes)
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    Nsim = size(X, 1)
    if idx <= length(X)
        i = (idx - 1) % Nsim + 1
        j = (idx - 1) ÷ Nsim + 1
        @inbounds begin
            first_jump = offsets[i]
            last_jump = offsets[i+1] - 1
            if first_jump <= last_jump
                jumps = zero(eltype(sizes))
                for k = first_jump:last_jump
                    jumps += ifelse(steps[k] <= j, sizes[k], zero(eltype(sizes)))
                end
                X[idx] += jumps
            end
        end
    end
    return
end
# The device paths take the jumps as the host ones (add_jump_matrix!, fa_levy.jl): their grid points and uniforms drawn on
# the host (record_jumps), their sizes computed there from the parameters (jump_sizes), then added here, sorted by path
# and uploaded, by the kernel above. The addition is linear in X and in the sizes, which the Mooncake rule of the pair
# extension uses (#100): no kernel launch is differentiated.
function add_jump_sizes!(X::CuMatrix, path::AbstractVector{<:Integer}, step::AbstractVector{<:Integer}, sizes::AbstractVector)
    isempty(path) && return
    offsets, order = path_order(path, size(X, 1))
    threads = 256
    @cuda threads = threads blocks = cld(length(X), threads) jumps_kernel!(X, CuArray(offsets), CuArray(step[order]), CuArray(sizes[order]))
    return
end

# The Euler step of the lognormal mixture on the device: the volatilities and the log weights go to the broadcast as
# scalars, not as tuples, since Mooncake threads the derivatives of a device broadcast only through arrays and real
# scalars (#100); a field-less callable rebuilds the tuples in the thread. The same lnm_euler as the host step.
struct LNMEuler{N} end
@inline (::LNMEuler{N})(x, t, h, drift, sign, z, carry, σ2_0, ηl::Vararg{Any, M}) where {N, M} = lnm_euler(x, t, h, drift, sign * z, carry, σ2_0, ntuple(i -> ηl[i], Val(N)), ntuple(i -> ηl[N+i], Val(N)))
function lnm_step!(dest::AnyCuArray, src, Z, sign, t, h, drift, carry, σ2_0, η::NTuple{N}, logw::NTuple{N}) where {N}
    dest .= LNMEuler{N}().(src, t, h, drift, sign, Z, carry, σ2_0, η..., logw...)
    return nothing
end

# European and binary payoffs: the broadcast takes the strike and the flag as arguments, not a closure over the option,
# since Mooncake differentiates a broadcast on the device only through arrays and scalars (#68).
function payoff(S::CuMatrix{num}, euPayoff::Union{EuropeanOption, BinaryEuropeanOption}, rfCurve::AbstractZeroRateCurve, mcBaseData::AbstractMonteCarloConfiguration, T1::num2 = maturity(euPayoff)) where {num <: Number, num2 <: Number}
    ST = values_at_maturity(S, euPayoff.T, T1, mcBaseData)
    discount = exp(-integral(rfCurve.r, euPayoff.T))
    K, isCall, P = euPayoff.K, euPayoff.isCall, typeof(euPayoff)
    return @. payout_strike(ST, K, isCall, P) * discount
end

# Barrier and Asian payoffs are reductions of the rows of the paths, which run on the device (payoff_by_rows, as on the
# host; a new Asian payoff needs its asian_payout). The other path dependent
# engines index the paths, and the Longstaff-Schwartz regressions need the host.
for payoff_type in (PathDependentPayoff, Union{AmericanPayoff, BermudanPayoff})
    @eval payoff(S::CuMatrix{num}, payoff_::$payoff_type, rfCurve::AbstractZeroRateCurve, mcBaseData::AbstractMonteCarloConfiguration, T1::num2 = maturity(payoff_)) where {num <: Number, num2 <: Number} = payoff(collect(S), payoff_, rfCurve, mcBaseData, T1)
end
payoff(S::CuMatrix{num}, payoff_::Union{BarrierPayoff, AsianPayoff}, rfCurve::AbstractZeroRateCurve, mcBaseData::AbstractMonteCarloConfiguration, T1::num2 = maturity(payoff_)) where {num <: Number, num2 <: Number} = payoff_by_rows(S, payoff_, rfCurve, mcBaseData, T1)

# The smile moves to the device first (to_mode), so that a smile with its strikes on the host is priced on the GPU. The
# result stays on the GPU.
payoff(S::CuMatrix, smile::AbstractSmile, rfCurve::AbstractZeroRateCurve, mcBaseData::AbstractMonteCarloConfiguration, T1::Number = maturity(smile)) = smile_payoffs(S, to_mode(smile, CudaMode()), rfCurve, mcBaseData, T1)

end
