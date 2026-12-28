using SpecialFunctions: digamma, erfcx, trigamma
using FinancialToolbox.PrimalValues: innermost_value

# The derivatives of a draw of the subordinator in the parameters of its law (#159, D-034). Not those of the sampler: it accepts,
# rejects or picks a root with a probability that depends on the parameters, and the derivative of that choice is lost, without
# an error. A draw G is differentiated at a fixed probability, F(G; p) = constant with F the distribution function, which holds
# whatever sampler drew G and needs no other random number:
#     dG/dp = -(∂F/∂p)(G; p) / f(G; p),   f the density.
# The two functions below are shared by the dual numbers, the rules of Mooncake and Enzyme, and the kernels of the CUDA extension:
# scalars, no allocation, no exception. Float32 goes through the Float64 formulas, as the normal quantiles (paths.jl).

# The laws whose draws have a derivative here
const LawWithPartials{T} = Union{Gamma{T}, InverseGaussian{T}}

# draw_partials(law, x): the partial derivatives of the draw x of law in each of its two parameters, in the order of params(law).
# The type of the formulas:
partials_type(x, law) = promote_type(typeof(x), partype(law), Float64)

# Inverse Gaussian, μ and λ. The exponentials of F and of f cancel, and what is left is the Mills ratio of the normal law at
# b = sqrt(λ/x) (x/μ + 1), an erfcx: ∂x/∂μ = (2λ/μ²) sqrt(x³/λ) Mills(b). The law scales, μ ∂x/∂μ + λ ∂x/∂λ = x.
@inline mills_ratio(b) = sqrt(oftype(b, π) / 2) * erfcx(b / sqrt(oftype(b, 2)))
@muladd function draw_partials(law::InverseGaussian, x)
    R = partials_type(x, law)
    G, μ, λ = R(x), R(law.μ), R(law.λ)
    G > 0 || return zero(x), zero(x)
    b = sqrt(λ / G) * (G / μ + 1)
    dμ = 2 * λ / (μ * μ) * G * sqrt(G / λ) * mills_ratio(b)
    return oftype(x, dμ), oftype(x, (G - μ * dμ) / λ)
end

# Gamma, shape α and scale θ: x = θ z, with z a draw of scale 1.
function draw_partials(law::Gamma, x)
    R = partials_type(x, law)
    α, θ = R(law.α), R(law.θ)
    z = R(x) / θ
    dz, _ = standard_gamma_derivatives(α, z, Val(false))
    return oftype(x, θ * dz), oftype(x, z)
end

# The second derivatives of a draw, (∂²x/∂p₁², ∂²x/∂p₁∂p₂, ∂²x/∂p₂²), for numbers that carry a second order (nested dual numbers).
# Inverse Gaussian: ∂²x/∂μ∂λ from the first partial, and the other two from the derivative of the scaling relation.
@muladd function draw_second_partials(law::InverseGaussian, x)
    R = partials_type(x, law)
    G, μ, λ = R(x), R(law.μ), R(law.λ)
    G > 0 || return zero(x), zero(x), zero(x)
    s = sqrt(λ / G)
    b = s * (G / μ + 1)
    M = mills_ratio(b)
    dμ = 2 * λ / (μ * μ) * G / s * M
    dλ = (G - μ * dμ) / λ
    dlogM = b - 1 / M  # the derivative of log(Mills(b))
    dμλ = dμ * ((1 + dlogM * b) / (2 * λ) + (3 / (2 * G) + dlogM * s * (1 / μ - 1 / G) / 2) * dλ)
    return oftype(x, -λ * dμλ / μ), oftype(x, dμλ), oftype(x, -μ * dμλ / λ)
end
function draw_second_partials(law::Gamma, x)
    R = partials_type(x, law)
    α, θ = R(law.α), R(law.θ)
    dz, d2z = standard_gamma_derivatives(α, R(x) / θ, Val(true))
    return oftype(x, θ * d2z), oftype(x, dz), zero(x)
end

# Gauss-Legendre on [0, 1]: the nodes are the eigenvalues of the Jacobi matrix of the Legendre polynomials (Golub and Welsch, 1969)
function gauss_legendre(n::Integer)
    nodes, vectors = eigen(SymTridiagonal(zeros(n), [k / sqrt(4 * k^2 - 1) for k = 1:(n-1)]))
    return Tuple((1 .+ nodes) ./ 2), Tuple(vectors[1, :] .^ 2)
end
const GAMMA_NODES, GAMMA_WEIGHTS = gauss_legendre(32)
# The quadratures stop where the integrand is exp(-40)
const GAMMA_CUTOFF = 40
# The shapes under which the series is used: about 30 terms at this one
const GAMMA_SERIES_SHAPE = 8

# The derivative in the shape α of a draw z of the gamma law of scale 1 and, with Val(true), the second one (zero otherwise).
# With w(t) = f(t)/f(z), ∂F/∂α / f(z) is the integral of (log(t) - ψ(α)) w(t) on (0, z), or on (z, ∞) with the other sign. As the
# implicit reparameterization of Figurnov, Mohamed and Mnih (2018), whose series and continued fraction (Moore, 1982, AS 187)
# are replaced here by three forms in which all the terms have the same sign, so that nothing cancels:
# - z over about α + 1/2, that is log(z) > ψ(α + 1): the integral on (z, ∞), with t = z exp(u);
# - z under it, α >= 8: the integral on (0, z), with t = z exp(-u);
# - z under it, α < 8: the power series of F, differentiated term by term. Written with ψ(α + 1) and the terms from 1, it has
#   none of the 1/α of ψ(α) and of the first term, which cancel for a small shape.
# The integrals are Gauss-Legendre sums up to an upper bound of the point where the integrand is exp(-40): the same work for
# every shape, where the series and the fraction need about sqrt(α) terms. Largest relative error of ∂z/∂α, against BigFloat: 6.2e-14
# for α from 1e-4 to 1e3, 3.6e-13 at 1e5; 5.8e-8 for Float32 inputs (references/autodiff.md).
@muladd function standard_gamma_derivatives(α::R, z::R, ::Val{second}) where {R, second}
    # A draw of a small shape is often zero, exp(-e / α) under the smallest number: so are its derivatives
    z > 0 || return zero(z), zero(z)
    ℓ = log(z) - digamma(α + 1)
    L = ℓ + 1 / α # log(z) - ψ(α)
    C = GAMMA_CUTOFF
    if ℓ <= 0 && α < GAMMA_SERIES_SHAPE
        term, s0, s1, s2 = one(R), one(R), zero(R), zero(R) # the sum of zⁿ / ((α + 1) … (α + n)), minus its derivative, the second
        h1, h2 = zero(R), zero(R)
        n = 0
        while n < 200 # never reached: 60 terms at the most
            n += 1
            a = 1 / (α + n)
            term *= z * a
            h1 += a
            h2 += a * a
            s0 += term
            s1 += term * h1
            s2 += term * (h1 * h1 + h2)
            term * (1 + h1) <= eps(R) / 8 * (s1 - ℓ) && break
        end
        ratio = z / α * s0 # F / f
        q = ℓ - s1 / s0  # ∂log(F)/∂α
        dz = -ratio * q
        second || return dz, zero(z)
        integral = ratio * (q * q + s2 / s0 - (s1 / s0)^2 - trigamma(α + 1))
    else
        upper = ℓ > 0
        # upper bounds from exp(u) - 1 - u >= u²/2, and from u - 1 + exp(-u) >= u²/(2 + u)
        umax = if upper
            c = C / z
            min(log1p(c + sqrt(2 * c)), C / (z - α))
        else
            c = C - 2 * (α - z)
            (c + sqrt(c * c + 8 * α * C)) / (2 * α)
        end
        sign_ = upper ? one(R) : -one(R)
        ψ1 = second ? trigamma(α) : zero(R)
        m1, m2 = zero(R), zero(R)
        for k = 1:length(GAMMA_NODES)
            u = sign_ * umax * R(@inbounds GAMMA_NODES[k])
            w = R(@inbounds GAMMA_WEIGHTS[k]) * exp(α * u - z * expm1(u))
            v = L + u
            m1 += w * v
            m2 += w * (v * v - ψ1)
        end
        dz = sign_ * z * umax * m1
        second || return dz, zero(z)
        integral = -sign_ * z * umax * m2
    end
    # d²z/dα² = -(∂²F/∂α² + 2 ∂f/∂α z' + ∂f/∂z z'²) / f
    return dz, -(integral + 2 * L * dz + ((α - 1) * (dz / z) - dz) * dz)
end

# A law whose parameters are dual numbers, as its values and the infinitesimal part of its two parameters: dual numbers whose value
# is zero. The numbers are drawn from the values, so they are those of a law of plain numbers, then each gets its derivative.
struct DifferentiatedLaw{L <: LawWithPartials, D <: Number, D2 <: Number}
    values::L
    first_order::Tuple{D, D}
    second_order::Tuple{D2, D2, D2}  # half the products of the first ones
    has_second_order::Bool           # nested dual numbers: the products are not zero
end
law_at(::Gamma, α, θ) = Gamma(α, θ; check_args = false)
law_at(::InverseGaussian, μ, λ) = InverseGaussian(μ, λ; check_args = false)
function DifferentiatedLaw(law::LawWithPartials)
    p1, p2 = params(law)
    v1, v2 = innermost_value(p1), innermost_value(p2)
    δ1, δ2 = p1 - v1, p2 - v2
    products = (δ1 * δ1, δ1 * δ2, δ2 * δ2)
    # The formulas stop at the second order: an error, not a derivative without some of its terms
    third_order = is_not_zero(δ1 * products[1]) || is_not_zero(δ1 * products[2]) || is_not_zero(δ2 * products[2]) || is_not_zero(δ2 * products[3])
    check_argument(!third_order, "the derivatives in the parameters of the law of a subordinator (κ, the maturity) stop at the second order")
    # a tracked number (ReverseDiff) hides its derivatives: with them always
    has_second_order = !isbits(δ1) || any(is_not_zero, products)
    return DifferentiatedLaw(law_at(law, v1, v2), (δ1, δ2), (products[1] / 2, products[2], products[3] / 2), has_second_order)
end
# Whether a number with value zero has any derivative, which == and iszero do not see for every type of dual numbers. The sum
# turns the negative zeros into zeros.
is_not_zero(x) = isbits(x) ? x + zero(x) !== zero(x) : x != zero(x)

@muladd function differentiated_draw(law::DifferentiatedLaw, x)
    δ1, δ2 = law.first_order
    d1, d2 = draw_partials(law.values, x)
    y = x + d1 * δ1 + d2 * δ2
    law.has_second_order || return y
    d11, d12, d22 = draw_second_partials(law.values, x)
    δ11, δ12, δ22 = law.second_order
    return y + d11 * δ11 + d12 * δ12 + d22 * δ22
end

# What the simulations draw from: the law itself if it holds plain numbers. For the other laws the derivatives are those of the
# sampler, which are right only if it is a smooth function of random numbers that do not depend on the parameters.
const PlainNumber = Union{AbstractFloat, Integer, Rational, AbstractIrrational}
differentiable_law(law::LawWithPartials{<:PlainNumber}) = law
differentiable_law(law::LawWithPartials) = DifferentiatedLaw(law)
function differentiable_law(law::Distribution)
    smooth_sampler(law) && return law
    check_argument(partype(law) <: PlainNumber, UNKNOWN_DERIVATIVE)
    return unknown_derivative(law)
end
const UNKNOWN_DERIVATIVE = "the derivative of the draws in the parameters of this law is not known: it is for Gamma, InverseGaussian and the laws of FinancialMonteCarlo.smooth_sampler, to which a method can add a law"
# The law itself. Mooncake and Enzyme differentiate plain numbers, so the check above does not see them: their rules of this function
# stop the derivative of the sampler, with an error in forward mode and NaN in reverse mode, where a law of constants, which
# is fine, looks the same.
unknown_derivative(law) = law
# Whether the sampler of a law is smooth in the parameters: one random number transformed, with no choice that depends on them
smooth_sampler(::Distribution) = false
smooth_sampler(::Union{Exponential, Frechet, LogNormal, LogUniform, Pareto, Rayleigh, Weibull}) = true
smooth_sampler(law::AffineDistribution) = smooth_sampler(law.ρ)

# The draws, on the host
draw!(rng, x, law::Distribution) = rand!(rng, law, x)
function draw!(rng, x, law::DifferentiatedLaw)
    values = rand!(rng, law.values, Vector{partype(law.values)}(undef, length(x)))
    @inbounds for i in eachindex(x, values)
        x[i] = differentiated_draw(law, values[i])
    end
    return x
end
@inline draw(rng, law::Distribution) = rand(rng, law)
draw(rng, law::DifferentiatedLaw) = differentiated_draw(law, rand(rng, law.values))

# sqrt(x) for an increment x. A draw of a small shape can be zero, with a zero derivative, and that of its square root is zero too:
# the rule of sqrt would give 0 / 0. Plain numbers keep the sqrt: for Mooncake and Enzyme the adjoint of the draws skips the zeros.
sqrt_increment(x) = iszero(x) ? zero(x) : sqrt(x)
sqrt_increment(x::AbstractFloat) = sqrt(x)
