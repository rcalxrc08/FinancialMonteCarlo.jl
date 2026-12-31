include("../testutils.jl")
using FinancialMonteCarlo: StandardMC, BrownianMotion, GeometricBrownianMotion, SubordinatedBrownianMotion
using ForwardDiff, Distributions
using Random: MersenneTwister, Xoshiro
using ForwardDiff: Dual
using FinancialToolbox.PrimalValues: innermost_value

# The number type of the paths and of the prices is read from the types of the fields of the inputs (#147): a dual number in
# any field reaches it, one level of dual numbers above another too, and it is inferred.
const FMC = FinancialMonteCarlo
dual(x) = Dual{:inner}(x, 1.0)
nested(x) = Dual{:outer}(dual(x), dual(0.0))
const curve = RateCurve((0.01, 0.02), (0.5, 1.0))

# every model and engine as a function of its first parameter and of its last one
const makers = (
    BlackScholes = (x, y) -> BlackScholesProcess(0.2 * x * y),
    Bachelier = (x, y) -> BachelierProcess(20.0 * x * y),
    Heston = (x, y) -> HestonProcess(0.2 * x, 0.2, 0.1, 1.5, -0.5, 0.04 * y),
    Kou = (x, y) -> KouProcess(0.2 * x, 3.0, 0.3, 9.0, 5.0 * y),
    Merton = (x, y) -> MertonProcess(0.2 * x, 3.0, -0.05, 0.1 * y),
    VarianceGamma = (x, y) -> VarianceGammaProcess(0.2 * x, -0.03, 0.16 * y),
    NormalInverseGaussian = (x, y) -> NormalInverseGaussianProcess(0.2 * x, -0.03, 0.16 * y),
    LogNormalMixture = (x, y) -> LogNormalMixture((0.2 * x, 0.3 * x), (0.4 * y,)),
    ShiftedHeston = (x, y) -> ShiftedProcess(HestonProcess(0.2 * x, 0.2, 0.1, 1.5, -0.5, 0.04), 0.1 * y),
    ShiftedMixture = (x, y) -> ShiftedProcess(LogNormalMixture((0.2, 0.3), (0.4 * x,)), 0.1 * y),
    MultivariateBlackScholes = (x, y) -> MultivariateBlackScholesProcess((0.2 * x, 0.3 * x), (0.4 * y,)),
    OneComponent = (x, y) -> MultivariateBlackScholesProcess(BlackScholesProcess(0.2 * x * y)),
    BrownianMotion = (x, y) -> BrownianMotion(0.2 * x, 0.01 * y),
    BrownianMotionOnCurve = (x, y) -> BrownianMotion(0.2 * x, curve * y),
    GeometricBrownianMotion = (x, y) -> GeometricBrownianMotion(0.2 * x, 0.01, 100.0 * y),
    GeometricBrownianMotionOnCurves = (x, y) -> GeometricBrownianMotion(0.2 * x, curve - curve * y, 100.0),
    SubordinatedBrownianMotion = (x, y) -> SubordinatedBrownianMotion(0.2 * x, 0.01, -0.03 * y, Gamma(1.0, 0.2)),
    SubordinatedBrownianMotionOnCurve = (x, y) -> SubordinatedBrownianMotion(0.2 * x, curve * y, -0.03, Gamma(1.0, 0.2))
)
# a number, not its type: @inferred accepts any type for a function that returns a type
zero_of(args...) = zero(FMC.price_type(args...))

@testset "$name" for (name, make) in pairs(makers)
    @test typeof(@inferred zero_of(make(1.0, 1.0))) === Float64
    for number in (dual, nested)
        expected = typeof(number(1.0))
        @test typeof(@inferred zero_of(make(number(1.0), 1.0))) === expected
        @test typeof(@inferred zero_of(make(1.0, number(1.0)))) === expected
        # next to a market of plain numbers, and plain next to a market of dual numbers
        @test typeof(@inferred zero_of(make(1.0, number(1.0)), und, rfCurve)) === expected
        @test typeof(@inferred zero_of(make(1.0, 1.0), Underlying(S0, curve * number(1.0)), rfCurve)) === expected
        @test typeof(@inferred zero_of(make(1.0, 1.0), und, ZeroRate(curve - number(1.0) * curve))) === expected
    end
end

@testset "Float32 stays Float32" begin
    @test typeof(@inferred zero_of(ShiftedProcess(KouProcess(0.2f0, 3.0f0, 0.3f0, 9.0f0, 5.0f0), 0.1f0), Underlying(100.0f0), ZeroRate(0.02f0))) === Float32
    # the parameters of the law of the subordinator do not count
    @test typeof(@inferred zero_of(SubordinatedBrownianMotion(0.2f0, 0.01f0, -0.03f0, Gamma(1.0, 0.2)))) === Float32
end

# The exponential of the paths on the host (D-036) against that of Base: Black-Scholes without rates is the exponential of a Brownian motion. A
# generator of its own for each simulation, which does not reset it.
@testset "The exponential of the paths, $F" for F in (Float32, Float64)
    σ = F(0.2)
    config() = MonteCarloConfiguration(Nsim_small, Nstep_small; rng = MersenneTwister(1))
    log_paths = simulate(BrownianMotion(σ, -σ^2 / 2), config(), F(1))
    paths = simulate(BlackScholesProcess(σ), Underlying(F(100), zero(F)), ZeroRate(zero(F)), config(), F(1))
    @test paths isa Matrix{F}
    @test maximum(abs, paths ./ (100 .* exp.(log_paths)) .- 1) <= 4 * eps(F)
end

# The normals of a Float32 simulation (D-037): more paths than a block of them and not a multiple of it, antithetic too, and the same law. The
# Brownian motion of one step is its normals; 4.5 standard errors.
@testset "Float32 normals, $(nameof(typeof(rng))), $Nsim_ paths" for rng in (MersenneTwister(1), Xoshiro(1)), Nsim_ in (1, 2048, 5000, 100_000)
    normals() = simulate(BrownianMotion(1.0f0, 0.0f0), MonteCarloConfiguration(Nsim_, 1; rng = copy(rng)), 1.0f0)[:, 2]
    z = normals()
    @test z isa Vector{Float32}
    @test z == normals()
    @test allunique(z) || Nsim_ > 5000
    if Nsim_ >= 5000
        moments = (sum(z), sum(abs2, z), sum(x -> x^3, z), sum(x -> x^4, z)) ./ Nsim_
        errors = sqrt.((1, 2, 15, 96) ./ Nsim_)
        @test all(abs.(moments .- (0, 1, 0, 3)) .<= 4.5 .* errors)
    end
end

# The normals under dual numbers have the type of the value (D-038): on Float32 nothing is promoted, and the values of the paths are those of
# the paths without derivatives. A generator of its own for each simulation, which does not reset it.
@testset "Dual numbers on Float32: $name" for (name, model) in pairs((BlackScholes = x -> BlackScholesProcess(0.2f0 * x), Heston = x -> HestonProcess(0.2f0 * x, 0.2f0, 0.1f0, 1.5f0, -0.5f0, 0.04f0), Kou = x -> KouProcess(0.2f0 * x, 3.0f0, 0.3f0, 9.0f0, 5.0f0)))
    for sampling in (StandardMC(), AntitheticMC(), SobolMC()), x in (Dual{:inner}(1.0f0, 1.0f0), Dual{:outer}(Dual{:inner}(1.0f0, 1.0f0), Dual{:inner}(0.0f0, 0.0f0)))
        paths(y) = simulate(model(y), Underlying(100.0f0, 0.01f0), ZeroRate(0.02f0), MonteCarloConfiguration(Nsim_small, Nstep_small; sampling, rng = MersenneTwister(1)), 1.0f0)
        dual_paths = paths(x)
        @test eltype(dual_paths) === typeof(x)
        @test maximum(abs, innermost_value.(dual_paths) ./ paths(1.0f0) .- 1) <= 1e-5
    end
end

# A model of a user: no parameter for the number type, fields of any of the known kinds
struct VolatilityTable{V <: AbstractVector, B <: FMC.BaseProcess, C} <: FMC.SingleNameProcess
    values::V
    base::B
    curve::C
end
struct Unknown end
@testset "a user's model" begin
    model(x, y, z) = VolatilityTable([0.2 * x, 0.3 * x], BlackScholesProcess(0.2 * y), curve * z)
    @test typeof(@inferred zero_of(model(1.0, 1.0, 1.0))) === Float64
    for args in ((nested(1.0), 1.0, 1.0), (1.0, nested(1.0), 1.0), (1.0, 1.0, nested(1.0)))
        @test typeof(@inferred zero_of(model(args...))) === typeof(nested(1.0))
    end
    # a field of an unknown type is an error, not a number type that ignores it
    @test_throws MethodError zero_of(VolatilityTable([0.2], BlackScholesProcess(0.2), Unknown()))
end
