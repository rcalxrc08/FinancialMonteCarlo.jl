# Automatic differentiation of prices simulated on the GPU (CudaMode), with the backends of the CPU suite: ForwardDiff,
# Enzyme (forward and reverse) and Mooncake (forward and reverse). Run by hand, it needs a GPU and Julia ≤ 1.13.3 for
# Enzyme:
#     julia --project=<env with CUDA, Enzyme, Mooncake, ForwardDiff, Test and this package> test/cuda/test_ad_cuda.jl
# The reference is a central finite difference on the same paths (the seed is reset at every call). The rules of the
# kernels (src/02_models/models/adjoints.jl) are for arrays on the host: on the GPU every backend differentiates the
# generic code, except the draws, which have Mooncake rules (ext/FinancialMonteCarloCUDAMooncakeExt.jl). The
# combinations that do not work yet are marked broken (with the error they throw printed) or skipped. κ and the maturity of
# normal inverse Gaussian and variance gamma are parameters of the law of the subordinator: their derivative is not the finite
# difference on the same random numbers (#159), so they are compared with the exact derivatives, in the second testset.
using Test, FinancialMonteCarlo, CUDA, ForwardDiff, Mooncake, Enzyme
using Distributions: Gamma, InverseGaussian
const FMC = FinancialMonteCarlo

const T, K = 1.0, 100.0
const mc = MonteCarloConfiguration(2_000, 10; mode = CudaMode(), seed = 1)
const x0 = [100.0, 0.2, 0.02, 0.01] # S0, σ, r, d
const models = (BlackScholes = x -> BlackScholesProcess(x[2]), Bachelier = x -> BachelierProcess(100 * x[2]), Heston = x -> HestonProcess(0.5, x[2], 0.0, 2.0, -0.7, 0.04), Kou = x -> KouProcess(x[2], 3.0, 0.3, 30.0, 20.0), LogNormalMixture = x -> LogNormalMixture((x[2], 0.3), (0.5,)), NormalInverseGaussian = x -> NormalInverseGaussianProcess(x[2], -0.1, 0.2), VarianceGamma = x -> VarianceGammaProcess(x[2], -0.1, 0.2))

# Central differences on the same paths: the payoff is smooth in the parameters along the paths (European call)
function finite_differences(f, x; h = 1e-5)
    return [(f(x .+ h .* (1:length(x) .== i)) - f(x .- h .* (1:length(x) .== i))) / (2h) for i in eachindex(x)]
end

const backends = (ForwardDiff = f -> ForwardDiff.gradient(f, x0), EnzymeForward = f -> collect(Enzyme.gradient(Enzyme.Forward, Enzyme.Const(f), x0)[1]), EnzymeReverse = f -> Enzyme.gradient(Enzyme.Reverse, Enzyme.Const(f), x0)[1], MooncakeReverse = f -> Mooncake.value_and_gradient!!(Mooncake.prepare_gradient_cache(f, x0), f, x0)[2][2], MooncakeForward = function (f)
    cache = Mooncake.prepare_derivative_cache(f, x0)
    return [Mooncake.value_and_derivative!!(cache, (f, Mooncake.zero_tangent(f)), (x0, Float64.(1:4 .== i)))[2] for i = 1:4]
end)

# Backends known not to work on the GPU (CUDA 6.4.1, Enzyme 0.13.219, Mooncake 0.5.70, Julia 1.12.7), for every model
# (#68; ForwardDiff works):
# - EnzymeForward: CUDA's Enzyme extension calls `EnzymeRules.batch_width`, missing from every EnzymeCore, in the
#   batched rules that `Enzyme.gradient(Forward)` reaches (fixed in CUDA 6.4.2, which needs LLVM.jl 10: Enzyme does not
#   allow it yet, EnzymeAD/Enzyme.jl#3741); see also EnzymeAD/Enzyme.jl#4048. One direction at a time (`autodiff` with
#   `Duplicated`) runs, but is silently wrong, primal included: a host-to-device `copyto!` (`CuArray(::Array)`) writes
#   the zero tangent into the primal buffer (`convert(CuPtr, ::Managed)` loses the shadow, fixed in CUDA 6.5,
#   JuliaGPU/CUDA.jl#3332). Do not use Enzyme forward mode on the GPU before CUDA 6.5.
# - EnzymeReverse: no method matching `MixedDuplicated(::Broadcasted{CuArrayStyle...})`: any Float64 scalar in a
#   broadcast over a `Duplicated` CuArray (`y .= s .* x`), EnzymeAD/Enzyme.jl#3451 (fix in progress, #3704), with or
#   without runtime activity.
# - MooncakeReverse (CUDA 6.6.0, Mooncake 0.5.74, 2026-12-07): works with the rules of the draws (CURAND normals,
#   device gamma and inverse Gaussian) and the European payoffs broadcast over scalars, not a closure; Kou and the
#   lognormal mixture since #100 (rules for the device jump addition and the device mixture step, D-020).
# - MooncakeForward: building the forward rule crashes the process (illegal instruction in `get_task_tls`), so it is
#   skipped, not run.
const BROKEN = (:EnzymeForward, :EnzymeReverse)
const BROKEN_MODELS = (MooncakeReverse = (),)
const SKIPPED = (:MooncakeForward,)

@testset "AD in CudaMode" begin
    @testset "$model" for model in keys(models)
        build = models[model]
        f(x) = pricer(build(x), Underlying(x[1], x[4]), ZeroRate(x[3]), mc, EuropeanOption(T, K))
        g_ref = finite_differences(f, x0)
        @testset "$backend" for backend in keys(backends)
            if backend in SKIPPED
                @test_skip false
                continue
            end
            g = try
                backends[backend](f)
            catch err
                @info "$model, $backend fails" error = first(sprint(showerror, err), 600)
                nothing
            end
            works = g !== nothing && isapprox(g, g_ref; rtol = 1e-4)
            if backend in BROKEN || model in get(BROKEN_MODELS, backend, ())
                @test_broken works
            else
                @test works
            end
        end
    end
end

# The derivatives in the law of the subordinator on the device (#159): the partials of the kernel against those of the host for the
# same draws, then the gradient in κ and T of a call against the exact one (that of test/ad/subordinators.jl), by ForwardDiff and Mooncake.
@testset "the law of the subordinator in CudaMode" begin
    @testset "partials of the draws, $law" for law in (Gamma(0.25, 0.2), Gamma(0.005, 2.0), Gamma(30.0, 0.01), InverseGaussian(0.2, 0.2), InverseGaussian(0.05, 1.0), Gamma(0.25f0, 0.2f0), InverseGaussian(0.2f0, 0.2f0))
        P = FMC.subordinator_type(law)
        x, d1, d2 = CuArray{P}(undef, 10_000), CuArray{P}(undef, 10_000), CuArray{P}(undef, 10_000)
        FMC.device_draws_and_partials!(x, d1, d2, law, mc)
        host = FMC.draw_partials.(Ref(law), Array(x))
        @test maximum(abs, Array(d1) - first.(host)) <= 1e4 * eps(P) * maximum(abs, first.(host))
        @test maximum(abs, Array(d2) - last.(host)) <= 1e4 * eps(P) * maximum(abs, last.(host))
    end
    @testset "$(nameof(Model))" for (Model, exact) in (NormalInverseGaussianProcess => [-0.359967, 4.421737], VarianceGammaProcess => [-0.381938, 4.437042])
        price(Nsim, seed) = x -> pricer(Model(0.2, -0.1, x[1]), Underlying(100.0, 0.01), ZeroRate(0.02), MonteCarloConfiguration(Nsim, 5; sampling = AntitheticMC(), mode = CudaMode(), seed = seed), EuropeanOption(x[2], K))
        x = [0.2, T]
        gradients = [ForwardDiff.gradient(price(100_000, seed), x) for seed = 1:20]
        mean_ = sum(gradients) / 20
        errors = sqrt.(sum(g -> abs2.(g - mean_), gradients) / (20 * 19))
        @test all(abs.(mean_ - exact) .<= 5 .* errors)
        f = price(2_000, 1)
        g_ref = ForwardDiff.gradient(f, x)
        g = Mooncake.value_and_gradient!!(Mooncake.prepare_gradient_cache(f, x), f, x)[2][2]
        @test maximum(abs, g - g_ref) <= 1e-10 * maximum(abs, g_ref)
    end
end
