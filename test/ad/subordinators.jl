include("../testutils.jl")
using FinancialMonteCarlo: Forward, StandardMC, SubordinatedBrownianMotion
using Distributions, DualNumbers, Enzyme, ForwardDiff, Mooncake, Random, ReverseDiff

# The derivatives of the models on a subordinator against exact ones (#159): κ and the maturity are parameters of the law of the
# subordinator, and the derivative of the sampler in them is wrong, without an error. The back-ends agreed with each other.
# The gradient of a call, S0 = K = 100, d = 0.01, in x = [σ, θ, κ, T, S0, r] at (0.2, -0.1, κ, 1, 100, 0.02), from FinancialFFT
# 0.13's CosMethod(1e-8) and ForwardDiff. FinancialFFT depends on this package, so the numbers are here (script in references/testing.md).
const call_gradients = ((NormalInverseGaussianProcess, 0.2) => [36.848516, -2.613493, -0.359967, 4.421737, 0.568952, 48.624687], (NormalInverseGaussianProcess, 2.0) => [26.307227, -13.748644, -0.188409, 4.870046, 0.644230, 56.593513], (VarianceGammaProcess, 0.2) => [36.641623, -2.907739, -0.381938, 4.437042, 0.571065, 48.839186], (VarianceGammaProcess, 2.0) => [21.865650, -20.332548, -0.183017, 5.124957, 0.695833, 61.746837])
const parameters = (:σ, :θ, :κ, :T, :S0, :r)
point(κ, R = Float64) = R[0.2, -0.1, κ, 1, 100, 0.02]
call_price(Model, method) = x -> pricer(Model(x[1], x[2], x[3]), Underlying(x[5], oftype(x[5], 0.01)), ZeroRate(x[6]), method, EuropeanOption(x[4], oftype(x[5], 100)))
configuration(Nsim, Nstep, sampling, seed; rng = Xoshiro()) = MonteCarloConfiguration(Nsim, Nstep; sampling = sampling, seed = seed, rng = rng)

const seeds = 1:20
# The mean over the seeds and its standard error, from the scatter of the seeds
function mean_and_error(gradient_of_seed)
    gradients = map(gradient_of_seed, seeds)
    mean_ = sum(gradients) / length(seeds)
    return mean_, sqrt.(sum(g -> abs2.(g - mean_), gradients) / (length(seeds) * (length(seeds) - 1)))
end
# 5 errors, with 19 degrees of freedom, have a probability of 0.01%: there are about 200 of these comparisons
function check_against_exact(gradient_of_seed, exact, names = parameters)
    mean_, error_ = mean_and_error(gradient_of_seed)
    @testset "$name" for (k, name) in enumerate(names)
        @test abs(mean_[k] - exact[k]) <= 5 * error_[k]
        @test error_[k] <= 0.06 * max(1, abs(exact[k]))  # the check above says something
    end
end

mooncake_gradient(cache, f, x) = copy(Mooncake.value_and_gradient!!(cache, f, x)[2][2])  # it belongs to the cache
function mooncake_forward(f, x)
    cache = Mooncake.prepare_derivative_cache(f, x)
    return [Mooncake.value_and_derivative!!(cache, (f, Mooncake.zero_tangent(f)), (x, eltype(x).(eachindex(x) .== i)))[2] for i in eachindex(x)]
end
enzyme_reverse(f, x; mode = Enzyme.Reverse) = Enzyme.gradient(mode, Enzyme.Const(f), x)[1]
enzyme_forward(f, x) = collect(Enzyme.gradient(Enzyme.Forward, Enzyme.Const(f), x)[1])

@testset "Derivatives of the subordinated models" begin
    @testset "ForwardDiff, $(nameof(Model)), κ = $κ" for ((Model, κ), exact) in call_gradients
        @testset "$(nameof(typeof(sampling))), $Nstep steps, $R" for (sampling, Nstep, R) in ((StandardMC(), 1, Float64), (StandardMC(), 5, Float64), (AntitheticMC(), 5, Float64), (SobolMC(), 5, Float64), (AntitheticMC(), 5, Float32))
            x = point(κ, R)
            check_against_exact(seed -> Float64.(ForwardDiff.gradient(call_price(Model, configuration(20_000, Nstep, sampling, seed)), x)), exact)
        end
    end

    # A dual number of DualNumbers is not a Real, so it cannot be a parameter of a law of Distributions: κ and T are a MethodError
    @testset "DualNumbers, $(nameof(Model))" for ((Model, κ), exact) in call_gradients[[1, 3]]
        names, kept = (:σ, :θ, :S0, :r), [1, 2, 5, 6]
        x = point(κ)
        check_against_exact(seed -> [call_price(Model, configuration(20_000, 5, AntitheticMC(), seed))([k == i ? dual(x[k], 1.0) : x[k] for k in eachindex(x)]).epsilon for i in kept], exact[kept], names)
        @test_throws MethodError call_price(Model, mc_small)([k == 3 ? dual(x[k], 1.0) : x[k] for k in eachindex(x)])
    end

    # Reverse and forward mode: equal to ForwardDiff on the same draws, and to the exact derivatives
    @testset "Mooncake and Enzyme, $(nameof(Model)), $(nameof(typeof(sampling)))" for ((Model, κ), exact) in call_gradients[[1, 3]], sampling in (AntitheticMC(), SobolMC())
        price(Nsim, Nstep, seed) = call_price(Model, configuration(Nsim, Nstep, sampling, seed))
        x = point(κ)
        f = price(200, 5, 1)
        reference = ForwardDiff.gradient(f, x)
        tolerance = 1e-10 * maximum(abs, reference)
        cache = Mooncake.prepare_gradient_cache(f, x)
        @test maximum(abs, mooncake_gradient(cache, f, x) - reference) <= tolerance
        @test maximum(abs, mooncake_forward(f, x) - reference) <= tolerance
        @test maximum(abs, enzyme_reverse(f, x) - reference) <= tolerance
        @test maximum(abs, enzyme_forward(f, x) - reference) <= tolerance
        @testset "Mooncake" check_against_exact(seed -> mooncake_gradient(cache, price(20_000, 5, seed), x), exact)
        @testset "Enzyme" check_against_exact(seed -> enzyme_reverse(price(20_000, 5, seed), x), exact)
    end

    # The default generator, the MersenneTwister; ReverseDiff, with few paths; a law of constants
    @testset "the default generator, $(nameof(Model))" for Model in (NormalInverseGaussianProcess, VarianceGammaProcess)
        # Julia 1.10 needs runtime activity for the generator in the closure (#66)
        mode = VERSION < v"1.11" ? Enzyme.set_runtime_activity(Enzyme.Reverse) : Enzyme.Reverse
        f = call_price(Model, MonteCarloConfiguration(100, 3))
        x = point(0.2)
        reference = ForwardDiff.gradient(f, x)
        tolerance = 1e-10 * maximum(abs, reference)
        @test maximum(abs, ReverseDiff.gradient(f, x) - reference) <= tolerance
        @test maximum(abs, enzyme_reverse(f, x; mode = mode) - reference) <= tolerance
        method = MonteCarloConfiguration(100, 3)
        g(y) = pricer(Model(y[1], -0.1, 0.2), Underlying(y[2], 0.01), ZeroRate(0.02), method, EuropeanOption(1.0, 100.0))
        @test maximum(abs, enzyme_reverse(g, x[[1, 5]]; mode = mode) - reference[[1, 5]]) <= tolerance
    end

    # A gamma law of shape dt / κ = 0.0005: most of the draws are zero, whose derivative is zero, not NaN
    @testset "draws equal to zero" begin
        f = call_price(VarianceGammaProcess, configuration(500, 10, StandardMC(), 1))
        x = [0.2, -0.1, 20.0, 0.1, 100.0, 0.02]
        reference = ForwardDiff.gradient(f, x)
        @test all(isfinite, reference)
        tolerance = 1e-10 * maximum(abs, reference)
        @test maximum(abs, mooncake_gradient(Mooncake.prepare_gradient_cache(f, x), f, x) - reference) <= tolerance
        @test maximum(abs, mooncake_forward(f, x) - reference) <= tolerance
        @test maximum(abs, enzyme_reverse(f, x) - reference) <= tolerance
        @test maximum(abs, enzyme_forward(f, x) - reference) <= tolerance
        f_sobol = call_price(VarianceGammaProcess, configuration(500, 10, SobolMC(), 1))
        reference_sobol = ForwardDiff.gradient(f_sobol, x)
        @test maximum(abs, mooncake_gradient(Mooncake.prepare_gradient_cache(f_sobol, x), f_sobol, x) - reference_sobol) <= tolerance
        @test maximum(abs, enzyme_reverse(f_sobol, x) - reference_sobol) <= tolerance
        @test all(isfinite, ForwardDiff.gradient(f, Float32.(x)))
    end

    # The forward is S0 exp(-d T) for every κ: its second derivatives in κ and T are 0, 0 and d² S0 exp(-d T). Nested dual numbers.
    @testset "second derivatives, $(nameof(Model))" for Model in (NormalInverseGaussianProcess, VarianceGammaProcess)
        dividend = 0.3
        forward(seed) = y -> pricer(Model(0.4, -0.3, y[1]), Underlying(100.0, dividend), ZeroRate(0.02), configuration(20_000, 3, AntitheticMC(), seed), Forward(y[2]))
        exact = [0.0, 0.0, dividend^2 * 100 * exp(-dividend)]
        check_against_exact(seed -> ForwardDiff.hessian(forward(seed), [0.5, 1.0])[[1, 2, 4]], exact, (:κκ, :κT, :TT))
        # the third order is not there: an error, not a number without some of its terms
        derivative(f) = z -> ForwardDiff.derivative(f, z)
        @test_throws ArgumentError derivative(derivative(derivative(κ -> forward(1)([κ, 1.0]))))(0.5)
    end

    # The laws of a user. E(X²) = θ² E(G²) + σ² E(G) for one step without drift.
    @testset "other laws" begin
        method(seed) = configuration(20_000, 1, StandardMC(), seed)
        function second_moment(law, seed; σ = 0.2)
            engine = SubordinatedBrownianMotion(σ, 0.0, -0.1, law)
            method_ = method(seed)
            FinancialMonteCarlo.set_seed!(method_)
            X = Matrix{promote_type(typeof(σ), Distributions.partype(law))}(undef, method_.Nsim, 2)
            FinancialMonteCarlo.simulate!(X, engine, method_, 1.0)
            return sum(abs2, view(X, :, 2)) / method_.Nsim
        end
        # a sampler that is smooth in the parameter: 2 a² θ² + σ² a
        check_against_exact(seed -> [ForwardDiff.derivative(a -> second_moment(Exponential(a), seed), 0.3)], [4 * 0.1^2 * 0.3 + 0.2^2], (:a,))
        # laws whose derivative is not known: an error with dual numbers in the law, none without
        for law in (a -> 0.1 + InverseGaussian(a, 0.3), a -> InverseGamma(a, 2.0), a -> truncated(InverseGaussian(a, 0.3), 0.01, 2.0))
            @test_throws ArgumentError ForwardDiff.derivative(a -> second_moment(law(a), 1), 3.3)
            @test isfinite(ForwardDiff.derivative(σ -> second_moment(law(3.3), 1; σ = σ), 0.2))
        end
        # Mooncake and Enzyme: NaN in reverse mode, an error in forward mode; the other parameters keep their derivative. With
        # StandardMC Mooncake has a rule for the whole vector of draws, of any other law; with SobolMC the draws are one by one.
        @testset "$(nameof(typeof(sampling)))" for sampling in (StandardMC(), SobolMC())
            method_ = configuration(200, 2, sampling, 1)
            paths = zeros(200, 3)
            function f(x)
                X = similar(paths, promote_type(eltype(x), eltype(paths)))
                FinancialMonteCarlo.set_seed!(method_)
                FinancialMonteCarlo.simulate!(X, SubordinatedBrownianMotion(x[2], 0.0, -0.1, InverseGamma(x[1], 2.0)), method_, 1.0)
                return sum(abs2, X)
            end
            x = [3.3, 0.2]
            reference = (f([3.3, 0.2 + 1e-6]) - f([3.3, 0.2 - 1e-6])) / 2e-6  # quadratic in σ
            cache = Mooncake.prepare_gradient_cache(f, x)
            for gradient in (mooncake_gradient(cache, f, x), enzyme_reverse(f, x))
                @test isnan(gradient[1])
                @test abs(gradient[2] - reference) <= 1e-6 * abs(reference)
            end
            forward = Mooncake.prepare_derivative_cache(f, x)
            @test abs(Mooncake.value_and_derivative!!(forward, (f, Mooncake.zero_tangent(f)), (x, [0.0, 1.0]))[2] - reference) <= 1e-6 * abs(reference)
            @test_throws ArgumentError mooncake_forward(f, x)
            @test_throws ArgumentError enzyme_forward(f, x)
        end
    end

    @testset "a law of constants, Enzyme's forward mode" begin
        f = σ -> pricer(NormalInverseGaussianProcess(σ, -0.1, 0.2), und, rfCurve, configuration(200, 3, StandardMC(), 1), EuropeanOption(1.0, 100.0))
        reference = ForwardDiff.derivative(f, 0.2)
        @test abs(Enzyme.autodiff(Enzyme.Forward, Enzyme.Const(f), Enzyme.Duplicated(0.2, 1.0))[1] - reference) <= 1e-10 * abs(reference)
    end
end
