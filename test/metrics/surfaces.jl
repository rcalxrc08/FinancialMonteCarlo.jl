include("../testutils.jl")
using ForwardDiff, Mooncake, Enzyme, Random
using ArraysOfArrays: flatview
import Adapt
using Adapt: adapt
const FMC = FinancialMonteCarlo

# an adaptor that moves the floating point arrays only, as CuArray does with the device
struct ToFloat32 end
Adapt.adapt_storage(::ToFloat32, x::AbstractArray{Float64}) = Float32.(x)

# Surfaces (#83): every metric is that of the smiles one after the other, for every method; the AD backends go through it
@testset "Surfaces" begin
    Ts = [0.25, 0.5, 1.0]
    Ks = [[90.0, 100.0], [80.0, 100.0, 120.0], [100.0]]
    calls = [[false, true], [false, true, true], [true]]
    model, und, rfCurve = BlackScholesProcess(sigma), Underlying(S0, d), ZeroRate(r)

    @testset "$(nameof(Surface))" for (Surface, Smile) in ((FMC.EuropeanOptionSurface, FMC.EuropeanOptionSmile), (FMC.BinaryEuropeanOptionSurface, FMC.BinaryEuropeanOptionSmile))
        surface = Surface(Ts, Ks, calls)
        smiles = [Smile(Ts[i], Ks[i], calls[i]) for i in eachindex(Ts)]

        @testset "layout" begin
            @test flatview(surface.K) == reduce(vcat, Ks)
            @test flatview(surface.isCall) == reduce(vcat, calls)
            @test surface.maturity_of == [1, 1, 2, 2, 2, 3]
            @test length(surface) == 6
            @test FMC.maturities(surface) == Ts
            @test FMC.maturity(surface) == 1.0
            @test all(x.T == y.T && x.K == y.K && x.isCall == y.isCall for (x, y) in zip(FMC.smiles(surface), smiles))
            @test FMC.smiles(surface) isa Vector{<:Smile}
            @test Surface(smiles).K == surface.K
            @test FMC.OptionSurface(smiles).isCall == surface.isCall
            @test FMC.smile(surface, 2).K isa SubArray # a view of the flat strikes
        end

        @testset "validation" begin
            @test_throws DomainError Surface([0.5, 0.25], [[100.0], [100.0]], [[true], [true]])
            @test_throws DomainError Surface([0.0, 0.25], [[100.0], [100.0]], [[true], [true]])
            @test_throws DomainError Surface([0.25, 0.5], [[100.0], [-1.0]], [[true], [true]])
            @test_throws DimensionMismatch Surface([0.25, 0.5], [[100.0], Float64[]], [[true], Bool[]])
            @test_throws DimensionMismatch Surface([0.25, 0.5], [[100.0], [100.0, 110.0]], [[true], [true]])
            @test_throws DimensionMismatch Surface([0.25], [[100.0], [100.0]], [[true], [true]])
        end

        @testset "every metric is that of the smiles" begin
            by_smile(metric, args...) = reduce(vcat, [metric(model, und, rfCurve, mc, smile, args...) for smile in smiles])
            @test pricer(model, und, rfCurve, mc, surface) == by_smile(pricer)
            @test variance(model, und, rfCurve, mc, surface) == by_smile(variance)
            @test confinter(model, und, rfCurve, mc, surface) == by_smile(confinter)
            @test confinter(model, und, rfCurve, mc, surface, 0.9) == by_smile(confinter, 0.9)
            @test delta(model, und, rfCurve, mc, surface, 1e-4) == by_smile(delta, 1e-4)
            @test rho(model, und, rfCurve, mc, surface, 1e-4) == by_smile(rho, 1e-4)
            @test pricer(model, und, rfCurve, mc_anti, surface) == reduce(vcat, [pricer(model, und, rfCurve, mc_anti, smile) for smile in smiles])
            @test @inferred(pricer(model, und, rfCurve, mc, surface)) isa Vector{Float64}
        end

        @testset "adapt keeps the offsets on the host" begin
            moved = adapt(ToFloat32(), surface)
            @test flatview(moved.K) isa Vector{Float32}
            @test moved.maturity_of === surface.maturity_of
            @test moved.K.elem_ptr === surface.K.elem_ptr
            @test moved.T === surface.T
        end
    end

    @testset "gradients through a surface: ForwardDiff, Mooncake, Enzyme" begin
        surface = FMC.EuropeanOptionSurface(Ts, Ks, calls)
        mc_xo = MonteCarloConfiguration(200, Nstep_small; rng = Xoshiro())
        f(x) = sum(pricer(BlackScholesProcess(x[2]), Underlying(x[1], d), ZeroRate(x[3]), mc_xo, surface))
        f_smiles(x) = sum(sum(pricer(BlackScholesProcess(x[2]), Underlying(x[1], d), ZeroRate(x[3]), mc_xo, smile)) for smile in FMC.smiles(surface))
        x0 = [S0, sigma, r]
        g = ForwardDiff.gradient(f, x0)
        @test g ≈ ForwardDiff.gradient(f_smiles, x0) rtol = 1e-12
        cache = Mooncake.prepare_gradient_cache(f, x0)
        @test Mooncake.value_and_gradient!!(cache, f, x0)[2][2] ≈ g rtol = 1e-8
        # on Julia 1.10 Enzyme cannot prove statically that the constant smiles next to the active prices are inactive, and
        # asks for runtime activity (as test/ad/enzyme.jl)
        mode = VERSION < v"1.11" ? Enzyme.set_runtime_activity(Enzyme.Reverse) : Enzyme.Reverse
        @test Enzyme.gradient(mode, Enzyme.Const(f), x0)[1] ≈ g rtol = 1e-8
    end
end
