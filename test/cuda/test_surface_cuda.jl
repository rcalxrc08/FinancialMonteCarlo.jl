using Test, FinancialMonteCarlo, CUDA, ForwardDiff, Adapt
using ArraysOfArrays: flatview
const FMC = FinancialMonteCarlo

# Surfaces on the GPU (#83): the flat strikes and flags move, the offsets stay on the host
model, und, rfCurve = BlackScholesProcess(0.2), Underlying(100.0, 0.01), ZeroRate(0.02)
Ts = [0.25, 0.5, 1.0]
Ks = [[90.0, 100.0], [80.0, 100.0, 120.0], [100.0]]
calls = [[false, true], [false, true, true], [true]]
mc = MonteCarloConfiguration(100_000, 10; mode = FMC.CudaMode(), seed = 1)
mc_cpu = FMC.with_mode(mc, FMC.SerialMode())

@testset "$(nameof(Surface))" for (Surface, Smile) in ((FMC.EuropeanOptionSurface, FMC.EuropeanOptionSmile), (FMC.BinaryEuropeanOptionSurface, FMC.BinaryEuropeanOptionSmile))
    surface = Surface(Ts, Ks, calls)
    smiles = [Smile(Ts[i], Ks[i], calls[i]) for i in eachindex(Ts)]
    by_smile(metric, mc, args...) = reduce(vcat, [Array(metric(model, und, rfCurve, mc, smile, args...)) for smile in smiles])

    @testset "on the device" begin
        gpu = adapt(CuArray, surface)
        @test flatview(gpu.K) isa CuVector{Float64}
        @test flatview(gpu.isCall) isa CuVector{Bool}
        @test gpu.maturity_of isa CuVector{Int}
        @test gpu.K.elem_ptr isa Vector{Int} # the offsets stay on the host
        @test FMC.to_mode(gpu, FMC.SerialMode()).K == surface.K
        @test FMC.smile(gpu, 2).K isa CuVector{Float64} # a contiguous view of a CuArray is a CuArray on the same memory
        @test pointer(FMC.smile(gpu, 2).K) == pointer(flatview(gpu.K), 3)
    end

    @testset "the results stay on the GPU and equal the smiles" begin
        for s in (surface, adapt(CuArray, surface))
            @test pricer(model, und, rfCurve, mc, s) isa CuVector{Float64}
            @test Array(pricer(model, und, rfCurve, mc, s)) ≈ by_smile(pricer, mc)
            @test Array(variance(model, und, rfCurve, mc, s)) ≈ by_smile(variance, mc)
            @test Array(delta(model, und, rfCurve, mc, s, 1e-4)) ≈ by_smile(delta, mc, 1e-4)
        end
        @test pricer(model, und, rfCurve, mc_cpu, adapt(CuArray, surface)) ≈ by_smile(pricer, mc_cpu)
    end
end

@testset "dual numbers" begin
    surface = FMC.EuropeanOptionSurface(Ts, Ks, calls)
    vega(payoffs) = ForwardDiff.derivative(s -> pricer(BlackScholesProcess(s), und, rfCurve, mc, payoffs), 0.2)
    @test vega(surface) isa CuVector{Float64}
    @test Array(vega(surface)) ≈ reduce(vcat, [Array(vega(FMC.smile(surface, i))) for i = 1:3]) rtol = 1e-12
end
