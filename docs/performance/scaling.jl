# Price of a European call under Black-Scholes against the number of paths: CPU, and GPU in double and single
# precision. Prints the table [scaling] of docs/src/assets/measurements.toml, drawn in docs/src/manual/performance.md: copy it there,
# with the date, the machine and the versions. Needs a CUDA GPU and an environment with FinancialMonteCarlo, CUDA and BenchmarkTools:
#     julia --project=<that environment> -t 1 docs/performance/scaling.jl
using FinancialMonteCarlo, CUDA, BenchmarkTools, Printf
const FMC = FinancialMonteCarlo
BenchmarkTools.DEFAULT_PARAMETERS.seconds = 2

Nstep = 50
paths = [1_000, 10_000, 100_000, 1_000_000]
function price(U, mode)
    model = BlackScholesProcess(U(2) / 10)
    und = Underlying(U(100), U(1) / 100)
    curve = ZeroRate(U(2) / 100)
    option = EuropeanOption(one(U), U(100))
    times = map(paths) do Nsim
        mc = MonteCarloConfiguration(Nsim, Nstep; mode = mode, seed = 1)
        minimum(@benchmark CUDA.@sync(pricer($model, $und, $curve, $mc, $option)) evals = 1).time / 1e6
    end
    GC.gc()
    CUDA.reclaim()
    return times
end
series = ["cpu_float64" => price(Float64, FMC.SerialMode()), "gpu_float64" => price(Float64, CudaMode()), "gpu_float32" => price(Float32, CudaMode())]
println("[scaling]\npaths = ", paths)
for (name, times) in series
    println(name, " = [", join([@sprintf("%.2f", t) for t in times], ", "), "]")
end
