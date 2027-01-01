# Make it faster

Try these in this order. The first three cost nothing.

1. **Use fewer time steps.** A European option needs [one step](configuration.md#How-many-time-steps) in most models
2. **Reduce the variance.** `AntitheticMC()` gives a smaller error in the same time for most contracts ([Reduce the error with the same paths](configuration.md#Reduce-the-error-with-the-same-paths))
3. **Price together what belongs together.** A vector of contracts, a smile or a combination needs one simulation
4. **Use the threads** with `mode = MultiThreading()`. On four threads a price takes about a third of the time, because the memory limits it
5. **Use a GPU** when you have tens of thousands of paths or more

## When a GPU is worth it

![Time of a price against the number of paths, on a CPU, on a GPU in Float64, and on a GPU in Float32](../assets/figures/scaling-light.svg)![Time of a price against the number of paths, on a CPU, on a GPU in Float64, and on a GPU in Float32](../assets/figures/scaling-dark.svg)

```@example performance
Main.DocumentationFigures.scaling_note()  # hide
```

Each time step starts a computation on the GPU, and that takes the same time for few paths and for many. So a GPU loses below a few thousand paths, and wins by more and more above. On a consumer card use `Float32`, since these cards are slow in `Float64`.

```julia
using FinancialMonteCarlo, CUDA
model = BlackScholesProcess(0.2f0)
und, rate = Underlying(100.0f0, 0.01f0), ZeroRate(0.02f0)
mc = MonteCarloConfiguration(1_000_000, 50; mode = CudaMode())
pricer(model, und, rate, mc, AsianFixedStrikeOption(1.0f0, 100.0f0))
```

Everything is computed in the type of the inputs. One `Float64` among them makes the whole computation `Float64`.

Two cases move data to the CPU and gain less:

- American and Bermudan options copy all the paths, because the regression runs on the CPU
- Merton and Kou draw the jumps on the CPU

`SobolMC` does not run on a GPU. A smile keeps its prices on the GPU when its strikes are there, so you can compute the implied volatilities without a copy.

## Other details that count

- A constant rate is faster than a curve
- For derivatives, [the choice of the package](autodiff.md#Which-package) counts more than anything here
