# Configure the simulation

A [`MonteCarloConfiguration`](@ref) says how many paths to simulate, how, and where. It is the method argument of `pricer`:

```@example configuration
using FinancialMonteCarlo
mc = MonteCarloConfiguration(100_000, 50)   # paths, time steps
nothing # hide
```

## How many paths

The error falls with the square root of the number of paths: four times the paths halve it. Ask for the interval of confidence, and add paths until it is narrow enough for you:

```@example configuration
model, und, rate = BlackScholesProcess(0.2), Underlying(100.0, 0.01), ZeroRate(0.02)
asian = AsianFixedStrikeOption(1.0, 100.0)
function width(mc)   # of the 99% interval
    low, high = confinter(model, und, rate, mc, asian)
    return high - low
end
[n => width(MonteCarloConfiguration(n, 50)) for n in (10_000, 40_000, 160_000)]
```

## How many time steps

- **One**, for a European option in any model but Heston and the lognormal mixture
- **One for each date**, when the contract looks at the asset on fixed dates, or allows exercise on them
- **At least 50 for a year**, and then twice as many to see whether the price changes, for Heston, for the lognormal mixture, and for a barrier or an American option

!!! warning "Put every maturity on the time grid"
    The steps divide the longest maturity in equal parts. When you price several contracts together, a maturity between two steps is moved to the nearest one, without an error message, and the price can be wrong by several percent. With maturities of 3 months and 1 year, for example, use a multiple of 4 steps.

## Reduce the error with the same paths

The keyword `sampling` changes how the random numbers are drawn:

- **`AntitheticMC()`**: pairs each path with its mirror image. Start with this one for calls, puts, barriers and Asian options. It needs an even number of paths, and makes a straddle worse
- **`SobolMC()`**: points that fill the space evenly. Take it for a European option with one step, where it has the smallest error. It runs on one thread of the CPU, and `confinter` does not measure its error
- **`ControlVariates(contract, pilot; price)`**: corrects each path by the error on a similar contract with a known price
- **`FinancialMonteCarlo.StandardMC()`**: independent paths, the default

This is the variance of a path for the same Asian option. The control is a forward, whose price is known:

```@example configuration
pilot = MonteCarloConfiguration(10_000, 50; seed = 1)
samplings = (
    standard = FinancialMonteCarlo.StandardMC(),
    antithetic = AntitheticMC(),
    control = ControlVariates(Forward(1.0), pilot),
)
map(samplings) do sampling
    mc = MonteCarloConfiguration(100_000, 50; sampling)
    variance(model, und, rate, mc, asian)
end
```

For another control, pass its exact price with the keyword `price`, for example from `blsprice` of FinancialToolbox.jl. Without it the package uses the price of the pilot, and most of the gain is lost. The control must have the same maturity as your contract.

[The Monte Carlo estimator](../theory/estimator.md) proves what each of them does to the variance.

## Use threads, processes or a GPU

The keyword `mode` says where the simulation runs:

- **`MultiThreading()`**: all the threads of Julia. Start Julia with `julia -t auto`
- **`MultiProcess()`**: the workers of `Distributed`. Run `@everywhere using FinancialMonteCarlo` first
- **`CudaMode()`**: an NVIDIA GPU, after `using CUDA`. See [Make it faster](performance.md)

```@example configuration
mc = MonteCarloConfiguration(100_000, 50; mode = MultiThreading(4))
pricer(model, und, rate, mc, asian)
```

The number is how many groups the paths are divided into. The result depends on it, and not on the number of threads that do the work: the same number gives the same price on every computer. Without it there is one group for each thread.

With threads or processes:

- `SobolMC` is not available
- only dual numbers and ForwardDiff can differentiate the price
- a generator of random numbers that cannot be copied, such as that of VectorizedRNG, is not accepted

The configuration checks the combination when you build it, so a wrong one stops there.

## Random numbers

Every call starts again from the seed of the configuration. So two calls give the same price, and two contracts see the same paths. Change the seed for an independent estimate:

```@example configuration
mc = MonteCarloConfiguration(100_000, 50; seed = 42)
pricer(model, und, rate, mc, asian)
```

To continue one stream of random numbers from a call to the next, give your generator and turn off the seed: `MonteCarloConfiguration(Nsim, Nstep; rng = Xoshiro(), reseed = false)`.

[Monte Carlo configuration](@ref api-configuration) in the API has every keyword.
