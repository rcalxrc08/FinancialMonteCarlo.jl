# # Price an option by simulation
#
# You will price an option, measure the error of the price and make it smaller, and then change the model and the contract. You need
# some Julia, and no other package for the prices. The plots use Plots.jl.

# ## Describe the problem
#
# A price needs five things. The first three describe the world: a model, an asset and a rate.

using FinancialMonteCarlo

model = BlackScholesProcess(0.2)       # volatility of 20%
und = Underlying(100.0, 0.01)          # spot, dividend yield
rate = ZeroRate(0.02)
nothing #hide

# The fourth is the contract. An Asian call pays on the average of the price over its life. This one lasts one year, and has strike 100:

asian = AsianFixedStrikeOption(1.0, 100.0)

# The fifth is the method: here a simulation of 10,000 paths with 50 time steps each.

mc = MonteCarloConfiguration(10_000, 50)
nothing #hide

# ## Compute the price

pricer(model, und, rate, mc, asian)

# The package simulated 10,000 possible years of the asset, computed what the option pays in each, discounted it and took the average.
# You can look at the paths with [`simulate`](@ref), which gives one path in each row:

paths = simulate(model, und, rate, mc, 1.0)
size(paths)

# These are the first 30, with the strike:

using Plots

times = range(0, 1, length = size(paths, 2))
plot(times, paths[1:30, :]'; color = 1, alpha = 0.45, linewidth = 1, label = "",
    legend = :topleft, xlabel = "time (years)", ylabel = "price of the asset",
    title = "30 of the simulated paths")
hline!([100]; color = :gray, linestyle = :dash, label = "strike")

# If you run the call again you get the same number, because every call starts from the same seed.

# ## Measure the error
#
# The average of 10,000 paths is not the exact price. [`confinter`](@ref) gives an interval that contains it with a probability of 99%:

confinter(model, und, rate, mc, asian)

# More paths make it narrower. To see it work, take a contract whose exact price is known, a European call in Black–Scholes. The
# formula is in FinancialToolbox.jl:

using FinancialToolbox: blsprice

call = EuropeanOption(1.0, 100.0)
exact = blsprice(100.0, 100.0, 0.02, 1.0, 0.2, 0.01)
numbers = [500, 1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000]
interval(n) = confinter(model, und, rate, MonteCarloConfiguration(n, 1), call)
low, high = first.(interval.(numbers)), last.(interval.(numbers))
middle = (low .+ high) ./ 2
thousands = ([1_000, 10_000, 100_000], ["1,000", "10,000", "100,000"])
plot(numbers, middle; ribbon = (middle .- low, high .- middle), fillalpha = 0.2,
    marker = :circle, label = "simulated price and 99% interval", xscale = :log10,
    xticks = thousands, xlabel = "number of paths", ylabel = "price",
    title = "The interval shrinks around the exact price")
hline!([exact]; linestyle = :dash, label = "exact price")

# The error falls with the square root of the number of paths: for a tenth of the error you need a hundred times the paths.

# ## Reduce the error
#
# There is a cheaper way. With `AntitheticMC` each path has a mirror image, and the errors of the two partly cancel. This is the
# interval of the Asian option, with the same number of paths as before:

mirrored = MonteCarloConfiguration(10_000, 50; sampling = AntitheticMC())
confinter(model, und, rate, mirrored, asian)

# `SobolMC` replaces the random numbers with points that fill the space evenly. The plot has the error of the European call with the
# three methods, the mean of 20 seeds for the first two. The dashed line falls with the square root of the number of paths:

using Statistics

function price_error(n; settings...)
    configuration = MonteCarloConfiguration(n, 1; settings...)
    return pricer(model, und, rate, configuration, call) - exact
end
typical_error(n; settings...) =
    sqrt(mean(abs2, price_error(n; seed, settings...) for seed = 1:20))
standard = typical_error.(numbers)
antithetic = typical_error.(numbers; sampling = AntitheticMC())
sobol = abs.(price_error.(numbers; sampling = SobolMC()))
plot(numbers, standard; marker = :circle, label = "standard", legend = :bottomleft,
    xscale = :log10, yscale = :log10, xticks = thousands,
    xlabel = "number of paths", ylabel = "error",
    title = "Error of a European call with three samplings")
plot!(numbers, antithetic; marker = :rect, label = "antithetic")
plot!(numbers, sobol; marker = :utriangle, label = "Sobol")
plot!(numbers, standard[1] .* sqrt.(numbers[1] ./ numbers);
    color = :gray, linestyle = :dash, linewidth = 1, label = "1/√N")

# [Configure the simulation](../manual/configuration.md) says when to use each.

# ## Change the model or the contract
#
# The five things are independent. To see what a model with random volatility does to the price, change the first argument:

heston = HestonProcess(0.3, 0.2, 0.0, 1.5, -0.7, 0.04)
pricer(heston, und, rate, mirrored, asian)

# To price several contracts on the same paths, pass a vector. This is a European call, a European put and an American put:

contracts = [
    EuropeanOption(1.0, 100.0),
    EuropeanOption(1.0, 100.0, false),
    AmericanOption(1.0, 100.0, false),
]
pricer(heston, und, rate, mirrored, contracts)

# The American put is worth more than the European one, because its holder can choose when to exercise.

# ## What to read next
#
# - [Price exotics and their sensitivities](exotics_and_greeks.md) goes on with barriers, deltas and vegas
# - [Choose a model](../manual/models.md) and [Choose a payoff](../manual/payoffs.md) have the complete lists
# - [Make it faster](../manual/performance.md) uses the threads or a GPU
