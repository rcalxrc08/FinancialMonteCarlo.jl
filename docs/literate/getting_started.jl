# # Getting started
#
# A first tour of the package: a European call under Black-Scholes, its error, other models, and the handful of objects every
# computation is made of.
#
# ## Installation
# The package is registered, so from the Julia REPL:
# ```julia
# ] add FinancialMonteCarlo
# ```

using FinancialMonteCarlo

# ## The five ingredients
# Every metric takes the same five arguments:
#
# | Object | Role | Examples |
# |:--|:--|:--|
# | model | how the underlying evolves | [`BlackScholesProcess`](@ref), [`HestonProcess`](@ref), [`MultivariateBlackScholesProcess`](@ref) |
# | underlying | spot price and dividends | [`Underlying`](@ref) |
# | zero rate curve | discounting and risk neutral drift | [`ZeroRate`](@ref) of a number or of a curve |
# | Monte Carlo configuration | number of paths and steps, sampling, generator, parallelism | [`MonteCarloConfiguration`](@ref) |
# | payoff | the contract, or a collection of them | [`EuropeanOption`](@ref), [`BarrierOptionDownOut`](@ref), positions and portfolios |
#
# The market data: spot price and continuous dividend yield of the underlying, and the risk free rate.
S0 = 100.0
d = 0.01
r = 0.02
underlying = Underlying(S0, d)
rfCurve = ZeroRate(r)

# The model, here Black-Scholes with 20% volatility. A model holds only its parameters: the same model prices
# any underlying.
model = BlackScholesProcess(0.2)

# The simulation settings: number of paths and number of time steps per path.
mcConfig = MonteCarloConfiguration(10_000, 30)
nothing #hide

# The contract: a European call with maturity one year and strike 100.
T = 1.0
K = 100.0
euOption = EuropeanOption(T, K)

# ## Pricing
pricer(model, underlying, rfCurve, mcConfig, euOption)

# This is what happens inside:
#
# 1. the random number generator of the configuration goes back to its seed, so results are reproducible;
# 2. [`simulate`](@ref) generates an `Nsim × (Nstep + 1)` matrix of paths of the underlying, from time zero up to the maturity of
#    the payoff (or the largest maturity, when pricing several payoffs);
# 3. [`payoff`](@ref) maps each path to its discounted payout;
# 4. the average over the paths is the price.
#
# The other metrics ([`variance`](@ref), [`confinter`](@ref), [`delta`](@ref), [`rho`](@ref)) reuse the same steps.
price() = pricer(model, underlying, rfCurve, mcConfig, euOption)
price() == price()

# Several payoffs can be priced on the same simulated paths by passing a vector:
call, put = EuropeanOption(T, K), EuropeanOption(T, K, false)
payoffs = [Forward(T), call, put, AmericanOption(T, K, false)]
pricer(model, underlying, rfCurve, mcConfig, payoffs)

# ## Accuracy of the estimate
# `variance` and `confinter` return the variance of the discounted payoff and a confidence interval
# for the price ([The Monte Carlo estimator](@ref)).
variance(model, underlying, rfCurve, mcConfig, euOption)
#-
confinter(model, underlying, rfCurve, mcConfig, euOption, 0.99)

# Antithetic variates reduce the variance at no extra cost (the number of paths must be even):
mcAntithetic = MonteCarloConfiguration(10_000, 30; sampling = AntitheticMC())
variance(model, underlying, rfCurve, mcAntithetic, euOption)

# The interval shrinks like one over the square root of the number of paths. Under Black-Scholes the
# exact price is known, so the convergence can be checked (a European payoff needs one time step):
using Plots, Statistics
using FinancialToolbox: blsprice

σ = 0.2
exact = blsprice(S0, K, r, T, σ, d)
paths = [500, 1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000]
interval(n) =
    confinter(model, underlying, rfCurve, MonteCarloConfiguration(n, 1), euOption, 0.99)
lower, upper = first.(interval.(paths)), last.(interval.(paths))
centres = (lower .+ upper) ./ 2
thousands = ([1_000, 10_000, 100_000], ["1k", "10k", "100k"])
plot(paths, centres; ribbon = (centres .- lower, upper .- centres), fillalpha = 0.2,
    marker = :circle, label = "Monte Carlo, 99% interval", xscale = :log10, xticks = thousands,
    xlabel = "number of paths", ylabel = "price",
    title = "European call: Monte Carlo estimate against the exact price")
hline!([exact]; linestyle = :dash, label = "exact Black-Scholes price")

# ## Variance reduction
# For the same number of paths, antithetic variates and Sobol sequences give a smaller error. The plot shows the
# root mean square error against the exact price over 20 seeds (a Sobol sequence has no seed, so its error is the
# one of a single run), on logarithmic axes, where the ``1/\sqrt{N}`` rate of plain Monte Carlo is a line of slope -1/2:
function price_error(n; settings...)
    configuration = MonteCarloConfiguration(n, 1; settings...)
    return pricer(model, underlying, rfCurve, configuration, euOption) - exact
end
rmse(n; settings...) = sqrt(mean(abs2, price_error(n; seed = s, settings...) for s = 1:20))
errors_standard = rmse.(paths)
errors_antithetic = rmse.(paths; sampling = AntitheticMC())
errors_sobol = abs.(price_error.(paths; sampling = SobolMC()))
plot(paths, errors_standard; marker = :circle, label = "standard", legend = :bottomleft,
    xscale = :log10, yscale = :log10, xticks = thousands,
    xlabel = "number of paths", ylabel = "error (log scale)",
    title = "European call: error of the estimate by sampling method")
plot!(paths, errors_antithetic; marker = :circle, label = "antithetic")
plot!(paths, errors_sobol; marker = :circle, label = "Sobol")
plot!(paths, errors_standard[1] .* sqrt.(paths[1] ./ paths);
    color = :gray, linestyle = :dash, linewidth = 1, label = "1/√N")

# ## Changing the model
# Models are interchangeable: the same payoffs can be priced under, e.g., Heston or Kou.
heston = HestonProcess(0.2, 0.2, 0.01, 0.01, 0.0, 0.03)
kou = KouProcess(0.2, 5.0, 0.3, 30.0, 20.0)
[pricer(m, underlying, rfCurve, mcConfig, euOption) for m in (model, heston, kou)]

# The models differ in the distribution of the underlying at maturity. With a negative correlation between spot
# and variance, Heston has a fat left tail and a thin right one. Kou adds jumps to a Black-Scholes diffusion with
# the same volatility, so its distribution is wider, with fatter tails; Variance Gamma has a sharper peak and a
# fatter left tail than the normal log return of Black-Scholes:
heston_skew = HestonProcess(0.5, 0.2, 0.0, 2.0, -0.7, 0.04)
vg = VarianceGammaProcess(0.2, -0.1, 0.2)
mcDensity = MonteCarloConfiguration(50_000, 50)
log_returns(m) = log.(simulate(m, underlying, rfCurve, mcDensity, T)[:, end] ./ S0)
bins = range(-0.9, 0.7; length = 81)
named_models = [
    "Black-Scholes" => model,
    "Heston, ρ = -0.7" => heston_skew,
    "Kou" => kou,
    "Variance Gamma" => vg,
]
plot(; legend = :topleft, xlabel = "log return at maturity", ylabel = "density",
    title = "Distribution of the one year log return by model")
for (name, m) in named_models
    stephist!(log_returns(m); bins = bins, normalize = :pdf, label = name)
end
plot!()

# ## Looking at the paths
# `simulate` returns the simulated paths as an `Nsim × (Nstep + 1)` matrix, the first column being the spot.
S = simulate(model, underlying, rfCurve, mcConfig, T)
size(S)

# The first paths, with the strike of the call:
times = range(0, T, length = size(S, 2))
plot(times, S[1:30, :]'; color = 1, alpha = 0.45, linewidth = 1, label = "",
    legend = :topleft, xlabel = "time (years)", ylabel = "underlying",
    title = "30 simulated Black-Scholes paths")
hline!([K]; color = :gray, linestyle = :dash, label = "strike")

# ## Choosing by dispatch
# There is no switch statement anywhere: the right simulation is selected by multiple dispatch on the types of the arguments. The
# same call on a [`BlackScholesProcess`](@ref) runs plain Monte Carlo, antithetic variates or a Sobol sequence according to the `sampling`
# of the configuration, a kernel on the GPU when its mode is a `CudaMode`, and accounts for time dependent rates when the zero
# rate is a curve. The structs are parametric in the type of each number they hold, so a dual number anywhere (volatility, spot, rate,
# maturity, strike) goes through the whole computation: see [Automatic differentiation](@ref autodiff).
#
# Some features are package extensions, loaded with the package they need:
#
# | Package | Enables |
# |:--|:--|
# | `CUDA` | simulation on the GPU with `CudaMode` |
# | `Distributed` | the `MultiProcess` mode |
# | `Enzyme` | derivatives with Enzyme, see [Automatic differentiation](@ref autodiff) |
# | `Mooncake` | derivatives with Mooncake, on the GPU too with `CUDA` |
# | `Reactant` | models and smiles with traced numbers, for the closed forms that compile to XLA |
# | `StochasticDiffEq` | `MonteCarloDiffEqModel`, see [StochasticDiffEq.jl](@ref) |
# | `DualNumbers` | compatibility methods for this number type |
# | `VectorizedRNG` | fast vectorized random number generation |
