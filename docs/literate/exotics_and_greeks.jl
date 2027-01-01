# # Price exotics and their sensitivities
#
# You will price contracts that depend on the whole path, and compute how their prices move with the spot and the volatility. You will
# also see a sensitivity that is wrong, and correct it. It continues [Price an option by simulation](getting_started.md).

using FinancialMonteCarlo, DualNumbers, Plots

model = BlackScholesProcess(0.2)
und = Underlying(100.0, 0.01)
rate = ZeroRate(0.02)
mc = MonteCarloConfiguration(50_000, 50; sampling = AntitheticMC())
nothing #hide

# ## Price several exotics at once
#
# A vector of contracts is priced on one set of paths:

exotics = [
    BarrierOptionUpOut(1.0, 100.0, 130.0),            # lost above 130
    DoubleBarrierOption(1.0, 100.0, 80.0, 130.0),     # lost below 80 or above 130
    AsianFixedStrikeOption(1.0, 100.0),               # pays on the average
    BermudanOption([0.5, 1.0], 100.0, false),         # a put with two exercise dates
]
pricer(model, und, rate, mc, exotics)

# ## Differentiate along the paths
#
# Write the input as a dual number with derivative one. The second part of the result is the derivative of the price. With the spot it is the delta:

asian = AsianFixedStrikeOption(1.0, 100.0)
pricer(model, Underlying(dual(100.0, 1.0), 0.01), rate, mc, asian).epsilon

# With the volatility it is the vega:

pricer(BlackScholesProcess(dual(0.2, 1.0)), und, rate, mc, asian).epsilon

# [`delta`](@ref) finds the first one in another way: it prices twice, and moves the spot in between.

delta(model, und, rate, mc, asian)

# ## When this is wrong
#
# Look at the option that is lost above 130. If the spot rises, more paths reach the barrier, and the option loses value on them. A
# derivative along each path does not see this. The default move of `delta` is so small that no path reaches the barrier
# because of it, so it has the same error. A move of 1 is wide enough.
#
# The plot has both, next to the formula. The formula is for a barrier that is checked at every moment, so its barrier is moved by the
# [correction for 50 dates](../theory/schemes.md#What-a-payoff-sees-of-the-path):

using FinancialToolbox: blsupout

up_and_out = BarrierOptionUpOut(1.0, 100.0, 130.0)
spots = collect(70.0:2.0:128.0)
delta_at(S, move...) = delta(model, Underlying(S, 0.01), rate, mc, up_and_out, move...)
moved_barrier = 130.0 * exp(0.5826 * 0.2 * sqrt(1.0 / 50))
formula(S) = blsupout(S, 100.0, 0.02, 1.0, 0.2, 0.01, moved_barrier)
plot(spots, delta_at.(spots); label = "default move: wrong", legend = :topleft,
    xlabel = "spot", ylabel = "delta",
    title = "Delta of a call of strike 100, lost above 130")
plot!(spots, delta_at.(spots .- 0.5, 1.0); label = "move of 1")
plot!(spots, [formula(dual(S, 1.0)).epsilon for S in spots];
    color = :gray, linestyle = :dash, linewidth = 1, label = "formula")

# Above a spot of about 105 the right delta is negative: a higher spot makes the option worth less, because the barrier is near. The wrong
# one is positive everywhere.
#
# The same happens for a binary option. [Differentiate a price](../manual/autodiff.md#When-the-derivatives-are-wrong) has the complete list of the
# cases to avoid.

# ## What to read next
#
# - [Differentiate a price](../manual/autodiff.md) computes many derivatives at once, and helps you choose a package
# - [Price a portfolio](portfolios.md) puts contracts on several assets together
# - [Choose a model](../manual/models.md) for a smile
