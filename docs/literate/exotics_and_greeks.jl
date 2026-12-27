# # Exotic options and greeks
#
# This tutorial goes through the path dependent payoffs and the ways of computing sensitivities.

using FinancialMonteCarlo, DualNumbers, Plots
default(size = (720, 400), linewidth = 2, framestyle = :axes, grid = :y, gridalpha = 0.25, titlefontsize = 11, guidefontsize = 10, legendfontsize = 9)

S0, K, r, T, d = 100.0, 100.0, 0.02, 1.0, 0.01
rfCurve = ZeroRate(r)
model = BlackScholesProcess(0.2)
und = Underlying(S0, d) # spot and dividends, passed next to the model
mcConfig = MonteCarloConfiguration(10_000, 50)

# ## Path dependent payoffs
# Barrier, Asian, American and Bermudan options are priced exactly like European ones.
# American and Bermudan options use the Longstaff-Schwartz regression ([Early exercise by regression](@ref)).
exotics = [
    BarrierOptionDownOut(T, K, 90.0),
    BarrierOptionUpIn(T, K, 120.0),
    DoubleBarrierOption(T, K, 80.0, 130.0),
    AsianFixedStrikeOption(T, K),
    AsianFloatingStrikeOption(T),
    AmericanOption(T, K, false),
    BermudanOption(collect(0.25:0.25:T), K, false),
    BinaryEuropeanOption(T, K),
]
pricer(model, und, rfCurve, mcConfig, exotics)

# ## Smiles
# A smile is a set of European (or binary) options with the same maturity and different strikes,
# all priced on the same paths.
smile = EuropeanOptionSmile(T, [80.0, 90.0, 100.0, 110.0, 120.0], [false, false, true, true, true])
pricer(model, und, rfCurve, mcConfig, smile)

# A smile prices many strikes on a single simulation, so a whole price curve costs one run:
strikes = collect(70.0:2.0:130.0)
calls = pricer(model, und, rfCurve, mcConfig, EuropeanOptionSmile(T, strikes, fill(true, length(strikes))))
puts = pricer(model, und, rfCurve, mcConfig, EuropeanOptionSmile(T, strikes, fill(false, length(strikes))))
plot(strikes, calls; color = "#2a78d6", label = "calls", legend = :top, xlabel = "strike", ylabel = "price", title = "European options by strike, one simulation per curve")
plot!(strikes, puts; color = "#eb6834", label = "puts")
annotate!([(strikes[3], calls[3], text("calls", 9, "#2a78d6", :left, :bottom)), (strikes[end-5], puts[end-5], text("puts", 9, "#eb6834", :right, :bottom))])

# ## Implied volatility
# Prices of different strikes are easier to compare as Black-Scholes implied volatilities: the volatility that,
# in the Black-Scholes formula, gives the Monte Carlo price. `blsimpv` from
# [FinancialToolbox.jl](https://github.com/rcalxrc08/FinancialToolbox.jl) inverts the formula. Black-Scholes itself
# gives a flat line at its volatility; the other models give a smile or a skew. Each curve is priced with one smile
# of out of the money options (puts below the spot, calls above), which have the smallest Monte Carlo error.
using FinancialToolbox: blsimpv

smile_strikes = collect(70.0:5.0:140.0)
otm_is_call = smile_strikes .>= S0
otm_smile = EuropeanOptionSmile(T, smile_strikes, otm_is_call)
mcSmile = MonteCarloConfiguration(100_000, 100; sampling = AntitheticMC())
smile_models = (("Black-Scholes", model, "#2a78d6"), ("Heston, ρ = -0.7", HestonProcess(0.5, 0.2, 0.0, 2.0, -0.7, 0.04), "#eb6834"), ("Kou", KouProcess(0.2, 5.0, 0.3, 30.0, 20.0), "#1baf7a"), ("Variance Gamma", VarianceGammaProcess(0.2, -0.1, 0.2), "#eda100"))
plot(; legend = :bottomleft, xlabel = "strike", ylabel = "implied volatility", title = "Implied volatility by strike, one year maturity")
for (name, m, colour) in smile_models
    prices = pricer(m, und, rfCurve, mcSmile, otm_smile)
    plot!(smile_strikes, blsimpv.(S0, smile_strikes, r, T, prices, d, otm_is_call); color = colour, marker = :circle, markersize = 3, markerstrokewidth = 0, label = name)
end
plot!()

# ## Bump and reprice
# `delta` and `rho` compute finite differences with respect to the spot and the zero rate,
# re-using the same seed for both evaluations.
euOption = EuropeanOption(T, K)
delta(model, und, rfCurve, mcConfig, euOption)
#-
rho(model, und, rfCurve, mcConfig, euOption)

# The bump is ``10^{-7}`` by default: the result is the derivative along the paths. For a payoff that jumps this is not the delta. An
# up-and-out call loses its value on the paths that a rise of the spot brings over the barrier, and with so small a bump there is no such
# path. A bump of about 1% of the spot sees them ([Bump and reprice](../theory/estimator.md#Bump-and-reprice)). The dashed line is the
# closed form, with the barrier moved by the correction for the 50 dates on which the simulation looks at it
# ([What a payoff sees of the path](../theory/schemes.md#What-a-payoff-sees-of-the-path)):
using FinancialToolbox: blsupout

barrier = 130.0
barrier_option = BarrierOptionUpOut(T, K, barrier)
mcDelta = MonteCarloConfiguration(50_000, 50; sampling = AntitheticMC())
spots = collect(70.0:2.0:128.0)
delta_default = [delta(model, Underlying(S, d), rfCurve, mcDelta, barrier_option) for S in spots]
delta_wide = [delta(model, Underlying(S - 0.5, d), rfCurve, mcDelta, barrier_option, 1.0) for S in spots]
closed_form(S) = blsupout(S, K, r, T, 0.2, d, barrier * exp(0.5826 * 0.2 * sqrt(T / 50)))
delta_exact = [closed_form(dual(S, 1.0)).epsilon for S in spots]
plot(spots, delta_default; color = "#2a78d6", label = "default bump: biased", legend = :topleft, xlabel = "spot", ylabel = "delta", title = "Delta of an up-and-out call by spot (strike 100, barrier 130)")
plot!(spots, delta_wide; color = "#eb6834", label = "bump of 1")
plot!(spots, delta_exact; color = :gray50, linestyle = :dash, linewidth = 1, label = "closed form")

# The delta is negative over most of the range where the option has a value: a rise of the spot makes the knock-out more likely.

# ## Automatic differentiation
# Any parameter can be a dual number: the derivative propagates through simulation and payoff.
# Here the dual part of the spot gives the delta,
pricer(model, Underlying(dual(S0, 1.0), d), rfCurve, mcConfig, euOption).epsilon

# and the dual part of the volatility gives the vega.
model_dual_vol = BlackScholesProcess(dual(0.2, 1.0))
pricer(model_dual_vol, und, rfCurve, mcConfig, euOption).epsilon

# ForwardDiff.jl and ReverseDiff.jl gradients work the same way, see
# [Automatic differentiation](@ref autodiff).
