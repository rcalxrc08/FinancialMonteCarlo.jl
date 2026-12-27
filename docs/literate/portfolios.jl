# # Portfolios and multivariate models
#
# Contracts can be combined into positions and portfolios, and priced against a set of models,
# one for each underlying.

using FinancialMonteCarlo

S0, K, r, T, d = 100.0, 100.0, 0.02, 1.0, 0.01
rfCurve = ZeroRate(r)
mcConfig = MonteCarloConfiguration(10_000, 30)

# ## Positions
# Payoffs on the same underlying form a vector space: they can be added and scaled.
# The result is a [`FinancialMonteCarlo.Position`](@ref): the payoffs with their weights, in the order they were added.
straddle = EuropeanOption(T, K) + EuropeanOption(T, K, false)
#-
bull_spread = EuropeanOption(T, 95.0) - EuropeanOption(T, 105.0)
#-
model = BlackScholesProcess(0.2)
und = Underlying(S0, d) # spot and dividends, passed next to the model
position = 2.0 * straddle - bull_spread
pricer(model, und, rfCurve, mcConfig, position)

# The rules of this algebra:
#
# - The same contract appears once and its weights add up. Two payoffs are the same contract when they have the same type and equal
#   parameters, whatever their number types: `EuropeanOption(T, 100) + EuropeanOption(T, 100.0)` is one leg of weight 2.
# - A leg whose weight is exactly zero is removed: `c - c` is the empty position, and a netted leg no longer sets how far the paths are
#   simulated. A weight that is a dual number with value zero is kept, since it can carry a derivative.
# - The weights are promoted to one type, so a position of payoffs of one type (spreads, butterflies, strips) is concretely typed and
#   its price is inferred.
# - `position[payoff]` is the weight of `payoff` (zero if absent), and a position iterates as `payoff => weight` pairs.
#   `FinancialMonteCarlo.Position(payoff => weight, ...)` builds one directly, and `sum(positions)` adds several.
#
# A position is priced on a single simulation, up to the largest maturity of its legs, path by path: its discounted payoff along each path
# is the weighted sum of those of its legs. So its variance and its confidence interval are those of the position as a whole, with
# the correlation between the legs, and `delta` and `rho` bump and reprice it like a single payoff:
confinter(model, und, rfCurve, mcConfig, position)

# A position is priced like a single payoff, so its value can be drawn against the spot, here with its
# payoff at maturity (the value it converges to as the maturity approaches):
using Plots
default(size = (720, 400), linewidth = 2, framestyle = :axes, grid = :y, gridalpha = 0.25, titlefontsize = 11, guidefontsize = 10, legendfontsize = 9)

spots = collect(70.0:2.0:130.0)
value_today(position, S) = pricer(model, Underlying(S, d), rfCurve, mcConfig, position)
plot(spots, [value_today(straddle, S) for S in spots]; color = "#2a78d6", label = "straddle, today", legend = :top, xlabel = "spot", ylabel = "value", title = "Value of two positions by spot, today and at maturity")
plot!(spots, abs.(spots .- K); color = "#2a78d6", linestyle = :dash, linewidth = 1, label = "straddle, at maturity")
plot!(spots, [value_today(bull_spread, S) for S in spots]; color = "#eb6834", label = "bull spread 95-105, today")
plot!(spots, clamp.(spots .- 95.0, 0.0, 10.0); color = "#eb6834", linestyle = :dash, linewidth = 1, label = "bull spread, at maturity")

# ## Market data sets and portfolios
# A `MarketDataSet` links underlying names to their underlyings and models with the `→` operator (typed
# `\to<TAB>`), a portfolio links underlying names to positions. `name → (model, underlying)` links both at once.
# Both combine with `+`, and adding portfolios adds the positions on the same name.
market = "ENI" → (BlackScholesProcess(0.2), Underlying(S0, d))
market += "AAPL" → (KouProcess(0.25, 5.0, 0.3, 30.0, 20.0), Underlying(150.0, 0.0))

portfolio = "ENI" → straddle
portfolio += "AAPL" → 3.0 * AsianFixedStrikeOption(T, 150.0)

pricer(market, rfCurve, mcConfig, portfolio)

# Each underlying is simulated once. The models are simulated one after the other, in the order of the market data set, from one stream
# of random numbers seeded once, so the underlyings are independent. (With `SobolMC`, which would give every model the same points,
# a portfolio on several models is an error.) Names in the market data set that have no position are not simulated.
#
# !!! warning
#     Positions on names that are missing from the market data set are not priced: they contribute zero to the price.
#
# Delta with respect to a single underlying of the market data set: its spot is bumped, in every model that
# uses it.
delta(market, rfCurve, mcConfig, portfolio, "AAPL")

# ## Multivariate models
# `MultivariateBlackScholesProcess` correlates the Brownian motions of Black-Scholes models.
# A multivariate model is linked to the tuple of the names of its components, and simulated from their
# underlyings, a tuple in the same order. Its paths have the joint law of the model at all the dates, so every payoff can be priced on them.
ρ = [1.0 0.5; 0.5 1.0]
basket_model = MultivariateBlackScholesProcess(ρ, BlackScholesProcess(0.2), BlackScholesProcess(0.3))
basket_market = ("ENI", "AAPL") → (basket_model, (Underlying(S0, d), Underlying(S0, d)))

# `simulate` returns one path matrix per component. The log returns at maturity of the two components are
# correlated by `ρ`, while each keeps the distribution of its own model (the second is wider,
# since its volatility is 30%):
S_basket = simulate(basket_model, (Underlying(S0, d), Underlying(S0, d)), rfCurve, mcConfig, T)
returns_1 = log.(S_basket[1][:, end] ./ S0)
returns_2 = log.(S_basket[2][:, end] ./ S0)
scatter(returns_1[1:2_000], returns_2[1:2_000]; color = "#2a78d6", markersize = 3, markerstrokewidth = 0, alpha = 0.4, label = "", xlabel = "log return of ENI", ylabel = "log return of AAPL", title = "Log returns at maturity of correlated Black-Scholes, ρ = 0.5 (2000 paths)")

# Basket payoffs such as [`EuropeanOptionND`](@ref) refer to the whole basket, while single name payoffs refer to one of the components and are
# priced on its paths. The delta of a name bumps its underlying, so every model that uses it moves, alone or in a multivariate model.
basket_portfolio = ("ENI", "AAPL") → EuropeanOptionND(T, K)
basket_portfolio += "ENI" → EuropeanOption(T, K)
pricer(basket_market, rfCurve, mcConfig, basket_portfolio)
#-
delta(basket_market, rfCurve, mcConfig, basket_portfolio, "AAPL")

# See [Portfolios](@ref api-portfolios) in the API reference.
