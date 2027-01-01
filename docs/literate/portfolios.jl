# # Price a portfolio
#
# You will combine contracts on one asset, then put several assets in one portfolio, and then let the assets move together.

using FinancialMonteCarlo, Plots

rate = ZeroRate(0.02)
mc = MonteCarloConfiguration(50_000, 50; sampling = AntitheticMC())
nothing #hide

# ## Combine contracts on one asset
#
# Contracts on the same asset can be added, subtracted and multiplied by a number:

straddle = EuropeanOption(1.0, 100.0) + EuropeanOption(1.0, 100.0, false)
bull_spread = EuropeanOption(1.0, 95.0) - EuropeanOption(1.0, 105.0)
position = 2.0 * straddle - bull_spread

# A combination is priced like one contract, on one set of paths. So its interval is that of the whole, with the contracts moving together:

model = BlackScholesProcess(0.2)
und = Underlying(100.0, 0.01)
confinter(model, und, rate, mc, position)

# The same contract appears once in a combination, with the sum of its weights:

straddle + 3.0 * EuropeanOption(1.0, 100.0)

# This is the value of two of them for each spot, today and at maturity:

spots = collect(70.0:2.0:130.0)
value_today(p) = [pricer(model, Underlying(S, 0.01), rate, mc, p) for S in spots]
plot(spots, value_today(straddle); color = 1, label = "straddle, today", legend = :top,
    xlabel = "spot", ylabel = "value", title = "Two combinations, today and at maturity")
plot!(spots, value_today(bull_spread); color = 2, label = "bull spread, today")
at_maturity = (linestyle = :dash, linewidth = 1)
plot!(spots, abs.(spots .- 100); color = 1, label = "straddle, at maturity", at_maturity...)
plot!(spots, clamp.(spots .- 95, 0, 10);
    color = 2, label = "bull spread, at maturity", at_maturity...)

# ## Put several assets in a portfolio
#
# Give each asset a name. A market links a name to its model and its asset, with the arrow `→`, typed `\to` and the tab key. A portfolio
# links the same name to a contract. Both grow with `+`:

market = "ENI" → (BlackScholesProcess(0.2), Underlying(100.0, 0.01))
market += "AAPL" → (KouProcess(0.25, 5.0, 0.3, 30.0, 20.0), Underlying(150.0))

portfolio = "ENI" → straddle
portfolio += "AAPL" → 3.0 * AsianFixedStrikeOption(1.0, 150.0)

pricer(market, rate, mc, portfolio)

# The sensitivity to the spot of one asset takes its name:

delta(market, rate, mc, portfolio, "AAPL")

# !!! warning "A name that is not in the market is worth zero"
#     If the portfolio has a name that the market does not have, its contracts add nothing to the price, and there is no error message. Check the names.
#
# The assets of this market are independent of each other. `SobolMC` is not available for a portfolio on several models.

# ## Several assets together
#
# To let two assets move together, give them one model, [`MultivariateBlackScholesProcess`](@ref), with their correlation. The market
# links it to the names of both:

eni, aapl = Underlying(100.0, 0.01), Underlying(150.0)
models = BlackScholesProcess(0.2), BlackScholesProcess(0.3)
correlated = MultivariateBlackScholesProcess(models..., 0.5)
joint_market = ("ENI", "AAPL") → (correlated, (eni, aapl))
nothing #hide

# Each point is a path. The returns of the two assets at maturity go up and down together, and the second moves more:

paths = simulate(correlated, (eni, aapl), rate, MonteCarloConfiguration(2_000, 1), 1.0)
log_return(S) = log.(S[:, end] ./ S[:, 1])
scatter(log_return(paths[1]), log_return(paths[2]); markersize = 3, alpha = 0.4, label = "",
    xlabel = "log-return of ENI", ylabel = "log-return of AAPL",
    title = "Two assets with a correlation of 0.5")

# A basket option pays on the sum of the two prices, so it belongs to both names. A contract on one of them belongs to its name alone:

basket = ("ENI", "AAPL") → EuropeanOptionND(1.0, 250.0)
basket += "ENI" → AmericanOption(1.0, 100.0, false)
pricer(joint_market, rate, mc, basket)
#-
delta(joint_market, rate, mc, basket, "AAPL")

# ## What to read next
#
# - [Choose a payoff](../manual/payoffs.md) has the contracts that you can combine
# - [Compute prices, errors and deltas](../manual/metrics.md) explains what the errors contain
# - [Portfolios](@ref api-portfolios) in the API has every function
