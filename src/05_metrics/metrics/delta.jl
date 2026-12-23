"""
    delta(mcProcess, underlying, rfCurve, mcConfig, payoff[, dS0])
    delta(market, rfCurve, mcConfig, portfolio, underlying_name[, dS0])

Delta of `payoff` by forward finite difference: the spot of the underlying is bumped by `dS0` and
the payoff repriced with the same seed. For a [`MarketDataSet`](@ref) and a
[`FinancialMonteCarlo.Portfolio`](@ref), only the underlying called `underlying_name` is bumped
(also inside multivariate models); the delta is zero if it is not in the market data set.

# Arguments
- `mcProcess`: a single name model, or a [`MarketDataSet`](@ref) without `underlying`.
- `underlying`: the [`Underlying`](@ref) whose spot is bumped.
- `rfCurve`: the zero rate curve, e.g. [`ZeroRate`](@ref).
- `mcConfig`: the [`MonteCarloConfiguration`](@ref).
- `payoff`: a payoff, a vector of payoffs priced on the same paths, a smile, a [`FinancialMonteCarlo.Position`](@ref)
  or, with a [`MarketDataSet`](@ref), a [`FinancialMonteCarlo.Portfolio`](@ref).
- `dS0`: spot bump, by default `1e-7` where the prices are `Float64` and `S0 * sqrt(eps(T))` in another float type `T`, in which `1e-7`
  would be lost in the rounding of the prices. Both prices are computed in the float type of the price, and a given bump is converted to it.

For exact pathwise deltas use a dual number as spot, see the Automatic differentiation section of the manual.
"""
function delta(mcProcess::BaseProcess, und::AbstractUnderlying, rfCurve::AbstractZeroRateCurve, mcConfig::MonteCarloConfiguration, abstractPayoffs::Union{AbstractPayoff, Array{<:AbstractPayoff}, AbstractSmile, Position}, dS0::Real = default_bump(price_float(mcProcess, und, rfCurve, abstractPayoffs), und.S0))
    dS = in_precision(price_float(mcProcess, und, rfCurve, abstractPayoffs), dS0)
    prices = pricer(mcProcess, bump_spot(und, zero(dS)), rfCurve, mcConfig, abstractPayoffs)
    prices_up = pricer(mcProcess, bump_spot(und, dS), rfCurve, mcConfig, abstractPayoffs)
    return @. (prices_up - prices) / dS
end

function delta(market::MarketDataSet, rfCurve::AbstractZeroRateCurve, mcConfig::MonteCarloConfiguration, portfolio::Portfolio, name::String, dS0::Real = default_bump(price_float(rfCurve, portfolio, market), spot(market, name)))
    occursin('_', name) && throw(ArgumentError("deltas are defined on a single name, not $name"))
    haskey(market.underlyings, name) || return zero(price_type(rfCurve, portfolio, market))
    dS = in_precision(price_float(rfCurve, portfolio, market), dS0)
    price = pricer(bump_spot(market, name, zero(dS)), rfCurve, mcConfig, portfolio)
    return (pricer(bump_spot(market, name, dS), rfCurve, mcConfig, portfolio) - price) / dS
end

# The spot of name in the market data set, one if it is not there (its delta is zero, whatever the bump)
spot(market::MarketDataSet, name::String) = haskey(market.underlyings, name) ? market.underlyings[name].S0 : 1

# The market data set with the spot of name bumped by dS: its underlying, shared by every model of the name (alone or
# as a component of a multivariate model)
function bump_spot(market::MarketDataSet, name::String, dS::Real)
    underlyings = copy(market.underlyings)
    underlyings[name] = bump_spot(underlyings[name], dS)
    return MarketDataSet(underlyings, market.models)
end
bump_spot(und::AbstractUnderlying, dS::Real) = @set und.S0 += dS
