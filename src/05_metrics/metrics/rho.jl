bump_rate(rfCurve::ZeroRate{<:Number}, dr) = ZeroRate(rfCurve.r + dr)
bump_rate(rfCurve::ZeroRate{<:RateCurve}, dr) = ZeroRate(map(x -> x + dr, rfCurve.r))

"""
    rho(mcProcess, underlying, rfCurve, mcConfig, payoff[, dr])

Rho of `payoff` by forward finite difference: the zero rate (every node of a
curve of a [`ZeroRate`](@ref), i.e. a parallel shift) is bumped by `dr` and the payoff repriced with the
same seed. Returns a vector for a vector of payoffs or a smile.

# Arguments
- `mcProcess`: the model.
- `underlying`: the [`Underlying`](@ref) (spot and dividends), a tuple of them for a multivariate model.
- `rfCurve`: the zero rate curve.
- `mcConfig`: the [`MonteCarloConfiguration`](@ref).
- `payoff`: a payoff, a vector of payoffs, a smile or a [`FinancialMonteCarlo.Position`](@ref).
- `dr`: rate bump, by default `1e-7` where the prices are `Float64` and `sqrt(eps(T))` in another float type `T`; see [`delta`](@ref).
"""
function rho(mcProcess::BaseProcess, und::UnderlyingArg, rfCurve::AbstractZeroRateCurve, mcConfig::MonteCarloConfiguration, abstractPayoffs::Union{AbstractPayoff, Array{<:AbstractPayoff}, AbstractSmile, Position}, dr::Real = default_bump(price_float(mcProcess, und, rfCurve, abstractPayoffs), 1))
    dr_ = in_precision(price_float(mcProcess, und, rfCurve, abstractPayoffs), dr)
    prices = pricer(mcProcess, und, bump_rate(rfCurve, zero(dr_)), mcConfig, abstractPayoffs)
    prices_up = pricer(mcProcess, und, bump_rate(rfCurve, dr_), mcConfig, abstractPayoffs)
    return @. (prices_up - prices) / dr_
end

export rho;
