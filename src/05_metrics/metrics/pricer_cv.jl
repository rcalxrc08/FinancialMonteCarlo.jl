# The expectation of the discounted control: the price given to ControlVariates, the closed form of a forward, or the
# mean of the pilot, which cancels most of the variance reduction (#75)
control_price(price::Number, variate, variate_values, und, T) = price
control_price(::Nothing, ::AbstractPayoff, variate_values, und, T) = mean(variate_values)
control_price(::Nothing, ::Forward, variate_values, und::AbstractUnderlying, T) = und.S0 * exp(-integral(und.d, T))

# The pilot run: the optimal coefficient c = -cov(V, X) / var(V) and the expectation of the control E[V]. It runs once,
# outside the batches of the main run, so that every batch uses the same c and E[V]. Returns the configuration of the
# main run too, with the inner sampling in place of the control variates.
function control_variate_setup(mcProcess::BaseProcess, und::UnderlyingArg, rfCurve::AbstractZeroRateCurve, mcConfig::MonteCarloConfiguration{<:ControlVariates}, abstractPayoff::AbstractPayoff)
    cv = mcConfig.sampling
    T = maturity(abstractPayoff)
    check_argument(T == cv.variate.T, "The control variate must have the maturity of the payoff")
    pilot = cv.conf_variate
    set_seed!(pilot)
    S_pilot = simulate(mcProcess, und, rfCurve, pilot, T)
    variate_values = payoff(S_pilot, cv.variate, rfCurve, pilot)
    option_values = payoff(S_pilot, abstractPayoff, rfCurve, pilot)
    c = -cov(variate_values, option_values) / var(variate_values)
    price_var = control_price(cv.price, cv.variate, variate_values, und, T)
    main = @set mcConfig.sampling = cv.sampling
    return main, c, price_var
end

# The per-path values of the estimator on the main run, Y_i = X_i + c (V_i - E[V]): one simulation, the payoff and its
# control each with its own concrete type (#88). Given the pilot, c and E[V] are constants, so the Y_i are independent
# (antithetic pairs with AntitheticMC inside) and their moments are those of the price.
function control_variate_values(mcProcess::BaseProcess, und::UnderlyingArg, rfCurve::AbstractZeroRateCurve, main::MonteCarloConfiguration, abstractPayoff::AbstractPayoff, variate::AbstractPayoff, c, price_var)
    set_seed!(main)
    S = simulate(mcProcess, und, rfCurve, main, maturity(abstractPayoff))
    option_values = payoff(S, abstractPayoff, rfCurve, main)
    variate_values = payoff(S, variate, rfCurve, main)
    return @. muladd(c, variate_values - price_var, option_values)
end

function pricer(mcProcess::BaseProcess, und::UnderlyingArg, rfCurve::AbstractZeroRateCurve, mcConfig::MonteCarloConfiguration{<:ControlVariates}, abstractPayoff::AbstractPayoff)
    main, c, price_var = control_variate_setup(mcProcess, und, rfCurve, mcConfig, abstractPayoff)
    return mean(control_variate_values(mcProcess, und, rfCurve, main, abstractPayoff, mcConfig.sampling.variate, c, price_var))
end

# The moments of the estimator, not of the plain payoff: variance and confinter report the reduced variance
function payoff_moments(mcProcess::BaseProcess, und::UnderlyingArg, rfCurve::AbstractZeroRateCurve, mcConfig::MonteCarloConfiguration{<:ControlVariates}, abstractPayoff::AbstractPayoff)
    main, c, price_var = control_variate_setup(mcProcess, und, rfCurve, mcConfig, abstractPayoff)
    return path_moments(control_variate_values(mcProcess, und, rfCurve, main, abstractPayoff, mcConfig.sampling.variate, c, price_var), main)
end
