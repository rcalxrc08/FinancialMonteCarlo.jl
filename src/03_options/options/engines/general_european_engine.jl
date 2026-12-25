
values_at_maturity(S::AbstractMatrix, T, T1, mcBaseData::AbstractMonteCarloConfiguration) = @views S[:, maturity_index(T, T1, mcBaseData)]

function payoff(S::AbstractMatrix{<:Number}, euPayoff::EuropeanPayoff, rfCurve::AbstractZeroRateCurve, mcBaseData::AbstractMonteCarloConfiguration, T1::Number = maturity(euPayoff))
    r = rfCurve.r
    T = euPayoff.T
    ST = values_at_maturity(S, T, T1, mcBaseData)
    phi(Sti::Number) = payout(Sti, euPayoff)
    discount = exp(-integral(r, T))
    # one fused broadcast: the discounted payoffs are the only array allocated
    return @. phi(ST) * discount
end
