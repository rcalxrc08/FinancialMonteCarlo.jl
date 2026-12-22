## Payoffs
abstract type AbstractPayoff{numtype <: Number} end
# A set of options of family T with the same maturity: not an AbstractPayoff, it has one value per strike
abstract type AbstractSmile{T} end

"""
    ControlVariates(variate, conf_variate, sampling = StandardMC(); price = nothing)

Control variates sampling for [`MonteCarloConfiguration`](@ref). A pilot simulation with
configuration `conf_variate` estimates the optimal coefficient of the control `variate`; the main
simulation then uses `sampling`. The control must have the same maturity as the priced payoff.

The method needs the exact (discounted) price of the control: pass it as `price`, e.g. from the
closed forms of FinancialToolbox (`blsprice`, `blsbin`, the barriers). It is known without it only
for a [`Forward`](@ref). Without it the price of the control is the mean of the pilot, which is
about as noisy as the main estimate and cancels most of the variance reduction (#75).

The main run prices the payoff and the control on the same paths; [`variance`](@ref) and [`confinter`](@ref) are those
of the estimator `X + c (V - E[V])`, with the samples of `sampling` (antithetic pairs with `AntitheticMC`).
"""
struct ControlVariates{abstractPayoff <: AbstractPayoff{<:Number}, abstractMonteCarloConfiguration <: AbstractMonteCarloConfiguration, abstractSampling <: AbstractSampling, P <: Union{Nothing, Number}} <: AbstractSampling
    variate::abstractPayoff
    conf_variate::abstractMonteCarloConfiguration
    sampling::abstractSampling
    price::P
    function ControlVariates(variate::T1, conf_variate::abstractMonteCarloConfiguration, sampling::abstractSampling = StandardMC(); price::P = nothing) where {T1 <: AbstractPayoff{<:Number}, abstractMonteCarloConfiguration <: AbstractMonteCarloConfiguration, abstractSampling <: AbstractSampling, P <: Union{Nothing, Number}}
        return new{T1, abstractMonteCarloConfiguration, abstractSampling, P}(variate, conf_variate, sampling, price)
    end
end
# The main simulation uses the sampling of the control variates
check_sampling(cv::ControlVariates, Nsim::Integer) = check_sampling(cv.sampling, Nsim)
check_sampling_mode(cv::ControlVariates, mode::AbstractMode) = check_sampling_mode(cv.sampling, mode)

abstract type SingleNamePayoff{numtype <: Number} <: AbstractPayoff{numtype} end
abstract type EuropeanPayoff{numtype <: Number} <: SingleNamePayoff{numtype} end
abstract type AmericanPayoff{numtype <: Number} <: SingleNamePayoff{numtype} end
abstract type BermudanPayoff{numtype <: Number} <: SingleNamePayoff{numtype} end
abstract type PathDependentPayoff{numtype <: Number} <: SingleNamePayoff{numtype} end
abstract type BarrierPayoff{numtype <: Number} <: PathDependentPayoff{numtype} end
abstract type AsianPayoff{numtype <: Number} <: PathDependentPayoff{numtype} end

#No multiple inheritance, sigh
abstract type BasketPayoff{numtype <: Number} <: AbstractPayoff{numtype} end
abstract type EuropeanBasketPayoff{numtype <: Number} <: BasketPayoff{numtype} end
abstract type AmericanBasketPayoff{numtype <: Number} <: BasketPayoff{numtype} end
abstract type BarrierBasketPayoff{numtype <: Number} <: BasketPayoff{numtype} end
abstract type AsianBasketPayoff{numtype <: Number} <: BasketPayoff{numtype} end

function maturity(x::abstractPayoff) where {abstractPayoff <: AbstractPayoff{<:Number}}
    return x.T
end

maturity(x::AbstractArray) = maximum(maturity, x)

const POSITIVE_FIELD_MESSAGES = Dict(:T => "Time to Maturity must be positive", :K => "Strike Price must be positive", :barrier => "Barrier must be positive")

# Defines and exports an option with the given numeric fields, all positive, plus isCall. A docstring can precede it.
macro option_type(name, family, fields...)
    nums = [Symbol(:num, i) for i in eachindex(fields)]
    typed_fields = [:($field::$num) for (field, num) in zip(fields, nums)]
    bounds = [:($num <: Number) for num in nums]
    checks = [:(check_domain($field > 0, $field, $(POSITIVE_FIELD_MESSAGES[field]))) for field in fields]
    check_name = Symbol(:check_, name)
    anys = [:(::Any) for _ in fields]
    return esc(quote
        Base.@__doc__ struct $name{$(bounds...), numtype <: Number} <: $family{numtype}
            $(typed_fields...)
            isCall::Bool
            function $name($(typed_fields...), isCall::Bool = true) where {$(bounds...)}
                $check_name($(fields...))
                zero_typed = zero_of_types($(nums...))
                return new{$(nums...), typeof(zero_typed)}($(fields...), isCall)
            end
        end
        # the validation of the fields, one @non_differentiable function (#85, checks.jl)
        function $check_name($(fields...))
            $(checks...)
        end
        ChainRulesCore.@non_differentiable $check_name($(anys...))
        export $name
    end)
end

call_put_sign(isCall::Bool) = ifelse(isCall, Int8(1), Int8(-1))
ChainRulesCore.@non_differentiable call_put_sign(::Any)

# The value of a vanilla option, of the type of all the inputs of the payoff, whichever enter the formula
function vanilla_payout(x::Number, K::Number, payoff_::AbstractPayoff{numtype}) where {numtype <: Number}
    zero_typed = zero_of_types(typeof(x), numtype)
    return max(call_put_sign(payoff_.isCall) * (x - K), zero_typed)
end

# The column of the paths, simulated up to T1, of the maturity T
maturity_index(T::Number, T1::Number, mcBaseData::AbstractMonteCarloConfiguration) = round(Int, T / T1 * mcBaseData.Nstep) + 1

"""
    payoff(S, payoff, rfCurve, mcConfig, T1 = maturity(payoff))

Discounted payout of `payoff` along each simulated path in `S`, i.e. the vector whose mean is the
price. `S` is the output of [`simulate`](@ref) up to time `T1`, which can be later than the
maturity of the payoff (as happens when several payoffs are priced on the same paths).

This is the generic interface: each payoff family has an engine implementing it on top of the
payoff specific `payout`, see the Extending section of the manual.
"""
function payoff(::AbstractMatrix, ::AbstractPayoff, ::AbstractZeroRateCurve, ::AbstractMonteCarloConfiguration, T1::Number = 0)
    error("Function used just for documentation")
end

# The paths of one component of a multivariate model, on the device of the mode
function payoff(S::Vector{<:AbstractMatrix{<:Number}}, optionData::Union{SingleNamePayoff, AbstractSmile}, rfCurve::abstractZeroRateCurve, mcBaseData::AbstractMonteCarloConfiguration, T1::num2 = optionData.T) where {abstractZeroRateCurve <: AbstractZeroRateCurve, num2 <: Number}
    check_dimension(length(S) == 1, "One matrix of paths for a single-name payoff")
    return payoff(S[1], optionData, rfCurve, mcBaseData, T1)
end
