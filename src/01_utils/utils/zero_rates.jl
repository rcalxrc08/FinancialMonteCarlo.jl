# What discounts and gives the drift: ZeroRate here, or a type of the user with the field r. The metrics take the abstract
# type, so that it can be plugged in.
abstract type AbstractZeroRateCurve end

"""
    ZeroRate(r)

Zero rate curve used for discounting and for the risk neutral drift: `r` is a constant rate, or a curve of
instantaneous rates (a [`RateCurve`](@ref), or an [`ImpliedCurve`](@ref) to
reproduce quoted zero rates). One type, whose methods dispatch on the type of `r` where they differ.

# Examples
```julia
ZeroRate(0.02)
ZeroRate(RateCurve([0.01, 0.02], 1.0))          # instantaneous rates on a uniform grid up to 1
ZeroRate(ImpliedCurve([0.01, 0.02], [0.5, 1.0]))   # zero rates quoted at 0.5 and 1
```
"""
struct ZeroRate{R <: Rate} <: AbstractZeroRateCurve
    r::R
    ZeroRate(r::R) where {R <: Rate} = new{R}(r)
end

export ZeroRate;
