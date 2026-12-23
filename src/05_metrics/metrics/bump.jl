# The bumps of the finite differences of delta and rho. The difference of the two prices is divided by a small number, so both
# must be computed in the same precision, with a bump that this precision resolves: a Float64 bump of 1e-7 on Float32 inputs
# gave a second price in another precision, and a delta of -2.46 instead of 0.55 (#134). The bump and the bumped input, in both
# prices, have the float type of the price (the input through bump_spot and bump_rate with a zero bump).

# The float type of the prices computed from inputs, below the dual numbers: ForwardDiff and ReverseDiff give eps in the
# type of the values. The dual numbers that are not Real do not all have an eps.
price_float(inputs...) = float_of(price_type(inputs...))
float_of(::Type{T}) where {T <: Real} = typeof(eps(T))
float_of(::Type{<:Number}) = Float64

# 1e-7 in Float64. In another precision sqrt(eps) of the scale of the input (one for a rate, and for a spot of zero): the rounding of
# the prices over the bump and the error of a forward difference, proportional to the bump, are then of the same order.
default_bump(::Type{Float64}, scale) = 1e-7
default_bump(::Type{FT}, scale) where {FT} = sqrt(eps(FT)) * (iszero(scale) ? one(scale) : scale)

# A given bump in the precision of the prices. Integers and dual numbers do not change it.
in_precision(::Type{FT}, bump::AbstractFloat) where {FT} = convert(FT, bump)
in_precision(::Type, bump) = bump
