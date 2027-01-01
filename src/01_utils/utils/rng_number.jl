using FinancialToolbox.PrimalValues: innermost_value

# The zero of the number type of the draws: that of the value of the paths, without the derivatives that it may carry (dual numbers, series,
# tracked reals), so that a Float64 normal does not promote the arithmetic on Float32 (D-038).
get_rng_type(x) = zero(float(innermost_value(x)))
