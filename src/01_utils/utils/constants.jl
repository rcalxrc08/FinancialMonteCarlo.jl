# The constants for differentiation (#155): one list for the three rule systems, which do not read each other's marks.
# Included last, since it names functions of every stage. ChainRules (Zygote) reads the @non_differentiable next to each
# function; the extensions of Enzyme and Mooncake define their rules in a loop over this list. What a back-end leaves out is
# below, with the reason. test/ad/constants.jl compares the list with the marks and with the rules of the extensions.
#
# A function is here only if its result has no derivative in any argument, for any number type, dual numbers included:
# nothing, integers, flags, types, random numbers. Its result shares no memory that could hold a derivative with its
# arguments. Not here:
# - a function that allocates an array to be filled (draw_buffer, get_matrix_type), whose shadow is needed;
# - path_range, whose result has a derivative that the barriers do not use: it has a rule of its own in the two extensions;
# - an index or a flag from a few scalar operations (maturity_index, is_alive): a rule for it gains nothing.

# The checks of the constructors and of the arguments. The payoffs without a check of their own here call check_maturity.
const CHECKS = (check_domain, check_dimension, check_argument, check_maturity, check_volatility, check_spot, check_curve, check_configuration, check_extension, check_nbatches, check_underlyings, check_independent_streams, check_batch_size, check_heston, check_kou, check_merton, check_vg, check_nig, check_lnm, check_shift, check_multivariate_black_scholes, check_correlation, check_unit_diagonal, check_bermudan, check_double_barrier, check_european_nd, check_EuropeanOption, check_BinaryEuropeanOption, check_AmericanOption, check_BinaryAmericanOption, check_AsianFixedStrikeOption, check_BarrierOptionDownIn, check_BarrierOptionDownOut, check_BarrierOptionUpIn, check_BarrierOptionUpOut, validate_abstract_smile, validate_abstract_surface)
# The generator and the numbers drawn from it
const DRAWS = (set_seed!, draw_uniform, draw_exponential, draw_normal, sobol_skip!, record_jumps)
const CONSTANTS = (
    CHECKS...,
    DRAWS...,
    # number types and signs
    zero_of_types,
    call_put_sign,
    price_type,
    subordinator_type,
    # indices and counts
    nonzero_legs,
    leg_index,
    maturity_indices,
    jump_count,
    exercise_times,
    # the structure of a plan (#94), which holds no number of the model or of the market
    plan_structure,
    kept_structure,
    widen!
)

# Not marked @non_differentiable: they are called only inside the simulations and the payoffs along the paths, which Zygote
# does not differentiate (#80).
const NOT_CHAINRULES = (DRAWS..., subordinator_type, jump_count, exercise_times)
# Called on every element of a broadcast by the payouts, where they are a constant and a select, inlined. A rule makes a call
# of each: 10% of a gradient of one step, with Enzyme and with Mooncake.
const NOT_IN_BROADCASTS = (zero_of_types, call_put_sign)
# Not inactive for Enzyme. A check returns nothing: there is nothing to differentiate, and the rule stops its inlining.
# price_type is a type known when the caller is compiled: a rule gains nothing in either.
const NOT_ENZYME = (CHECKS..., NOT_IN_BROADCASTS..., price_type)
# Not a primitive of Mooncake.
const NOT_MOONCAKE = (NOT_IN_BROADCASTS..., price_type)
