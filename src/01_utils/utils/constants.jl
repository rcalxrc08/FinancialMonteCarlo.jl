# The constants for differentiation (#155): one list for the three rule systems, which do not read each other's marks.
# Included last, since it names functions of every stage. ChainRules (Zygote) reads the @non_differentiable next to each
# function; the extensions of Enzyme and Mooncake define their rules in a loop over this list. What a back-end leaves out is
# below, with the reason. test/ad/constants.jl compares the list with the marks and with the rules of the extensions.
#
# A function is here only if its result has no derivative in any argument, for any number type, dual numbers included:
# nothing, integers, flags, types, random numbers. Its result shares no memory that could hold a derivative with its
# arguments. Not here: a function that allocates an array to be filled (draw_buffer, get_matrix_type), whose shadow is needed.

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

const NOT_CHAINRULES = (DRAWS..., subordinator_type, jump_count, exercise_times)
const NOT_ENZYME = ()
const NOT_MOONCAKE = ()
