# Reactant (XLA): models, smiles and set_parameters! with traced numbers (#91), for the pricers that compile with
# Reactant (FinancialCalibrator's closed forms, FinancialToolbox ≥ 0.8.3). A traced number has no value while Reactant
# traces a function: a check on it would be a branch on a traced value, which XLA cannot compile, so traced values are not
# checked (the concrete arguments still are), as FinancialToolbox's domain_value does. An invalid traced parameter gives
# NaN prices instead of an exception.
module FinancialMonteCarloReactantExt

using Reactant: Reactant, TracedRNumber, AnyTracedRArray
import FinancialMonteCarlo: check_domain, check_dimension, check_argument, parameter_at

check_domain(::TracedRNumber{Bool}, value, msg::AbstractString) = nothing
check_dimension(::TracedRNumber{Bool}, msg::AbstractString) = nothing
check_argument(::TracedRNumber{Bool}, msg::AbstractString) = nothing

# set_parameters! reads a handful of parameters, one at a time: allowed on a traced array (a slice each)
parameter_at(param::AnyTracedRArray, i) = Reactant.@allowscalar param[i]

end # module
