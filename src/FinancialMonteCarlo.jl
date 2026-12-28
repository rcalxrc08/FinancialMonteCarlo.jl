__precompile__()

module FinancialMonteCarlo

using Random # for randn! and related
using LinearAlgebra # isposdef and cholesky for the correlations of the multivariate models
using Accessors # setting fields
import Adapt # moving the arrays of the inputs to the device of the mode
using ChainRulesCore
using MuladdMacro: @muladd # fused multiply-adds in the kernels of the paths
using StaticArrays: SMatrix, SVector, pushfirst # isbits: the nodes of the curves (#79), the correlation matrix of a model (#86)
using OrderedCollections: OrderedDict # the entries of portfolios and market data sets, in insertion order
import CommonSolve: init, solve # the verbs of the pricing plans, shared with SciML (#94)
using ArraysOfArrays: ArraysOfArrays, VectorOfVectors, VectorOfArrays, flatview # the ragged layout of the surfaces (#83)
include("01_utils/utils.jl")
include("02_models/models.jl")
include("03_options/options.jl")
include("04_operations/io_utils.jl")
include("04_operations/operations.jl")
include("05_metrics/metrics.jl")
include("05_metrics/output_type.jl")
include("06_batches/batches.jl")
include("06_batches/multi_threading.jl")
include("01_utils/utils/constants.jl") # last: it names functions of every stage
export pricer, variance, confinter, delta, simulate, payoff, →

# The documented names that are not exported (#138): the defaults of a configuration, the engines, what is read or extended by a
# package with methods, models or payoffs of its own. The keyword `public` needs Julia 1.11.
@static if VERSION >= v"1.11"
    eval(Expr(:public, :StandardMC, :SerialMode, :execution_mode, :with_mode, :distribution, :CurveDifference, :parameter_vector, :parameter_count))
    eval(Expr(:public, :BrownianMotion, :GeometricBrownianMotion, :SubordinatedBrownianMotion, :subordinator_type, :JumpUniforms, :jump_count, :jump_quantile))
    eval(Expr(:public, :BaseProcess, :LevyProcess, :AbstractMonteCarloEngine, :AbstractMethod, :AbstractMonteCarloConfiguration, :AbstractSampling, :AbstractMode, :scales_with_forward, :price_type, :number_type))
    eval(Expr(:public, :PricingPlan, :AbstractPlanStructure, :plan_structure, :plan_values, :plan_price, :widen!))
    eval(Expr(:public, :Position, :Portfolio, :underlying))
end

end#End Module
