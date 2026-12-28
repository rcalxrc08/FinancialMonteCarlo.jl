include("../testutils.jl")
using Enzyme: EnzymeRules
using Mooncake

# The constants for differentiation (#155): the list of src/01_utils/utils/constants.jl against the @non_differentiable marks and
# the rules that the extensions define from it. The one test of internals (test/CONTEXT.md): a function marked and not listed
# is a constant for Zygote alone, without a message. The gradients are checked in the files of the back-ends.
@testset "Constants for differentiation" begin
    constants = FinancialMonteCarlo.CONSTANTS
    @test allunique(constants)
    @testset "exceptions of $name" for (name, exceptions) in ("ChainRules" => FinancialMonteCarlo.NOT_CHAINRULES, "Enzyme" => FinancialMonteCarlo.NOT_ENZYME, "Mooncake" => FinancialMonteCarlo.NOT_MOONCAKE)
        @test allunique(exceptions)
        @test isempty(setdiff(exceptions, constants))
    end
    # The function of a rule, from the type at the given position of its signature.
    rule_function(method, position) = Base.unwrap_unionall(method.sig).parameters[position].instance
    # @non_differentiable defines an frule, which the package writes for no other function.
    marked = [rule_function(m, 3) for m in methods(FinancialMonteCarlo.ChainRulesCore.frule) if m.module === FinancialMonteCarlo]
    @test Set(marked) == Set(setdiff(constants, FinancialMonteCarlo.NOT_CHAINRULES))
    # path_range has a derivative, which the barriers do not use: a rule of its own, out of the list
    path_range = FinancialMonteCarlo.path_range
    @test path_range ∉ constants
    enzyme_extension = Base.get_extension(FinancialMonteCarlo, :FinancialMonteCarloEnzymeCoreExt)
    inactive = [rule_function(m, 2) for m in methods(EnzymeRules.inactive) if m.module === enzyme_extension]
    @test Set(inactive) == Set([path_range; setdiff(constants, FinancialMonteCarlo.NOT_ENZYME)...])
    # Enzyme asks whether a rule applies to the arguments and never calls it: called here, for any number and type of them.
    @test all(f -> isnothing(EnzymeRules.inactive(f)) && isnothing(EnzymeRules.inactive(f, 1.0, [1.0], "")), inactive)
    is_primitive(f, mode) = Mooncake.is_primitive(Mooncake.MinimalCtx, mode, Tuple{typeof(f), Float64}, Base.get_world_counter())
    @testset "Mooncake, $mode" for mode in (Mooncake.ForwardMode, Mooncake.ReverseMode)
        @test Set(filter(f -> is_primitive(f, mode), constants)) == Set(setdiff(constants, FinancialMonteCarlo.NOT_MOONCAKE))
        @test is_primitive(path_range, mode)
    end
end
