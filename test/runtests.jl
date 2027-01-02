# Test entry point.
#
# Every file runs inside its own module, so files cannot leak variables into each other.
# Groups can be selected by name (case-insensitive), and files by the start of their path, e.g.
#     julia --project=. -e 'using Pkg; Pkg.test(test_args = ["models", "ad/zygote"])'
#     julia --project=test test/runtests.jl models
using Test

const TEST_GROUPS = ["Structs" => ["structs.jl", "engines.jl", "aqua.jl", "context.jl"], "Models" => ["models/black_scholes.jl", "models/barrier_closed_form.jl", "models/bachelier.jl", "models/heston.jl", "models/kou.jl", "models/merton.jl", "models/variance_gamma.jl", "models/normal_inverse_gaussian.jl", "models/lognormal_mixture.jl", "models/shifted.jl", "models/multivariate_black_scholes.jl", "models/parameters.jl", "models/number_types.jl", "models/families.jl", "models/diffeq.jl"], "Methods" => ["methods/sobol.jl", "methods/control_variates.jl", "methods/parallel.jl", "methods/multiprocess.jl"], "Metrics" => ["metrics/statistics.jl", "metrics/greeks.jl", "metrics/surfaces.jl", "metrics/plans.jl"], "AD" => ["ad/dual_numbers.jl", "ad/forward_diff.jl", "ad/reverse_diff.jl", "ad/mooncake.jl", "ad/enzyme.jl", "ad/taylor_series.jl", "ad/chain_rules.jl", "ad/zygote.jl", "ad/constants.jl", "ad/subordinators.jl"], "Portfolio" => ["portfolio/algebra.jl", "portfolio/multivariate.jl"]]

const SELECTED = lowercase.(ARGS)
selected(group, file) = isempty(SELECTED) || lowercase(group) in SELECTED || any(name -> startswith(file, name), SELECTED)

# The testsets report only at the end, so each file logs when it starts and how long it took: a hung file shows up in
# the log (a local run or CI) instead of a silent process.
function run_test_file(file)
    mod = @eval Main module $(Symbol(replace(file, r"[/.]" => "_"))) end
    @info "Running $file"
    flush(stderr)
    elapsed = @elapsed @testset "$file" begin
        Base.include(mod, joinpath(@__DIR__, file))
    end
    @info "Finished $file in $(round(elapsed, digits = 1)) s"
    flush(stderr)
end

@testset "FinancialMonteCarlo" begin
    for (group, files) in TEST_GROUPS
        chosen = filter(file -> selected(group, file), files)
        isempty(chosen) && continue
        @testset "$group" begin
            foreach(run_test_file, chosen)
        end
    end
end
