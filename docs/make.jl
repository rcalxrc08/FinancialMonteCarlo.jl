# Build the documentation site:
#     julia --project=docs -e 'using Pkg; Pkg.instantiate()'
#     julia --project=docs docs/make.jl
# The HTML ends up in docs/build; on GitHub Actions (.github/workflows/Documentation.yml) it is uploaded as the Pages
# artifact and deployed with GitHub Pages, at the site root (master) and in stable/ (the latest release).
using Documenter, Literate, FinancialMonteCarlo

# The tutorials draw plots with GR, which needs no display in this mode (CI runners have none).
ENV["GKSwstype"] = "100"

# Tutorials are Literate.jl scripts in docs/literate, rendered to markdown (and executed) at build time.
const LITERATE_DIR = joinpath(@__DIR__, "literate")
const TUTORIALS_DIR = joinpath(@__DIR__, "src", "tutorials")
const TUTORIALS = ["getting_started.jl", "exotics_and_greeks.jl", "portfolios.jl"]
for tutorial in TUTORIALS
    Literate.markdown(joinpath(LITERATE_DIR, tutorial), TUTORIALS_DIR; documenter = true)
end

# The figures of the home page are computed with the package, in a light and a dark variant (see figures.jl and
# assets/figures.css), in a module of their own.
module DocumentationFigures
include(joinpath(@__DIR__, "figures.jl"))
end

using Plots
include(joinpath(LITERATE_DIR, "plot_style.jl"))

makedocs(
    sitename = "FinancialMonteCarlo.jl",
    authors = "rcalxrc08",
    modules = [FinancialMonteCarlo],
    repo = Remotes.GitHub("rcalxrc08", "FinancialMonteCarlo.jl"),
    format = Documenter.HTML(prettyurls = get(ENV, "CI", nothing) == "true", assets = ["assets/favicon.ico", "assets/figures.css", "assets/style.css", "assets/site.css", "assets/home.css", "assets/theme.js", "assets/page.js"], size_threshold_warn = 200 * 1024, size_threshold = 400 * 1024, canonical = "https://rcalxrc08.github.io/FinancialMonteCarlo.jl/"),
    pages = [
        "Home" => "index.md",
        "Tutorials" => ["Price an option by simulation" => "tutorials/getting_started.md", "Price exotics and their sensitivities" => "tutorials/exotics_and_greeks.md", "Price a portfolio" => "tutorials/portfolios.md"],
        "Guides" => ["Choose a model" => "manual/models.md", "Choose a payoff" => "manual/payoffs.md", "Describe the market" => "manual/market_data.md", "Configure the simulation" => "manual/configuration.md", "Compute prices, errors and deltas" => "manual/metrics.md", "Differentiate a price" => "manual/autodiff.md", "Make it faster" => "manual/performance.md", "Use an SDE as a model" => "manual/diffeq.md", "Extend the package" => "extending.md"],
        "Explanation" => ["Models and martingales" => "theory/pricing.md", "From a model to its paths" => "theory/schemes.md", "The Monte Carlo estimator" => "theory/estimator.md", "Early exercise by regression" => "theory/early_exercise.md"],
        "Reference" => ["API" => "api.md"],
    ],
    warnonly = [:missing_docs]
)

# The pages that are gone: their addresses lead to the page that has the subject now, at the same section. The links are relative, so
# they work at the root (master) and in stable/.
for (old, new) in ("manual/overview" => "tutorials/getting_started", "manual/bestiary" => "manual/models", "manual/payoff_bestiary" => "manual/payoffs", "manual/portfolios" => "tutorials/portfolios")
    page = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>This page moved</title><meta name="robots" content="noindex"><link rel="canonical" href="https://rcalxrc08.github.io/FinancialMonteCarlo.jl/$new/"><script>location.replace("../../$new/" + location.hash)</script></head><body><p>This page moved to <a href="../../$new/">$new</a>.</p></body></html>"""
    write(joinpath(mkpath(joinpath(@__DIR__, "build", old)), "index.html"), page)
end
