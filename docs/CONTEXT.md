# Documentation

The Documenter + Literate site (`Documentation.yml`, GitHub Pages from Actions, master at the root, the latest release
in `stable/`).

## Inputs

| Load | Why |
|:--|:--|
| `make.jl` | pages in order (Tutorials, Guides, Explanation, Reference), the addresses of the pages that are gone, Literate rendering, no `deploydocs` |
| `figures.jl` | the picture of the home page, the smiles of the models and the charts of times (light and dark SVG) |
| `performance/scaling.jl` | the times of `src/assets/measurements.toml`, measured by hand |
| `literate/getting_started.jl`, `literate/exotics_and_greeks.jl`, `literate/portfolios.jl` | the tutorials |
| `literate/plot_style.jl` | the style of their plots (transparent, for the dark and the light theme), set by `make.jl` |
| `src/theory/` | the mathematics, as theorems with proofs that fold |
| `references/docs_design.md` | the shared design, the structure of the pages |
| `references/workflows.md` | the deployment of master and `stable/` |
| `references/public_api.md` | what `api.md` lists |

## Process

- Keep the manual, `api.md`, `extending.md`, the tutorials and the docstrings in step with the code in the same commit.
- A new model gets a card and a line in the list of cases of `src/manual/models.md`, and its exponent or its scheme in `src/theory/`; a new payoff goes in `src/manual/payoffs.md`.
- Measured times are in `src/assets/measurements.toml`, with the machine, the versions and the date.
- `make.jl` sets `canonical = "https://rcalxrc08.github.io/FinancialMonteCarlo.jl/stable/"` in `Documenter.HTML`, so search engines index one copy of each page; change it with the deployment.
- GR excludes 0.73.28 and 0.73.29 in `Project.toml` (`"0.73 - 0.73.27, 0.73.30"`): once a process has drawn a few
  figures, those two releases draw new colours with GR's colormap (purple, grey) instead of the theme's
  ([sciapp/gr#210](https://github.com/sciapp/gr/issues/210)). 0.73.30 draws like 0.73.27 (checked 2026-12-13 on the
  seven docs builds against the sites built with 0.73.27: the same colours on every page, but for the shades of
  FinancialMonteCarlo's hero gradient, within 10/255). Both stop drawing new colours after about 900 distinct colours
  in one process; the figures the docs draw with GR stay well below.

## Outputs

A site that builds with no warnings.

## Verify (Kaimon)

| Check | Expect |
|:--|:--|
| Docs build in a separate process: `julia --project=docs docs/make.jl` | builds, no warnings |
