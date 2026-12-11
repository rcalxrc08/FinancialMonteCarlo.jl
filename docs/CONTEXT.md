# Documentation

The Documenter + Literate site (`Documentation.yml`, GitHub Pages from Actions, master at the root, the latest release
in `stable/`).

## Inputs

| Load | Why |
|:--|:--|
| `make.jl` | pages in order (tutorials, manual `Manual NN`, extending, API), Literate rendering, no `deploydocs` |
| `figures.jl` | figures simulated at build time (light and dark SVG), `hero_figure` |
| `literate/getting_started.jl`, `literate/exotics_and_greeks.jl`, `literate/portfolios.jl` | the tutorials |
| `references/docs_design.md` | the shared design, the manual structure, the bestiaries |
| `references/workflows.md` | the deployment of master and `stable/` |
| `references/public_api.md` | what `api.md` lists |

## Process

- Keep the manual, `api.md`, `extending.md`, the tutorials and the docstrings in step with the code in the same commit.
- A new model gets a card in `src/manual/bestiary.md`; a new payoff a row in `src/manual/payoff_bestiary.md`.
- Measured numbers say on which machine they were taken.
- `make.jl` sets `canonical = "https://rcalxrc08.github.io/FinancialMonteCarlo.jl/stable/"` in `Documenter.HTML`, so search engines index one copy of each page; change it with the deployment.
- GR is capped at 0.73.27 in `Project.toml`: from 0.73.28 (0.73.29 included), once a process has drawn a few
  figures, GR draws new colours with its colormap's (purple, grey) instead of the theme's
  ([sciapp/gr#210](https://github.com/sciapp/gr/issues/210), closed as fixed in 0.73.29, which still does it;
  checked 2026-12-11). Remove the cap when a GR release draws `docs/figures.jl` in the theme colours.

## Outputs

A site that builds with no warnings.

## Verify (Kaimon)

| Check | Expect |
|:--|:--|
| Docs build in a separate process: `julia --project=docs docs/make.jl` | builds, no warnings |
