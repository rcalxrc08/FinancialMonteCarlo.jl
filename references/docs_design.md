# Documentation design

_The Documenter site: who reads it, what each page is for, how it looks._ (Layer 3 reference: stable facts, loaded only when a stage CONTEXT.md lists it.)

## The reader

A quant or a Julia programmer with a contract that has no formula: it depends on the path, can be exercised early, or its model has jumps or a random volatility. In the first minute they want to know whether the package has their model and their contract, and how to get a price and its error.

What the package does and similar ones do not, in the order the home page shows it, each with code and its result:

1. Every model works with every payoff, in one call of `pricer`, which the methods of the other packages share.
2. The simulation can be differentiated in any input.
3. A payoff or a model of the reader needs a type and one method.

## The pages

One job for each page ([Diataxis](https://diataxis.fr)): tutorials, how-to guides, explanations, a reference. `make.jl` has their order.

| Page | The question it answers |
|:--|:--|
| `index.md` | What is it, and is it for me? |
| `tutorials/getting_started.md` | How do I price an option, and how good is the price? |
| `tutorials/exotics_and_greeks.md` | How do I price exotics, and their sensitivities? |
| `tutorials/portfolios.md` | How do I price a book on several assets? |
| `manual/models.md` | Which model for my case, and how do I write it? |
| `manual/payoffs.md` | Which contract, and how do I write it? |
| `manual/market_data.md` | How do I give it my rates and dividends? |
| `manual/configuration.md` | How many paths and steps, which sampling, where does it run? |
| `manual/metrics.md` | How do I get an error, a delta, many prices? |
| `manual/autodiff.md` | When are the derivatives wrong, and which package? |
| `manual/performance.md` | How do I make it faster? |
| `manual/diffeq.md` | How do I use my SDE? |
| `extending.md` | How do I add a payoff, a model or a method? |
| `theory/` | Why does it work? All the mathematics, with its proofs |
| `api.md` | Reference |

- The tutorials are Literate scripts in `docs/literate`, run at build time.
- The site has two copies: `master` at the root and the latest release in `stable/`. A link between pages is relative, so it works in both.
- No example needs a Julia later than 1.10.
- An address never disappears: `make.jl` writes a page that leads to the new place.

## Rules for the content and the look

They are those of FinancialCalibrator.jl, in its `references/docs_design.md`: the answer first, plain English, no internal names nor issue numbers, a table only for a lookup with two or three columns, a chart for a comparison of numbers, one picture on the home page. For this package:

- A card of `models.md` has the dynamics, an example that runs, the parameters with their meaning and limits, whether the simulation is exact, and what is wrong with it if anything.
- A limit that changes a result is in the page where the reader makes the mistake, and in the list of `autodiff.md`: barriers and binaries, the intensity of the jumps, Heston when ``2κθ`` is much smaller than ``σ^2``, maturities off the time grid, names missing from a market.
- Closed forms come from FinancialToolbox, never written by hand.

## How it is built

- `figures.jl` draws the picture of the home page (an SVG written by hand, from the variables of its `@example` block), the smiles of `models.md` and the charts of times, in a light and a dark variant. `figures.css` shows the one of the theme.
- The times are not measured at build time: they are in `docs/src/assets/measurements.toml`, with the machine, the versions and the date. `docs/performance/scaling.jl` prints one of its tables. A page shows their date with `DocumentationFigures.scaling_note()` and `gradient_note()`.
- `style.css`, `site.css`, `home.css`, `figures.css`, `theme.js` and `page.js` are identical in the docs of all the rcalxrc08 packages: edit them together.
- The logo and favicon live in `etc/` (drawn by `etc/logo.jl`).
