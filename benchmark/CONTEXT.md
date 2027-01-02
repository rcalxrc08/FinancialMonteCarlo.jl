# Benchmarks

The suite that AirspeedVelocity.jl compares on every pull request (D-026).

## Inputs

| Load | Why |
|:--|:--|
| `benchmarks.jl` | `SUITE`: every model in both types (`models`), the samplings and threads (`methods`), `payoffs`, `markets`, `plans` (a surface at new parameters, what a calibration does), `greeks` (ForwardDiff, Mooncake, Enzyme; 10 000 paths × 50 steps, 2 000 for a gradient) and `constructors` (Zygote, #85) |
| `Project.toml` | its environment |
| `references/performance.md` | measured facts, how to compare |

## Process

- **A row has a reason** (D-039): it measures a path of the package that no other row measures, or a use in a package that depends on this one. At most some MB a call where it can be, or
  the garbage collector decides the time. A new row replaces one that always moved with another: `bench_history.py` of the kaimon-workflow tools reads the comments of the past pull requests.
- **On a pull request** (`.github/workflows/Benchmark.yml`, the same file in every package of the author) AirspeedVelocity runs the suite of the branch
  on master and on the branch, one process each, and keeps one comment. The ratio is master over the branch: above one, the branch is faster. Against any other version, by hand:
  `gh workflow run Benchmark.yml --ref <branch> -f base=v0.12.2`, tables in the summary of the job.
- **A ratio beyond 20%** is measured again before it is believed: a version is one process on a shared runner, and processes differ by up to a third on
  the same code (rcalxrc08/FinancialFFT.jl#162). A wide ± is noise by itself (2.01 ± 2.7 on the same code, FinancialClosedForms.jl#13). Locally `ab_bench.py` of the kaimon-workflow tools runs the same suite, or a part of it, on
  two versions in alternating fresh processes.
- On a breaking release keep the previous version in the package's own `[compat]` of `Project.toml` here: AirspeedVelocity installs both versions in it.

## Outputs

The comment of the pull request; numbers in the commit message of a change to a hot path.
