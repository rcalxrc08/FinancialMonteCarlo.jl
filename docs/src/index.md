```@raw html
<div class="fc-hero fc-hero-wide">
<div class="fc-hero-text">
```

# Price any contract by simulation

```@raw html
<p class="fc-lede">FinancialMonteCarlo.jl prices equity derivatives by Monte Carlo. It has the models that equity desks use, from Black–Scholes to Heston and jumps, and contracts from a forward to an American option. Every model works with every contract, and every price can be differentiated.</p>
<nav class="fc-cta" aria-label="Start here">
<a class="fc-btn fc-btn-primary" href="tutorials/getting_started/">Read the tutorial</a>
<a class="fc-btn" href="https://github.com/rcalxrc08/FinancialMonteCarlo.jl">View the source on GitHub</a>
</nav>
</div>
<div class="fc-pair">
<div class="fc-pair-code">
```

```@example home
using FinancialMonteCarlo

# a model with random volatility, an asset, a rate
model = HestonProcess(0.3, 0.2, 0.0, 1.5, -0.7, 0.04)
und = Underlying(100.0, 0.01)    # spot, dividend yield
rate = ZeroRate(0.02)

# a call of strike 100, lost if the spot falls below 85
option = BarrierOptionDownOut(1.0, 100.0, 85.0)

# the price and its 99% interval, from 50,000 paths
mc = MonteCarloConfiguration(50_000, 250)
price = pricer(model, und, rate, mc, option)
low, high = confinter(model, und, rate, mc, option)

# some paths of the same model: the picture
few = MonteCarloConfiguration(70, 250)
paths = simulate(model, und, rate, few, option.T)
map(x -> round(x; digits = 3), (; price, low, high))
```

```@raw html
</div>
<figure class="fc-pair-figure">
<img src="assets/figures/hero-dark.svg" width="960" height="720" alt="Simulated paths of the spot over one year. Some stop at the barrier of 85 with a dot. Of the others, those that end above 100 are highlighted.">
<img src="assets/figures/hero-light.svg" width="960" height="720" alt="Simulated paths of the spot over one year. Some stop at the barrier of 85 with a dot. Of the others, those that end above 100 are highlighted.">
<figcaption>Each line is a possible year of the asset. The price is the average of what the contract pays on all of them, discounted to today. <span class="fc-key"><i class="fc-dot is-down"></i>the call pays</span> <span class="fc-key"><i class="fc-dot is-up"></i>the barrier is hit and the call is lost</span> <span class="fc-key">grey: the spot ends below the strike</span></figcaption>
</figure>
</div>
</div>
```

The code on this page runs each time the site is built, and the picture shows its result.

## Install

You need Julia 1.10 or later. Type `]` in the Julia prompt, then:

```julia-repl
pkg> add FinancialMonteCarlo
```

## What it does

### Any model with any contract

`pricer` takes a model, an asset, a rate, a method and a contract. To change one, change its argument. Here are four contracts in three models. The four prices of a model come from the same paths:

```@example home
contracts = [
    AsianFixedStrikeOption(1.0, 100.0),
    DoubleBarrierOption(1.0, 100.0, 80.0, 130.0),
    AmericanOption(1.0, 100.0, false),                    # a put
    BinaryEuropeanOption(1.0, 100.0),                     # pays 1
]
models = (
    Heston = model,
    Kou = KouProcess(0.2, 1.0, 0.4, 10.0, 8.0),
    NIG = NormalInverseGaussianProcess(0.2, -0.1, 0.2),
)
map(m -> round.(pricer(m, und, rate, mc, contracts); digits = 2), models)
```

[Choose a model](manual/models.md) and [Choose a payoff](manual/payoffs.md) list them all.

### Derivatives from one simulation

Put a dual number in any input and the derivative comes out next to the price. This is the vega of an Asian option, next to the one from two more simulations with the volatility moved:

```@example home
using DualNumbers
asian = AsianFixedStrikeOption(1.0, 100.0)
price_at(σ) = pricer(BlackScholesProcess(σ), und, rate, mc, asian)
h = 1e-4
(dual = price_at(dual(0.2, 1.0)).epsilon,
    bump = (price_at(0.2 + h) - price_at(0.2 - h)) / 2h)
```

For many inputs, ForwardDiff, Enzyme and Mooncake give the whole gradient. [Differentiate a price](manual/autodiff.md) helps you choose, and says when such a derivative is wrong.

### Your own contract in a few lines

A new contract is a type and the amount it pays. The package does the rest: the paths, the discount, the error, the derivatives. This is a call that pays at most `cap`:

```@example home
struct CappedCall{N <: Number} <: FinancialMonteCarlo.EuropeanPayoff{N}
    T::N
    K::N
    cap::N
end
function FinancialMonteCarlo.payout(S::Number, p::CappedCall)
    return clamp(S - p.K, zero(S), p.cap)
end
capped = CappedCall(1.0, 100.0, 10.0)
spread = EuropeanOption(1.0, 100.0) - EuropeanOption(1.0, 110.0)
pricer(model, und, rate, mc, capped), pricer(model, und, rate, mc, spread)
```

The second price is that of the same contract made of two calls, and the two agree. [Extend the package](extending.md) does the same for a model.

## Is it for you?

It is, if your contract has no formula:

- it depends on the path, like a barrier or an Asian option
- it can be exercised early
- it is a book of contracts on several assets
- it is written on a model of your own, for example a stochastic differential equation

For a European option another method is faster and has no simulation error. [FinancialFFT.jl](https://rcalxrc08.github.io/FinancialFFT.jl/) has Fourier methods and [FinancialClosedForms.jl](https://rcalxrc08.github.io/FinancialClosedForms.jl/) has formulas. They take the same call of `pricer`.

Three limits change results:

- The derivative of a simulated price is wrong for a barrier or a binary option. [VibratoMonteCarlo.jl](https://rcalxrc08.github.io/VibratoMonteCarlo.jl/) is made for the European ones
- The Heston model needs many time steps when its volatility moves a lot. [Its card](manual/models.md#Heston) says when
- All the contracts are in one currency

## Where to go next

- New to the package: the tutorial [Price an option by simulation](tutorials/getting_started.md)
- With a contract in mind: [Choose a payoff](manual/payoffs.md)
- To fit a model to market quotes: [FinancialCalibrator.jl](https://rcalxrc08.github.io/FinancialCalibrator.jl/)
- To know why it works: [Models and martingales](theory/pricing.md) and the pages after it
