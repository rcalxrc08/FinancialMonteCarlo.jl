# The benchmark suite: `SUITE`, a BenchmarkTools group of groups, each benchmark one call of a metric. AirspeedVelocity.jl
# compares it with master on every pull request (Benchmark.yml). A row for each path of the package: how a row is chosen is in benchmark/CONTEXT.md.
using BenchmarkTools, FinancialMonteCarlo, ForwardDiff, Zygote, Mooncake, Enzyme
const FMC = FinancialMonteCarlo
# one second per benchmark, set before the suite is built: each benchmark copies the parameters when it is created
BenchmarkTools.DEFAULT_PARAMETERS.seconds = 1.0

const SUITE = BenchmarkGroup()

# Market data and simulation settings. In F, the type of every number: the paths have it too
const S0, K, r, T, d, D, σ = 100.0, 100.0, 0.02, 1.0, 0.01, 90.0, 0.2
const Nsim, Nstep = 10_000, 50
const underlying = Underlying(S0, d)
const zero_rate = ZeroRate(r)
const mc = MonteCarloConfiguration(Nsim, Nstep)
const european = EuropeanOption(T, K)

const MODELS = (BlackScholes = F -> BlackScholesProcess(F(σ)), Heston = F -> HestonProcess(F(σ), F(0.2), F(1.5), F(0.04), F(-0.7), F(0.04)), Kou = F -> KouProcess(F(σ), F(3.0), F(0.5), F(25.0), F(30.0)), Merton = F -> MertonProcess(F(σ), F(3.0), F(-0.05), F(0.1)), VarianceGamma = F -> VarianceGammaProcess(F(σ), F(-0.1), F(0.2)), NIG = F -> NormalInverseGaussianProcess(F(σ), F(-0.1), F(0.2)), LogNormalMixture = F -> LogNormalMixture(F.((0.2, 0.3)), (F(0.4),)), Bachelier = F -> BachelierProcess(F(20.0)))
const black_scholes, heston, kou = MODELS.BlackScholes(Float64), MODELS.Heston(Float64), MODELS.Kou(Float64)

# Every simulation on a European option, in both types. The mixture and Bachelier share their draws and their loops with Black-Scholes: Float64 only
for (name, model_of) in pairs(MODELS), F in (Float64, Float32)
    F == Float32 && name in (:LogNormalMixture, :Bachelier) && continue
    SUITE["models"]["$name, $F"] = @benchmarkable pricer($(model_of(F)), $(Underlying(F(S0), F(d))), $(ZeroRate(F(r))), $mc, $(EuropeanOption(F(T), F(K))))
end

# The samplings and the threads, on a model without jumps and on one with them; the standard sampling is in "models"
const METHODS = (antithetic = MonteCarloConfiguration(Nsim, Nstep; sampling = FMC.AntitheticMC()), sobol = MonteCarloConfiguration(Nsim, Nstep; sampling = FMC.SobolMC()), threads = MonteCarloConfiguration(Nsim, Nstep; mode = FMC.MultiThreading(Threads.nthreads())))
for (name, model) in ("BlackScholes" => black_scholes, "Kou" => kou), (method_name, method) in pairs(METHODS)
    SUITE["methods"]["$name $method_name"] = @benchmarkable pricer($model, $underlying, $zero_rate, $method, $european)
end

# The payoffs that read more than the last date, and many strikes on the same paths
const strikes = collect(80.0:5.0:120.0)
const calls = fill(true, length(strikes))
const american = AmericanOption(T, K, false)
SUITE["payoffs"]["American"] = @benchmarkable pricer($black_scholes, $underlying, $zero_rate, $mc, $american)
SUITE["payoffs"]["American, Heston"] = @benchmarkable pricer($heston, $underlying, $zero_rate, $mc, $american)
SUITE["payoffs"]["BarrierDownOut"] = @benchmarkable pricer($black_scholes, $underlying, $zero_rate, $mc, $(BarrierOptionDownOut(T, K, D)))
SUITE["payoffs"]["AsianFixedStrike"] = @benchmarkable pricer($black_scholes, $underlying, $zero_rate, $mc, $(AsianFixedStrikeOption(T, K)))
SUITE["payoffs"]["Smile of 9 strikes"] = @benchmarkable pricer($black_scholes, $underlying, $zero_rate, $mc, $(FMC.EuropeanOptionSmile(T, strikes, calls)))

# Rate curves, a basket on correlated Black-Scholes, and a portfolio
# the names before 0.13, for a comparison with an older version
const curve_type = isdefined(FMC, :RateCurve) ? FMC.RateCurve : FMC.Curve
const rebuild = isdefined(FMC, :with_parameters) ? FMC.with_parameters : FMC.set_parameters!
const curve_rate = ZeroRate(curve_type(collect(range(0.01, 0.03; length = 12)), T))
SUITE["markets"]["BlackScholes on a rate curve"] = @benchmarkable pricer($black_scholes, $underlying, $curve_rate, $mc, $european)
const basket = EuropeanOptionND(T, K)
const correlated = MultivariateBlackScholesProcess(black_scholes, black_scholes, 0.4)
SUITE["markets"]["Basket on correlated Black-Scholes"] = @benchmarkable pricer($correlated, $((underlying, underlying)), $zero_rate, $mc, $basket)
const market = ("A" → (black_scholes, underlying)) + ("B" → (heston, underlying)) + (("C", "D") → (correlated, (underlying, underlying)))
const portfolio = ("A" → european) + ("B" → american) + (("C", "D") → basket)
SUITE["markets"]["Portfolio on four underlyings"] = @benchmarkable pricer($market, $zero_rate, $mc, $portfolio)

# What a calibration by simulation does at each iteration: new parameters on a plan, under the same surface
if isdefined(FMC, :PricingPlan)
    surface = FMC.EuropeanOptionSurface([0.25, 0.5, 1.0], [strikes, strikes, strikes], [calls, calls, calls])
    plan = init(mc, black_scholes, underlying, zero_rate)
    surface_price(x) = sum(solve(with_model(plan, BlackScholesProcess(x[1])), surface))
    SUITE["plans"]["Surface of 3 maturities"] = @benchmarkable $surface_price($([σ]))
    SUITE["plans"]["Surface of 3 maturities, ForwardDiff"] = @benchmarkable ForwardDiff.gradient($surface_price, $([σ]))
end

# The sensitivities, in every parameter and the spot: two simulations (delta), forward mode on each kind of model and of payoff, the reverse modes on the
# model with the most parameters
const mc_gradient = MonteCarloConfiguration(2_000, Nstep)
SUITE["greeks"]["confinter"] = @benchmarkable confinter($black_scholes, $underlying, $zero_rate, $mc, $european)
SUITE["greeks"]["delta"] = @benchmarkable delta($black_scholes, $underlying, $zero_rate, $mc, $european, 1e-4)
bs_price(x) = pricer(BlackScholesProcess(x[1]), Underlying(x[2], d), ZeroRate(x[3]), mc_gradient, european)
kou_price(x) = pricer(KouProcess(x[1], x[2], x[3], x[4], x[5]), Underlying(x[6], d), zero_rate, mc_gradient, european)
heston_price(x) = pricer(HestonProcess(x[1], x[2], x[3], x[4], x[5], x[6]), Underlying(x[7], d), zero_rate, mc_gradient, european)
american_price(x) = pricer(BlackScholesProcess(x[1]), Underlying(x[2], d), zero_rate, mc_gradient, american)
const x_heston = [σ, 0.2, 1.5, 0.04, -0.7, 0.04, S0]
SUITE["greeks"]["ForwardDiff BlackScholes"] = @benchmarkable ForwardDiff.gradient(bs_price, $([σ, S0, r]))
SUITE["greeks"]["ForwardDiff BlackScholes, Float32"] = @benchmarkable ForwardDiff.gradient($(x -> pricer(BlackScholesProcess(x[1]), Underlying(x[2], 0.01f0), ZeroRate(x[3]), mc_gradient, EuropeanOption(1.0f0, 100.0f0))), $(Float32.([σ, S0, r])))
SUITE["greeks"]["ForwardDiff Kou"] = @benchmarkable ForwardDiff.gradient(kou_price, $([σ, 3.0, 0.5, 25.0, 30.0, S0]))
SUITE["greeks"]["ForwardDiff Heston"] = @benchmarkable ForwardDiff.gradient(heston_price, $x_heston)
SUITE["greeks"]["ForwardDiff American"] = @benchmarkable ForwardDiff.gradient(american_price, $([σ, S0]))
SUITE["greeks"]["Mooncake Heston"] = @benchmarkable Mooncake.value_and_gradient!!($(Mooncake.prepare_gradient_cache(heston_price, x_heston)), heston_price, $x_heston)
SUITE["greeks"]["Enzyme Heston, reverse"] = @benchmarkable Enzyme.gradient(Enzyme.Reverse, Enzyme.Const(heston_price), $x_heston)

# Models built inside the differentiated function, as FinancialCalibrator does at every iteration, and the payouts: the
# constructors must cost Zygote nothing but the numbers (#85)
heston_and_option(x) = (m = HestonProcess(x[1], x[2], x[3], x[4], x[5], x[6]); o = EuropeanOption(x[7], 100.0); m.σ * m.σ₀ + m.κ * m.θ + m.ρ * m.λ + o.T)
mixture(x) = (m = rebuild(LogNormalMixture((0.2, 0.25, 0.3), (0.3, 0.3)), x); sum(m.η) + sum(m.λ))
payouts(x) = sum(FMC.payout_untyped.(x, Ref(european)))
SUITE["constructors"]["Heston and option, Zygote"] = @benchmarkable Zygote.gradient($heston_and_option, $([0.2, 0.2, 0.0, 1.5, -0.7, 0.04, 1.0]))
SUITE["constructors"]["LogNormalMixture with_parameters, Zygote"] = @benchmarkable Zygote.gradient($mixture, $([0.2, 0.25, 0.3, 0.3, 0.3]))
SUITE["constructors"]["1000 payouts, Zygote"] = @benchmarkable Zygote.gradient($payouts, $(collect(range(0.5, 1.5; length = 1000))))
