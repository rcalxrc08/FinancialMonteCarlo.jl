# The benchmark suite: `SUITE`, a BenchmarkTools group of groups, each benchmark one call of a metric. AirspeedVelocity.jl
# compares it with master on every pull request (Benchmark.yml).
using BenchmarkTools, FinancialMonteCarlo, ForwardDiff, Zygote
const FMC = FinancialMonteCarlo
# one second per benchmark, set before the suite is built: each benchmark copies the parameters when it is created
BenchmarkTools.DEFAULT_PARAMETERS.seconds = 1.0

const SUITE = BenchmarkGroup()

# Market data and simulation settings
const S0, K, r, T, d, D, σ = 100.0, 100.0, 0.02, 1.0, 0.01, 90.0, 0.2
const Nsim, Nstep = 10_000, 50
const underlying = Underlying(S0, d)
const zero_rate = ZeroRate(r)
const mc = MonteCarloConfiguration(Nsim, Nstep)
const european = EuropeanOption(T, K)

const models = (BlackScholes = BlackScholesProcess(σ), Heston = HestonProcess(σ, 0.2, 1.5, 0.04, -0.7, 0.04), Kou = KouProcess(σ, 3.0, 0.5, 25.0, 30.0), Merton = MertonProcess(σ, 3.0, -0.05, 0.1), VarianceGamma = VarianceGammaProcess(σ, -0.1, 0.2), NIG = NormalInverseGaussianProcess(σ, -0.1, 0.2), LogNormalMixture = LogNormalMixture((0.2, 0.3), (0.4,)), Bachelier = BachelierProcess(20.0), ShiftedBlackScholes = ShiftedProcess(BlackScholesProcess(σ), 0.3))

# Every model on a European option
SUITE["models"] = BenchmarkGroup()
for (name, model) in pairs(models)
    SUITE["models"][string(name)] = @benchmarkable pricer($model, $underlying, $zero_rate, $mc, $european)
end

# The samplings and the execution modes, on the Black-Scholes and Kou models
SUITE["methods"] = BenchmarkGroup()
const methods = (standard = mc, antithetic = MonteCarloConfiguration(Nsim, Nstep; sampling = FMC.AntitheticMC()), sobol = MonteCarloConfiguration(Nsim, Nstep; sampling = FMC.SobolMC()), threads = MonteCarloConfiguration(Nsim, Nstep; mode = FMC.MultiThreading(Threads.nthreads())))
for name in (:BlackScholes, :Kou), (method_name, method) in pairs(methods)
    SUITE["methods"]["$name $method_name"] = @benchmarkable pricer($(models[name]), $underlying, $zero_rate, $method, $european)
end

# Every family of payoffs on the Black-Scholes model
SUITE["payoffs"] = BenchmarkGroup()
const payoffs = (Forward = Forward(T), European = european, BinaryEuropean = BinaryEuropeanOption(T, K), American = AmericanOption(T, K, false), Bermudan = BermudanOption(collect(0.25:0.25:1.0), K, false), BarrierDownOut = BarrierOptionDownOut(T, K, D), DoubleBarrier = DoubleBarrierOption(T, K, D, 120.0), AsianFixedStrike = AsianFixedStrikeOption(T, K), AsianFloatingStrike = AsianFloatingStrikeOption(T))
for (name, payoff_) in pairs(payoffs)
    SUITE["payoffs"][string(name)] = @benchmarkable pricer($(models.BlackScholes), $underlying, $zero_rate, $mc, $payoff_)
end
const strikes = collect(80.0:5.0:120.0)
const smile = FMC.EuropeanOptionSmile(T, strikes, fill(true, length(strikes)))
SUITE["payoffs"]["Smile of 9 strikes"] = @benchmarkable pricer($(models.BlackScholes), $underlying, $zero_rate, $mc, $smile)
const position = EuropeanOption(T, 90.0) - 2 * EuropeanOption(T, K) + EuropeanOption(T, 110.0)
SUITE["payoffs"]["Butterfly position"] = @benchmarkable pricer($(models.BlackScholes), $underlying, $zero_rate, $mc, $position)

# Rate curves, a basket on a Gaussian copula and on correlated Black-Scholes, and a portfolio
SUITE["markets"] = BenchmarkGroup()
const curve_rate = ZeroRate(FinancialMonteCarlo.Curve(collect(range(0.01, 0.03; length = 12)), T))
SUITE["markets"]["BlackScholes on a rate curve"] = @benchmarkable pricer($(models.BlackScholes), $underlying, $curve_rate, $mc, $european)
const copula = GaussianCopulaNVariateProcess(models.BlackScholes, models.Kou, 0.4)
const basket = EuropeanOptionND(T, K)
SUITE["markets"]["Basket on a copula"] = @benchmarkable pricer($copula, $((underlying, underlying)), $zero_rate, $mc, $basket)
const correlated = MultivariateBlackScholesProcess(models.BlackScholes, models.BlackScholes, 0.4)
SUITE["markets"]["Basket on correlated Black-Scholes"] = @benchmarkable pricer($correlated, $((underlying, underlying)), $zero_rate, $mc, $basket)
const market = ("A" → (models.BlackScholes, underlying)) + ("B" → (models.Heston, underlying)) + (("C", "D") → (GaussianCopulaNVariateProcess(models.BlackScholes, models.Kou, 0.4), (underlying, underlying)))
const portfolio = ("A" → european) + ("B" → AmericanOption(T, K, false)) + (("C", "D") → basket)
SUITE["markets"]["Portfolio on four underlyings"] = @benchmarkable pricer($market, $zero_rate, $mc, $portfolio)

# Statistics and sensitivities: bump and reprice, and forward mode AD
SUITE["greeks"] = BenchmarkGroup()
SUITE["greeks"]["variance"] = @benchmarkable variance($(models.BlackScholes), $underlying, $zero_rate, $mc, $european)
SUITE["greeks"]["confinter"] = @benchmarkable confinter($(models.BlackScholes), $underlying, $zero_rate, $mc, $european)
SUITE["greeks"]["delta"] = @benchmarkable delta($(models.BlackScholes), $underlying, $zero_rate, $mc, $european, 1e-4)
SUITE["greeks"]["rho"] = @benchmarkable rho($(models.BlackScholes), $underlying, $zero_rate, $mc, $european, 1e-4)
bs_price(x) = pricer(BlackScholesProcess(x[1]), Underlying(x[2], d), ZeroRate(x[3]), mc, european)
SUITE["greeks"]["ForwardDiff BlackScholes (σ, S0, r)"] = @benchmarkable ForwardDiff.gradient(bs_price, $([σ, S0, r]))
kou_price(x) = pricer(KouProcess(x[1], x[2], 0.5, 25.0, 30.0), underlying, zero_rate, mc, european)
SUITE["greeks"]["ForwardDiff Kou (σ, λ)"] = @benchmarkable ForwardDiff.gradient(kou_price, $([σ, 3.0]))
am_price(x) = pricer(BlackScholesProcess(x[1]), Underlying(x[2], d), zero_rate, mc, AmericanOption(T, K, false))
SUITE["greeks"]["ForwardDiff American (σ, S0)"] = @benchmarkable ForwardDiff.gradient(am_price, $([σ, S0]))

# Models and options built inside the differentiated function, as FinancialCalibrator does at every iteration, and the payouts: the
# constructors must cost Zygote nothing but the numbers (#85)
SUITE["constructors"] = BenchmarkGroup()
heston_and_option(x) = (m = HestonProcess(x[1], x[2], x[3], x[4], x[5], x[6]); o = EuropeanOption(x[7], 100.0); m.σ * m.σ₀ + m.κ * m.θ + m.ρ * m.λ + o.T)
kou(x) = (m = KouProcess(x[1], x[2], x[3], x[4], x[5]); m.σ + m.λ * m.p + m.λ₊ * m.λ₋)
mixture(x) = (m = FMC.set_parameters!(LogNormalMixture((0.2, 0.25, 0.3), (0.3, 0.3)), x); sum(m.η) + sum(m.λ))
payouts(x) = sum(FMC.payout_untyped.(x, Ref(european)))
for (name, f, x) in (("Heston and option", heston_and_option, [0.2, 0.2, 0.0, 1.5, -0.7, 0.04, 1.0]), ("Kou", kou, [0.2, 3.0, 0.4, 10.0, 5.0]), ("LogNormalMixture set_parameters!", mixture, [0.2, 0.25, 0.3, 0.3, 0.3]), ("1000 payouts", payouts, collect(range(0.5, 1.5; length = 1000))))
    SUITE["constructors"]["$name, Zygote"] = @benchmarkable Zygote.gradient($f, $x)
    length(x) < 10 && (SUITE["constructors"]["$name, ForwardDiff"] = @benchmarkable ForwardDiff.gradient($f, $x))
end
