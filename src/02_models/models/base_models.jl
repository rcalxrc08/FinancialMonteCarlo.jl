# The following contains just abstract types regarding models and "virtual" method

#The most basic type, needed in order to support StochasticDiffEq.jl (MonteCarloDiffEqModel)
abstract type BaseProcess{T <: Number} end

# There will inherit from this type just processes, i.e. models that know what is a zeroCurve and a divided
abstract type AbstractMonteCarloProcess{T <: Number} <: BaseProcess{T} end

# Just engines will inherit from this, Brownian Motion et al.
abstract type AbstractMonteCarloEngine{T <: Number} <: BaseProcess{T} end

# Abstract type representing scalar montecarlo processes
abstract type ScalarMonteCarloProcess{T <: Number} <: AbstractMonteCarloProcess{T} end

# Abstract type representing multi dimensional montecarlo processes
abstract type VectorialMonteCarloProcess{T <: Number} <: AbstractMonteCarloProcess{T} end

# Abstract type representing N dimensional montecarlo processes (??)
abstract type NDimensionalMonteCarloProcess{T <: Number} <: VectorialMonteCarloProcess{T} end

# The number of components of a multivariate model: its underlyings, its names in a market data set and the matrices of
# its paths. A model that does not hold the models of its components has a method of its own.
component_count(model::VectorialMonteCarloProcess) = length(model.models)

"""
    FinancialMonteCarlo.LevyProcess{T}

Supertype of the single name models whose log price, without the drift of the curves, is a Lévy process: the increments
over disjoint steps are independent, and their law depends only on the length of the step. The built-in ones are
[`BlackScholesProcess`](@ref), the `FiniteActivityProcess`es ([`KouProcess`](@ref), [`MertonProcess`](@ref)) and the
`InfiniteActivityProcess`es ([`VarianceGammaProcess`](@ref), [`NormalInverseGaussianProcess`](@ref)).

A subtype promises this, and other packages rely on it: the characteristic exponent at the maturity `T` is `T` times the one
at 1. A model with a stochastic or local volatility does not keep the promise: it is a subtype of `ScalarMonteCarloProcess`, or of
`ItoProcess` with continuous paths, as [`HestonProcess`](@ref) and [`LogNormalMixture`](@ref).
"""
abstract type LevyProcess{T <: Number} <: ScalarMonteCarloProcess{T} end

# The Lévy processes with jumps, a finite number of them in a step (compound Poisson) or not
abstract type FiniteActivityProcess{T <: Number} <: LevyProcess{T} end
abstract type InfiniteActivityProcess{T <: Number} <: LevyProcess{T} end

# The models with continuous paths that are not a LevyProcess (Bachelier, Heston, the mixture). Black-Scholes is an Itô
# process too, but a type has one supertype, and LevyProcess says more.
abstract type ItoProcess{T <: Number} <: ScalarMonteCarloProcess{T} end

"""
    FinancialMonteCarlo.scales_with_forward(model)

Whether the price is the forward times a factor that does not depend on the market: ``S_t = F_t M_t``, with
``F_t = S_0 e^{\\int_0^t (r_s - d_s)\\,ds}`` and a law of ``M`` given by the parameters of the model only. A European price is then ``S_0
e^{-\\int_0^T d}`` times a function of the parameters, of ``K / F_T`` and of the maturity, so a price computed on one market gives those on every other.

`true` for a [`FinancialMonteCarlo.LevyProcess`](@ref), and `false` by default for any other model: a new model for which it holds needs a
method. [`ShiftedProcess`](@ref) answers as the model it holds. `false` for [`BachelierProcess`](@ref), whose volatility is in units of the price.
"""
scales_with_forward(::BaseProcess) = false
scales_with_forward(::LevyProcess) = true

"""
    simulate(mcProcess, underlying, zeroCurve, mcConfig, T)

Simulate the paths of `underlying` (an [`Underlying`](@ref), a tuple of them for a multivariate model, one per
component) under `mcProcess` from time 0 to `T`, under the risk neutral measure given by `zeroCurve`.

Returns an `Nsim × (Nstep + 1)` matrix whose `i`-th row is the `i`-th path on the uniform time grid
`0:T/Nstep:T` (the first column is the spot). For multivariate processes, a vector with one such
matrix per component. The element type is inferred from the inputs, so it can be a dual number.

New models implement the in-place `simulate!(S, mcProcess, underlying, zeroCurve, mcConfig, T)`.
"""
function simulate(mcProcess::AbstractMonteCarloProcess, und::AbstractUnderlying, zeroCurve::AbstractZeroRateCurve, mcBaseData::AbstractMonteCarloConfiguration, T::Number)
    S = get_matrix_type(mcBaseData, mcProcess, price_type(mcProcess, und, zeroCurve, T))
    simulate!(S, mcProcess, und, zeroCurve, mcBaseData, T)
    return S
end

function simulate(mcProcess::VectorialMonteCarloProcess, unds::UnderlyingTuple, zeroCurve::AbstractZeroRateCurve, mcBaseData::AbstractMonteCarloConfiguration, T::Number)
    check_underlyings(mcProcess, unds)
    matrix_type = get_matrix_type(mcBaseData, mcProcess, price_type(mcProcess, unds, zeroCurve, T))
    S = matrix_type(undef, component_count(mcProcess))
    for i in eachindex(S)
        S[i] = eltype(S)(undef, mcBaseData.Nsim, mcBaseData.Nstep + 1)
    end
    simulate!(S, mcProcess, unds, zeroCurve, mcBaseData, T)
    return S
end

# One underlying per component of a multivariate model
check_underlyings(mcProcess::VectorialMonteCarloProcess, unds) = check_dimension(length(unds) == component_count(mcProcess), "one underlying per component of the model: $(component_count(mcProcess)) components, $(length(unds)) underlyings")
ChainRulesCore.@non_differentiable check_underlyings(::Any, ::Any)

"""
    simulate(engine, mcConfig, T)

Simulate the paths of an engine (e.g. [`BrownianMotion`](@ref)), which needs no zero rate curve,
from time 0 to `T`. Returns an `Nsim × (Nstep + 1)` matrix, one path per row.
"""
function simulate(mcProcess::AbstractMonteCarloEngine, mcBaseData::AbstractMonteCarloConfiguration, T::Number)
    S = get_matrix_type(mcBaseData, mcProcess, price_type(mcProcess, T))
    simulate!(S, mcProcess, mcBaseData, T)
    return S
end
