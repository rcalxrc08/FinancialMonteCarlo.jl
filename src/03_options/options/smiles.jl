const EuropeanOptionSmile = OptionSmile{EuropeanOption}
const BinaryEuropeanOptionSmile = OptionSmile{BinaryEuropeanOption}

@doc """
    EuropeanOptionSmile(T, K::Vector, isCall::Vector{Bool})

Set of [`EuropeanOption`](@ref)s with the same maturity `T` and strikes `K`, each a call or a put
according to `isCall`. They are priced together on the same paths: [`pricer`](@ref), [`variance`](@ref),
[`confinter`](@ref), [`delta`](@ref) and [`rho`](@ref) return one value per strike. In `CudaMode` the
strikes are computed in one kernel and the results are a `CuArray`, except for the tuples of [`confinter`](@ref).
""" EuropeanOptionSmile

@doc """
    BinaryEuropeanOptionSmile(T, K::Vector, isCall::Vector{Bool})

Set of [`BinaryEuropeanOption`](@ref)s with the same maturity `T` and strikes `K`, each a call or a
put according to `isCall`. They are priced together on the same paths: [`pricer`](@ref), [`variance`](@ref),
[`confinter`](@ref), [`delta`](@ref) and [`rho`](@ref) return one value per strike. In `CudaMode` the
strikes are computed in one kernel and the results are a `CuArray`, except for the tuples of [`confinter`](@ref).
""" BinaryEuropeanOptionSmile

const EuropeanOptionSurface = OptionSurface{EuropeanOption}
const BinaryEuropeanOptionSurface = OptionSurface{BinaryEuropeanOption}

@doc """
    EuropeanOptionSurface(T::Vector, K::Vector{<:Vector}, isCall::Vector{<:Vector{Bool}})
    EuropeanOptionSurface(smiles::Vector{<:EuropeanOptionSmile})

The [`EuropeanOptionSmile`](@ref)s of several maturities `T` (positive, strictly increasing): `K[i]` and `isCall[i]`
are the strikes and the flags of maturity `T[i]`. The strikes of every maturity are stored as one flat vector
(`ArraysOfArrays.flatview(surface.K)`). [`pricer`](@ref), [`variance`](@ref), [`confinter`](@ref), [`delta`](@ref)
and [`rho`](@ref) return one value per quote, maturity by maturity, as the smiles one after the other; a pricing
method can specialize them to price every quote at once. `FinancialMonteCarlo.smiles(surface)` gives the smiles.
""" EuropeanOptionSurface

@doc """
    BinaryEuropeanOptionSurface(T::Vector, K::Vector{<:Vector}, isCall::Vector{<:Vector{Bool}})
    BinaryEuropeanOptionSurface(smiles::Vector{<:BinaryEuropeanOptionSmile})

The [`BinaryEuropeanOptionSmile`](@ref)s of several maturities, as [`EuropeanOptionSurface`](@ref).
""" BinaryEuropeanOptionSurface

export EuropeanOptionSmile, BinaryEuropeanOptionSmile, EuropeanOptionSurface, BinaryEuropeanOptionSurface
