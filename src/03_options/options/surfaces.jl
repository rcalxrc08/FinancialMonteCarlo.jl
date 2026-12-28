# Surfaces: the smiles of several maturities in one ragged layout (#83). The strikes and the flags of every maturity are
# one flat vector each (ArraysOfArrays' VectorOfVectors: `flatview` is every quote, `K[i]` the view of maturity i), so
# that a pricer can work on all the quotes at once; `maturity_of` gives the maturity of each quote.
abstract type AbstractSurface{Option} end
# The offsets of the maturities in the flat vectors, by the public function of ArraysOfArrays (1.5), not by its fields: never modified here.
maturity_offsets(A::VectorOfVectors) = ArraysOfArrays.internal_element_ptr(A)

function validate_abstract_surface(T::AbstractVector, K::VectorOfVectors, isCall::VectorOfVectors)
    check_dimension(length(T) == length(K), "T and K must have one entry per maturity")
    check_dimension(maturity_offsets(K) == maturity_offsets(isCall), "K and isCall must have the same lengths per maturity")
    check_dimension(all(>(0), diff(maturity_offsets(K))), "Every maturity must have at least one strike")
    check_domain(first(T) > 0, first(T), "Maturities must be positive")
    check_domain(all(>(0), diff(T)), T, "Maturities must be strictly increasing")
    check_domain(minimum(flatview(K)) > 0, flatview(K), "Strikes must be positive")
end
ChainRulesCore.@non_differentiable validate_abstract_surface(::Any, ::Any, ::Any)
# The index of the maturity of each quote
maturity_indices(K::VectorOfVectors) = reduce(vcat, [fill(i, length(K[i])) for i in eachindex(K)])
ChainRulesCore.@non_differentiable maturity_indices(::Any)

struct OptionSurface{Option, TT <: AbstractVector, KV <: VectorOfVectors, CV <: VectorOfVectors, IV <: AbstractVector{<:Integer}} <: AbstractSurface{Option}
    T::TT
    K::KV
    isCall::CV
    maturity_of::IV
    function OptionSurface{Option}(T::AbstractVector, K::VectorOfVectors, isCall::VectorOfVectors) where {Option}
        validate_abstract_surface(T, K, isCall)
        return OptionSurface{Option}(T, K, isCall, maturity_indices(K), Val(:unchecked))
    end
    # Internal: no checks, for a surface already validated whose arrays only move (Adapt.adapt_structure, #73)
    OptionSurface{Option}(T::TT, K::KV, isCall::CV, maturity_of::IV, ::Val{:unchecked}) where {Option, TT, KV, CV, IV} = new{Option, TT, KV, CV, IV}(T, K, isCall, maturity_of)
end

OptionSurface{Option}(T::AbstractVector, K::AbstractVector{<:AbstractVector}, isCall::AbstractVector{<:AbstractVector}) where {Option} = OptionSurface{Option}(T, VectorOfVectors(K), VectorOfVectors(isCall))
OptionSurface(smiles::AbstractVector{<:AbstractSmile{Option}}) where {Option} = OptionSurface{Option}(smiles)
OptionSurface{Option}(smiles::AbstractVector{<:AbstractSmile{Option}}) where {Option} = OptionSurface{Option}([smile.T for smile in smiles], [smile.K for smile in smiles], [smile.isCall for smile in smiles])

maturities(surface::AbstractSurface) = surface.T
maturity(surface::AbstractSurface) = last(surface.T)
# The smile of maturity i: views of the flat strikes and flags, validated with the surface
smile(surface::OptionSurface{Option}, i::Integer) where {Option} = OptionSmile{Option}(surface.T[i], surface.K[i], surface.isCall[i], Val(:unchecked))
smiles(surface::AbstractSurface) = [smile(surface, i) for i in eachindex(surface.T)]
Base.length(surface::AbstractSurface) = length(flatview(surface.K))

# The strikes, the flags and the maturity of each quote move to the device of the mode; the maturities and the offsets
# stay on the host: ArraysOfArrays' own adapt_structure moves the offsets too, and every K[i] would read them back from
# the device.
function Adapt.adapt_structure(to, surface::OptionSurface{Option}) where {Option}
    # the inner size that ArraysOfArrays asks for is that of the matrices, empty for vectors
    move(A) = VectorOfArrays(Adapt.adapt(to, flatview(A)), maturity_offsets(A), fill((), length(A)), ArraysOfArrays.no_consistency_checks)
    return OptionSurface{Option}(surface.T, move(surface.K), move(surface.isCall), Adapt.adapt(to, surface.maturity_of), Val(:unchecked))
end
