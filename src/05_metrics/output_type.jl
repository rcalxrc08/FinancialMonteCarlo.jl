# The number type of the paths and of the prices: the type of the sum of zeros of the number types of the inputs, so that
# dual numbers, Float32 and the other number types of automatic differentiation propagate. It is computed from types only:
# no array is traversed (the strikes of a smile on the GPU included) and nothing is recorded on the tape of ReverseDiff.

"""
    price_type(inputs...)

Number type of the paths and the prices computed from `inputs` (models, curves, payoffs, smiles, methods, numbers,
arrays of them): the type of `zero(T1) + zero(T2) + …` over the number types `Ti` of their parameters, so a dual number
or `Float32` in any input reaches the result. Allocate with it, never with `Float64`.

A model, an engine, an underlying, a rate and a curve need nothing: their number type is read from the types of their
fields. A field that is neither a number, nor an array or a tuple of numbers, nor a distribution, nor one of these types
needs a method of `FinancialMonteCarlo.number_type` on its type, e.g. `FinancialMonteCarlo.number_type(::Type{MyTable}) = Float64`
(`Int8` for a field that must not count); without it the call is a `MethodError`. A payoff carries its number type, `AbstractPayoff{T}`.
"""
price_type(inputs...) = foldl(promote_number, map(number_type, inputs); init = Int8)
ChainRulesCore.@non_differentiable price_type(::Any...)

# Int8 is the neutral element: zero(Int8) + zero(T) is a T for every number type of interest
promote_number(::Type{A}, ::Type{B}) where {A <: Number, B <: Number} = typeof(zero(A) + zero(B))

# What has its number type in the types of its fields
const NumberTypeFromFields = Union{Tuple, BaseProcess, AbstractMonteCarloEngine, AbstractUnderlying, AbstractZeroRateCurve, AbstractCurve}

# The types at the end of the fields of T, in their order. A MonteCarloDiffEqModel is one of them: it has a number type of its own.
leaf_types(::Type{T}) where {T} = T <: NumberTypeFromFields && !(T <: MonteCarloDiffEqModel) ? mapreduce(leaf_types, (x, y) -> (x..., y...), fieldtypes(T); init = ()) : (T,)
# The number type of a type: that of the fields, promoted in their order. Generated, so that the whole tree of the fields is
# written out in one body, with calls for the leaves only. A body that calls number_type on a field with fields is a
# recursion, which inference gives up on for a wrapper of a mixture (a model in a model, a tuple in it). The zeros of promote_number
# stay in the generated code and are not run by the generator: a number type of Reactant has none before it is traced.
@generated number_type(::Type{T}) where {T <: NumberTypeFromFields} = foldl((A, t) -> :(promote_number($A, number_type($t))), leaf_types(T); init = Int8)
# The leaves. A type that is not here and is not a NumberTypeFromFields has no method on purpose: a silent default would lose
# the derivatives of a field.
number_type(::Type{T}) where {T <: Number} = T
number_type(::Type{<:AbstractArray{T}}) where {T <: Number} = T
# the law of a subordinator: its draws have their own type (subordinator_type)
number_type(::Type{<:Distribution}) = Int8
# The paths come from the solver of StochasticDiffEq, in Float64 whatever the underlying
number_type(::Type{<:MonteCarloDiffEqModel}) = Float64

# The number type of one input
number_type(::T) where {T <: Union{Number, ModelOrEngine, AbstractUnderlying, AbstractZeroRateCurve, AbstractCurve}} = number_type(T)
number_type(::AbstractArray{T}) where {T <: Number} = T
# An array of payoffs of one number type, without looking at them
number_type(::AbstractArray{<:AbstractPayoff{num}}) where {num <: Number} = num
number_type(::AbstractArray{Spot}) = Int8
# An array of models or of payoffs of different number types, a Position or a Portfolio: the types of what they hold,
# weights included
number_type(x::Union{AbstractArray, Tuple, AbstractDict}) = foldl(promote_number, (number_type(y) for y in x); init = Int8)
number_type(x::Pair) = price_type(x.first, x.second)

# A method holds no prices: Nsim, Nstep and the seeds do not change their type
number_type(::AbstractMethod) = Int8

number_type(::AbstractPayoff{num}) where {num <: Number} = num
# Spot has no parameters: its Float16 must not lower the type of the others
number_type(::Spot) = Int8
number_type(smile::AbstractSmile) = price_type(smile.T, smile.K)

##Vectorization "utils"
Base.broadcastable(x::Union{ModelOrEngine, AbstractUnderlying, AbstractZeroRateCurve, AbstractPayoff, AbstractSmile, AbstractMonteCarloConfiguration}) = Ref(x)
