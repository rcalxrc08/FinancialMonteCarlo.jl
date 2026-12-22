############### Display Function

import Base.Multimedia.display;
import Base.Multimedia.print;

function print(p::Union{AbstractMonteCarloProcess, AbstractPayoff})
    fldnames = collect(fieldnames(typeof(p)))
    Base.print(typeof(p), "(")
    if (length(fldnames) > 0)
        Base.print(fldnames[1], "=", getfield(p, fldnames[1]))
        popfirst!(fldnames)
        for name in fldnames
            Base.print(",", name, "=", getfield(p, name))
        end
    end
    print(")")
end

function display(p::Union{AbstractMonteCarloProcess, AbstractPayoff})
    print(p)
    println()
end

# Agnostic getters and setters, useful for testing and calibration

"""
    get_parameters(x)

Numeric parameters of a model or of a payoff as a `NamedTuple`, named and ordered as the fields (the models of a copula
are excluded): `(σ = 0.2,)` for a `BlackScholesProcess`. It allocates nothing, a parameter is read by name at compile
time (`get_parameters(model).σ`), and a tuple field (the volatilities and weights of a `LogNormalMixture`) stays a tuple.
The parameters of a [`ShiftedProcess`](@ref) are those of its model followed by `α`. The inverse of
[`FinancialMonteCarlo.set_parameters!`](@ref); [`FinancialMonteCarlo.parameter_vector`](@ref) flattens it into the vector
an optimizer works on.
"""
get_parameters(x::Union{AbstractPayoff, BaseProcess}) = NamedTuple{parameter_names(typeof(x))}(parameter_values(x))

# The parameter fields of a type: all its fields but the tuple of the models of a copula (#72: the models hold no
# underlying). Generated, so that the names are constants and the fields read and set with them are inferred: a loop over
# `fieldnames` gives a Symbol known only at run time, and makes get_parameters and set_parameters! type unstable.
parameter_fields(T::DataType) = Tuple(name for (name, type) in zip(fieldnames(T), fieldtypes(T)) if !(type <: Tuple{Vararg{BaseProcess}}))
@generated parameter_names(::Type{T}) where {T} = QuoteNode(parameter_fields(T))
"""
    FinancialMonteCarlo.parameter_count(T::Type)

The number of parameters of a model or payoff type, `length(parameter_vector(get_parameters(x)))` for every `x::T`, known from the type
alone: a parameter is a number (one) or a tuple of numbers (its length), a model inside a model (the inner model of a
`ShiftedProcess`) counts its own. It folds to a constant, so it can size static arrays and the chunk of a ForwardDiff
Jacobian (FinancialCalibrator#36). A type with an array parameter (the matrix of a copula, the times of a Bermudan
option) has a number of parameters known only at run time: `ArgumentError`.
"""
parameter_count(::Type{T}) where {T} = sum(name -> field_parameter_count(fieldtype(T, name)), parameter_names(T); init = 0)
field_parameter_count(::Type{<:Number}) = 1
field_parameter_count(::Type{<:NTuple{N, Number}}) where {N} = N
field_parameter_count(::Type{M}) where {M <: BaseProcess} = parameter_count(M)
field_parameter_count(::Type{F}) where {F} = throw(ArgumentError("the number of parameters in a field of type $F is known only at run time"))
@generated parameter_values(x) = Expr(:tuple, (:(getfield(x, $(QuoteNode(name)))) for name in parameter_fields(x))...)

"""
    FinancialMonteCarlo.parameter_vector(params::NamedTuple)

The parameters `params` of [`FinancialMonteCarlo.get_parameters`](@ref) flattened into one vector of their promoted
number type, in their order (a tuple or an array parameter contributes its elements, a Bool `isCall` becomes a number):
the vector an optimizer starts from, which [`FinancialMonteCarlo.set_parameters!`](@ref) takes back.
```julia
model = LogNormalMixture((0.2, 0.3), (0.4,))
FinancialMonteCarlo.parameter_vector(FinancialMonteCarlo.get_parameters(model))   # [0.2, 0.3, 0.4]
```
"""
parameter_vector(params::NamedTuple) = parameter_vector(values(params))
# Numbers and tuples of numbers (every model): one tuple, promoted and collected, one allocation
parameter_vector(values_::Tuple{Vararg{Union{Number, Tuple{Vararg{Number}}}}}) = collect(promote(flat_tuple(values_)...))
# An array parameter (the matrix of a copula, the dates of a Bermudan option)
parameter_vector(values_::Tuple) = vcat(map(flat_parameter, values_)...)
flat_tuple(::Tuple{}) = ()
flat_tuple(values_::Tuple) = (flat_entry(first(values_))..., flat_tuple(Base.tail(values_))...)
# a number as a one-element tuple, not splatted as an iterable: Zygote would give it a tuple tangent
flat_entry(x::Number) = (x,)
flat_entry(x::Tuple) = x
flat_parameter(x::Number) = x
flat_parameter(x::AbstractArray) = vec(x)
flat_parameter(x::Tuple) = collect(x)

# One parameter of the vector given to set_parameters!: an element read, which the Reactant extension allows on a traced
# array (a handful of scalar reads, one slice each in the program; Reactant refuses them by default, #91).
parameter_at(param, i) = param[i]

"""
    set_parameters!(model, params)

Return a copy of `model` whose parameters are replaced by `params`: a `NamedTuple` as returned by
[`FinancialMonteCarlo.get_parameters`](@ref), in which the parameters not named keep their values, or a vector in the
order of [`FinancialMonteCarlo.parameter_vector`](@ref) (what an optimizer works on). Despite the `!`, `model` is not
modified: use the returned value. Useful to write calibration loops that do not depend on the model.
"""
set_parameters!(model::BaseProcess, params::NamedTuple) = Accessors.setproperties(model, params) # one constructor call; an unknown name is an ArgumentError

function set_parameters!(model::XProcess, param::AbstractVector{num}) where {XProcess <: BaseProcess, num <: Number}
    names = parameter_names(XProcess)
    N1 = length(names)
    check_dimension(N1 == length(param), "Check number of parameters of the model")
    # inferred because `names` is a constant
    return set_parameters!(model, NamedTuple{names}(ntuple(i -> parameter_at(param, i), Val(N1))))
end

function set_parameters!(model::LogNormalMixture{N, M}, param::AbstractVector{num}) where {N, M, num <: Number}
    check_dimension(length(param) == N + M, "Check number of parameters of the model")
    return LogNormalMixture(ntuple(i -> parameter_at(param, i), Val(N)), ntuple(i -> parameter_at(param, N + i), Val(M)))
end

function set_parameters!(model::MultivariateBlackScholesProcess{N, M}, param::AbstractVector{num}) where {N, M, num <: Number}
    check_dimension(length(param) == N + M, "Check number of parameters of the model")
    return MultivariateBlackScholesProcess(ntuple(i -> parameter_at(param, i), Val(N)), ntuple(i -> parameter_at(param, N + i), Val(M)))
end

# The parameters of the model, then the shift, in one flat NamedTuple (a method of its own: through the generic one,
# get_parameters would return the model itself as a parameter)
get_parameters(model::ShiftedProcess) = merge(get_parameters(model.model), (α = model.α,))
# Split back: the shift, then the parameters of the model (both optional, as for every model)
function set_parameters!(model::ShiftedProcess, params::NamedTuple)
    α = haskey(params, :α) ? params.α : model.α
    return ShiftedProcess(set_parameters!(model.model, Base.structdiff(params, NamedTuple{(:α,)})), α)
end
function set_parameters!(model::ShiftedProcess, param::AbstractVector{num}) where {num <: Number}
    check_dimension(length(param) == parameter_count(typeof(model)), "Check number of parameters of the model")
    return ShiftedProcess(set_parameters!(model.model, param[1:(end-1)]), parameter_at(param, lastindex(param)))
end

# Reverse rule of set_parameters! (#80): Zygote through the constructors and the reads of `param` costs 0.1-0.2 ms. The
# pullback reads the tangent of the returned model in the order of get_parameters. Every field of a single name model is
# a parameter since the underlying left the models (#72), so the input model gets an empty (zero) tangent.
tangent_number(x) = x
tangent_number(::AbstractZero) = false
tangent_numbers(t, N::Integer) = [tangent_number(t[i]) for i = 1:N]
tangent_numbers(::AbstractZero, N::Integer) = fill(false, N)
tangent_field(Δ, name::Symbol) = getproperty(Δ, name)
tangent_field(Δ::AbstractZero, ::Symbol) = Δ
# generated as parameter_values, so that the fields of the tangent are read with constant names (inferred)
@generated parameter_tangent_values(Δ, ::Type{T}) where {T} = Expr(:tuple, (:(tangent_number(tangent_field(Δ, $(QuoteNode(name))))) for name in parameter_fields(T))...)
parameter_tangent(model::BaseProcess, Δ) = [parameter_tangent_values(Δ, typeof(model))...]
parameter_tangent(::LogNormalMixture{N, M}, Δ) where {N, M} = vcat(tangent_numbers(tangent_field(Δ, :η), N), tangent_numbers(tangent_field(Δ, :λ), M))
parameter_tangent(::MultivariateBlackScholesProcess{N, M}, Δ) where {N, M} = vcat(tangent_numbers(tangent_field(Δ, :σ), N), tangent_numbers(tangent_field(Δ, :ρ), M))
parameter_tangent(model::ShiftedProcess, Δ) = vcat(parameter_tangent(model.model, tangent_field(Δ, :model)), tangent_number(tangent_field(Δ, :α)))
function ChainRulesCore.rrule(::typeof(set_parameters!), model::BaseProcess, param::AbstractVector{<:Number})
    project = ProjectTo(param)
    function set_parameters_pullback(Δ)
        Δ_ = unthunk(Δ)
        return NoTangent(), Tangent{typeof(model)}(), project(parameter_tangent(model, Δ_))
    end
    return set_parameters!(model, param), set_parameters_pullback
end
