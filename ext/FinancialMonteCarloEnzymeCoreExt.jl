module FinancialMonteCarloEnzymeCoreExt

using FinancialMonteCarlo
using EnzymeCore: EnzymeRules, Annotation, Const, Active, Duplicated, BatchDuplicated
using EnzymeCore.EnzymeRules: FwdConfig, RevConfigWidth, AugmentedReturn, overwritten, needs_primal, needs_shadow, runtime_activity, width
using FinancialMonteCarlo: bm_step!, exp_paths!, affine_carry!, add_carry!, heston_step!, lnm_step!
using FinancialMonteCarlo: add_jump_sizes!, add_jump_sizes_adjoint!, bm_step_adjoint!, exp_paths_adjoint!, exp_paths_tangents!, affine_carry_adjoint!, add_carry_adjoint!, heston_step_adjoint!, lnm_step_adjoint!
using FinancialMonteCarlo: Distribution, LawWithPartials, UNKNOWN_DERIVATIVE, check_argument, unknown_derivative, MonteCarloConfiguration, draw_adjoint, draw_partials, draw_subordinator, draw_subordinator!, draw_subordinator_adjoint!, law_at, @muladd

# The constants for differentiation of the package: they run in the forward pass, and their results have no shadow. The list,
# and what is left out of it here, is in src/01_utils/utils/constants.jl (#155). Some of them Enzyme cannot analyse:
# reseeding a generator can end in a foreigncall, and the scalar draws of the MersenneTwister read its state as floats and as
# integers.
for f in setdiff(FinancialMonteCarlo.CONSTANTS, FinancialMonteCarlo.NOT_ENZYME)
    @eval EnzymeRules.inactive(::$(typeof(f)), args...) = nothing
end
# The minimum and maximum of every path, which the barrier payoffs only compare. Not in the list: they do have a derivative,
# which is not used.
EnzymeRules.inactive(::typeof(FinancialMonteCarlo.path_range), args...) = nothing
# The types that never carry derivatives: the record of the jumps and the structure of a plan (#94)
EnzymeRules.inactive_type(::Type{<:FinancialMonteCarlo.JumpRecord}) = true
EnzymeRules.inactive_type(::Type{<:FinancialMonteCarlo.AbstractPlanStructure}) = true

# Reverse rules for the kernels of the paths, on arrays of floats: the adjoints in closed form of adjoints.jl, instead of
# Enzyme's caching of every value the broadcasts overwrite. Forward mode has a rule for exp_paths! only, so that the approximation
# of its exp is not differentiated: Enzyme differentiates the other kernels themselves, which is already fast.
#
# Anatomy of a rule, for a kernel f!(Y, X, p) that writes Y from the arrays X and the scalars p:
# - The arguments come annotated: an array is `Duplicated` (its value `.val` and its shadow `.dval`, the buffer of its
#   adjoint) or `Const` (no derivative); a scalar is `Active` (its adjoint is returned by `reverse`) or `Const`.
# - `augmented_primal` runs the kernel in the forward pass and returns a tape: the values the adjoint will need. Enzyme
#   does not restore anything for a custom rule, so what may change before the reverse pass is copied: what the kernel
#   overwrites itself (the variance of Heston), and the arguments that `overwritten(config)` reports as overwritten
#   later by the caller (the normals, redrawn into the same buffer at the next step). The others are kept by reference.
# - `reverse` runs in the reverse pass, with the adjoint of Y in its shadow. It calls the adjoint of adjoints.jl, which
#   adds the adjoints of the arrays into their shadows in place, and returns one entry per argument: the adjoint of each
#   Active scalar, `nothing` for the others. A constant output (Y, no shadow) means no derivative flows: the adjoint of each Active
#   scalar is zero, not `nothing`: Enzyme needs one return type, and with runtime activity the output is known only at run time.
# - With `set_runtime_activity` an array whose activity is known only at run time comes as `Duplicated`. Where it is constant
#   its shadow is the array itself: not an adjoint, and not to be written (that would change the values of the caller).
#   `shadow(config, x)` is `nothing` for it, as for a `Const`.
const IEEEFloat = Union{Float16, Float32, Float64}
const FloatVector{P} = Union{Vector{P}, SubArray{P, 1, <:Array{P}}}

shadow(config, x::Duplicated) = runtime_activity(config) && x.dval === x.val ? nothing : x.dval
shadow(config, ::Const) = nothing
# the derivative with respect to an active scalar, nothing for a constant one
scalar(::Active, v) = v
scalar(::Const, v) = nothing
# A copy of the value of an argument if the caller overwrites it after the call. On Julia 1.10 the overwritten flags of
# Enzyme miss some later writes (the column of the log paths read by lnm_step!, which exp_paths! overwrites), with the
# same Enzyme and EnzymeCore that get them right on 1.11 and later: there everything is copied (to drop with 1.10, #66).
saved(config, k, x) = (VERSION < v"1.11" || overwritten(config)[k]) ? copy(x) : x
const ArrayArg{T} = Union{Const{<:T}, Duplicated{<:T}}
const ScalarArg{P} = Union{Const{P}, Active{P}}
# Enzyme compiles a rule, and what it calls, with its own pipeline, where the loops do not vectorize: a kernel is called through a dynamic
# dispatch, compiled by Julia (as in FinancialToolbox's extension)
natively!(f!::F, args::Vararg{Any, N}) where {F, N} = Base.inferencebarrier(f!)(args...)::Nothing

# bm_step!: dest = src + drift + s Z. Tape: the normals (only needed for the adjoint of s), copied if redrawn later.
function EnzymeRules.augmented_primal(config::RevConfigWidth{1}, ::Const{typeof(bm_step!)}, ::Type{<:Const}, dest::ArrayArg{FloatVector{P}}, src::ArrayArg{FloatVector{P}}, drift::ScalarArg{P}, s::ScalarArg{P}, Z::ArrayArg{Vector{P}}) where {P <: IEEEFloat}
    tape = s isa Active ? saved(config, 6, Z.val) : nothing
    bm_step!(dest.val, src.val, drift.val, s.val, Z.val)
    return AugmentedReturn(nothing, nothing, tape)
end
function EnzymeRules.reverse(config::RevConfigWidth{1}, ::Const{typeof(bm_step!)}, ::Type{<:Const}, z, dest::ArrayArg{FloatVector{P}}, src::ArrayArg{FloatVector{P}}, drift::ScalarArg{P}, s::ScalarArg{P}, Z::ArrayArg{Vector{P}}) where {P <: IEEEFloat}
    ddest = shadow(config, dest)
    isnothing(ddest) && return (nothing, nothing, scalar(drift, zero(P)), scalar(s, zero(P)), nothing)
    ddrift, ds = bm_step_adjoint!(shadow(config, src), shadow(config, Z), ddest, z === nothing ? Z.val : z, s.val)
    return (nothing, nothing, scalar(drift, ddrift), scalar(s, ds), nothing)
end

# exp_paths!: X = S0 exp(X), in place. Tape: the new values (the adjoint multiplies by them), copied only if X is
# overwritten later, and the old values only if S0 = 0.
function EnzymeRules.augmented_primal(config::RevConfigWidth{1}, ::Const{typeof(exp_paths!)}, ::Type{<:Const}, X::ArrayArg{Array{P}}, S0::ScalarArg{P}) where {P <: IEEEFloat}
    x_old = iszero(S0.val) ? copy(X.val) : nothing
    exp_paths!(X.val, S0.val)
    return AugmentedReturn(nothing, nothing, (x_old, saved(config, 2, X.val)))
end
function EnzymeRules.reverse(config::RevConfigWidth{1}, ::Const{typeof(exp_paths!)}, ::Type{<:Const}, tape, X::ArrayArg{Array{P}}, S0::ScalarArg{P}) where {P <: IEEEFloat}
    dX = shadow(config, X)
    isnothing(dX) && return (nothing, scalar(S0, zero(P)))
    x_old, x_new = tape
    ds0 = exp_paths_adjoint!(dX, x_new, x_old, S0.val)
    return (nothing, scalar(S0, ds0))
end
# Forward, any number of directions.
function EnzymeRules.forward(config::FwdConfig, ::Const{typeof(exp_paths!)}, ::Type{<:Annotation}, X::Annotation{<:Array{P}}, S0::Annotation{P}) where {P <: IEEEFloat}
    if X isa Const
        exp_paths!(X.val, S0.val)
    else
        dS0s = S0 isa Const ? ntuple(_ -> zero(P), Val(width(config))) : shadows(S0)
        natively!(exp_paths_tangents!, X.val, S0.val, shadows(X), dS0s)
    end
    return nothing
end

# affine_carry!: X = (a + X) c by column (Bachelier), in place. Tape: the old X (the adjoint of c reads it) and c.
function EnzymeRules.augmented_primal(config::RevConfigWidth{1}, ::Const{typeof(affine_carry!)}, ::Type{<:Const}, X::ArrayArg{Matrix{P}}, a::ScalarArg{P}, c::ArrayArg{Vector{P}}) where {P <: IEEEFloat}
    tape = (copy(X.val), saved(config, 4, c.val))
    affine_carry!(X.val, a.val, c.val)
    return AugmentedReturn(nothing, nothing, tape)
end
function EnzymeRules.reverse(config::RevConfigWidth{1}, ::Const{typeof(affine_carry!)}, ::Type{<:Const}, tape, X::ArrayArg{Matrix{P}}, a::ScalarArg{P}, c::ArrayArg{Vector{P}}) where {P <: IEEEFloat}
    dX = shadow(config, X)
    isnothing(dX) && return (nothing, scalar(a, zero(P)), nothing)
    x_old, cc = tape
    da = affine_carry_adjoint!(dX, shadow(config, c), x_old, a.val, cc)
    return (nothing, scalar(a, da), nothing)
end

# add_carry!: X = X + b c by column (the shifted models), in place. Tape: c only.
function EnzymeRules.augmented_primal(config::RevConfigWidth{1}, ::Const{typeof(add_carry!)}, ::Type{<:Const}, X::ArrayArg{Matrix{P}}, b::ScalarArg{P}, c::ArrayArg{Vector{P}}) where {P <: IEEEFloat}
    tape = saved(config, 4, c.val)
    add_carry!(X.val, b.val, c.val)
    return AugmentedReturn(nothing, nothing, tape)
end
function EnzymeRules.reverse(config::RevConfigWidth{1}, ::Const{typeof(add_carry!)}, ::Type{<:Const}, cc, X::ArrayArg{Matrix{P}}, b::ScalarArg{P}, c::ArrayArg{Vector{P}}) where {P <: IEEEFloat}
    dX = shadow(config, X)
    isnothing(dX) && return (nothing, scalar(b, zero(P)), nothing)
    db = add_carry_adjoint!(dX, shadow(config, c), b.val, cc)
    return (nothing, scalar(b, db), nothing)
end

# heston_step!: one Euler step of Heston (X_to written, v updated in place). Tape: the variance before the step (always
# copied, the kernel overwrites it) and the two normals.
function EnzymeRules.augmented_primal(config::RevConfigWidth{1}, ::Const{typeof(heston_step!)}, ::Type{<:Const}, X_to::ArrayArg{FloatVector{P}}, X_from::ArrayArg{FloatVector{P}}, v::ArrayArg{Vector{P}}, e1::ArrayArg{Vector{P}}, e2_rho::ArrayArg{Vector{P}}, scalars::Vararg{ScalarArg{P}, 9}) where {P <: IEEEFloat}
    tape = (copy(v.val), saved(config, 5, e1.val), saved(config, 6, e2_rho.val))
    heston_step!(X_to.val, X_from.val, v.val, e1.val, e2_rho.val, map(x -> x.val, scalars)...)
    return AugmentedReturn(nothing, nothing, tape)
end
function EnzymeRules.reverse(config::RevConfigWidth{1}, ::Const{typeof(heston_step!)}, ::Type{<:Const}, tape, X_to::ArrayArg{FloatVector{P}}, X_from::ArrayArg{FloatVector{P}}, v::ArrayArg{Vector{P}}, e1::ArrayArg{Vector{P}}, e2_rho::ArrayArg{Vector{P}}, scalars::Vararg{ScalarArg{P}, 9}) where {P <: IEEEFloat}
    dX_to, dv = shadow(config, X_to), shadow(config, v)
    isnothing(dX_to) && isnothing(dv) && return (nothing, nothing, nothing, nothing, nothing, map(x -> scalar(x, zero(P)), scalars)...)
    w_old, z1, z2 = tape
    # one of the two outputs is constant (the variance, in the derivative with respect to the rate alone): its adjoint is zero
    isnothing(dX_to) && (dX_to = zero(w_old))
    isnothing(dv) && (dv = zero(w_old))
    adjoints = heston_step_adjoint!(shadow(config, X_from), dv, shadow(config, e1), shadow(config, e2_rho), dX_to, w_old, z1, z2, map(x -> x.val, scalars)...)
    return (nothing, nothing, nothing, nothing, nothing, map(scalar, scalars, adjoints)...)
end

# lnm_step!: one Euler step of the lognormal mixture. Tape: the old column of the log paths (the local variance and its
# partials are recomputed from it in the reverse pass) and the normals; `sign` is an integer, always Const.
function EnzymeRules.augmented_primal(config::RevConfigWidth{1}, ::Const{typeof(lnm_step!)}, ::Type{<:Const}, dest::ArrayArg{FloatVector{P}}, src::ArrayArg{FloatVector{P}}, Z::ArrayArg{Vector{P}}, sign::Const{<:Integer}, t::ScalarArg{P}, h::ScalarArg{P}, drift::ScalarArg{P}, carry::ScalarArg{P}, σ2_0::ScalarArg{P}, η::Union{Const{NTuple{N, P}}, Active{NTuple{N, P}}}, logw::Union{Const{NTuple{N, P}}, Active{NTuple{N, P}}}) where {N, P <: IEEEFloat}
    tape = (saved(config, 3, src.val), saved(config, 4, Z.val))
    lnm_step!(dest.val, src.val, Z.val, sign.val, t.val, h.val, drift.val, carry.val, σ2_0.val, η.val, logw.val)
    return AugmentedReturn(nothing, nothing, tape)
end
function EnzymeRules.reverse(config::RevConfigWidth{1}, ::Const{typeof(lnm_step!)}, ::Type{<:Const}, tape, dest::ArrayArg{FloatVector{P}}, src::ArrayArg{FloatVector{P}}, Z::ArrayArg{Vector{P}}, sign::Const{<:Integer}, t::ScalarArg{P}, h::ScalarArg{P}, drift::ScalarArg{P}, carry::ScalarArg{P}, σ2_0::ScalarArg{P}, η::Union{Const{NTuple{N, P}}, Active{NTuple{N, P}}}, logw::Union{Const{NTuple{N, P}}, Active{NTuple{N, P}}}) where {N, P <: IEEEFloat}
    ddest = shadow(config, dest)
    isnothing(ddest) && return (nothing, nothing, nothing, nothing, map(x -> scalar(x, zero(P)), (t, h, drift, carry, σ2_0))..., map(x -> scalar(x, map(zero, x.val)), (η, logw))...)
    x, z = tape
    dt, dh, ddrift, dcarry, dσ2_0, dη, dlogw = lnm_step_adjoint!(shadow(config, src), shadow(config, Z), ddest, x, z, sign.val, t.val, h.val, drift.val, carry.val, σ2_0.val, η.val, logw.val)
    return (nothing, nothing, nothing, nothing, scalar(t, dt), scalar(h, dh), scalar(drift, ddrift), scalar(carry, dcarry), scalar(σ2_0, dσ2_0), scalar(η, dη), scalar(logw, dlogw))
end

# add_jump_sizes!: X[path[k], step[k]:end] += sizes[k] (the jumps of Kou and Merton). Tape: the indices only (the
# adjoint of a size is the sum of the adjoints of the grid points it moved).
function EnzymeRules.augmented_primal(config::RevConfigWidth{1}, ::Const{typeof(add_jump_sizes!)}, ::Type{<:Const}, X::ArrayArg{Matrix{P}}, path::Const{Vector{Int32}}, step::Const{Vector{Int32}}, sizes::ArrayArg{Vector{P}}) where {P <: IEEEFloat}
    add_jump_sizes!(X.val, path.val, step.val, sizes.val)
    return AugmentedReturn(nothing, nothing, (saved(config, 3, path.val), saved(config, 4, step.val)))
end
function EnzymeRules.reverse(config::RevConfigWidth{1}, ::Const{typeof(add_jump_sizes!)}, ::Type{<:Const}, tape, X::ArrayArg{Matrix{P}}, path::Const{Vector{Int32}}, step::Const{Vector{Int32}}, sizes::ArrayArg{Vector{P}}) where {P <: IEEEFloat}
    dX, dsizes = shadow(config, X), shadow(config, sizes)
    (isnothing(dX) || isnothing(dsizes)) && return (nothing, nothing, nothing, nothing)
    add_jump_sizes_adjoint!(dsizes, dX, tape...)
    return (nothing, nothing, nothing, nothing)
end

# draw_subordinator! and draw_subordinator: the increments of the gamma and inverse Gaussian subordinators, with the derivative of a
# draw at a fixed probability in the two parameters of the law (#159). Here forward mode has a rule too: differentiating the sampler
# loses the derivative of its choices, and Enzyme does not analyse the scalar exponentials of the gamma sampler. The generator is
# constant. Tape: the draws, which the adjoint reads. The adjoint of a law is a law with the adjoints of its parameters.
const LawArg{L} = Union{Const{L}, Active{L}}
# the shadows of a forward argument, one per direction
shadows(x::Duplicated) = (x.dval,)
shadows(x::BatchDuplicated) = x.dval
function forward_result(config, primal, tangents)
    needs_shadow(config) || return needs_primal(config) ? primal : nothing
    needs_primal(config) || return width(config) == 1 ? tangents[1] : tangents
    return width(config) == 1 ? Duplicated(primal, tangents[1]) : BatchDuplicated(primal, tangents)
end
@muladd function EnzymeRules.forward(config::FwdConfig, ::Const{typeof(draw_subordinator!)}, ::Type{<:Annotation}, X::Annotation{Vector{P}}, law::Annotation{<:LawWithPartials{Q}}, mcBaseData::Annotation{<:MonteCarloConfiguration}) where {P <: IEEEFloat, Q <: IEEEFloat}
    x, l = X.val, law.val
    draw_subordinator!(x, l, mcBaseData.val)
    X isa Const && return forward_result(config, x, ntuple(_ -> x, Val(width(config))))
    dxs = shadows(X)
    # a buffer constant at run time is its own shadow: it keeps the draws
    if any(dx -> runtime_activity(config) && dx === x, dxs)
    elseif law isa Const
        foreach(dx -> fill!(dx, zero(P)), dxs)
    else
        dps = map(FinancialMonteCarlo.params, shadows(law))
        @inbounds for i in eachindex(x)
            d1, d2 = draw_partials(l, x[i])
            foreach((dx, dp) -> (dx[i] = d1 * dp[1] + d2 * dp[2]; nothing), dxs, dps)
        end
    end
    return forward_result(config, x, dxs)
end
@muladd function EnzymeRules.forward(config::FwdConfig, ::Const{typeof(draw_subordinator)}, ::Type{<:Annotation}, law::Annotation{<:LawWithPartials{Q}}, mcBaseData::Annotation{<:MonteCarloConfiguration}) where {Q <: IEEEFloat}
    x = draw_subordinator(law.val, mcBaseData.val)
    law isa Const && return forward_result(config, x, ntuple(_ -> zero(x), Val(width(config))))
    d1, d2 = draw_partials(law.val, x)
    return forward_result(config, x, map(dp -> oftype(x, d1 * dp[1] + d2 * dp[2]), map(FinancialMonteCarlo.params, shadows(law))))
end
function EnzymeRules.augmented_primal(config::RevConfigWidth{1}, ::Const{typeof(draw_subordinator!)}, ::Type{<:Annotation}, X::ArrayArg{Vector{P}}, law::LawArg{L}, mcBaseData::Annotation{<:MonteCarloConfiguration}) where {P <: IEEEFloat, Q <: IEEEFloat, L <: LawWithPartials{Q}}
    x = X.val
    draw_subordinator!(x, law.val, mcBaseData.val)
    tape = law isa Active && X isa Duplicated ? saved(config, 2, x) : nothing
    return AugmentedReturn(needs_primal(config) ? x : nothing, needs_shadow(config) ? X.dval : nothing, tape)
end
function EnzymeRules.reverse(config::RevConfigWidth{1}, ::Const{typeof(draw_subordinator!)}, ::Type{<:Annotation}, x, X::ArrayArg{Vector{P}}, law::LawArg{L}, mcBaseData::Annotation{<:MonteCarloConfiguration}) where {P <: IEEEFloat, Q <: IEEEFloat, L <: LawWithPartials{Q}}
    dX = shadow(config, X)
    law isa Active || return (isnothing(dX) || fill!(dX, zero(P)); (nothing, nothing, nothing))
    adjoints = isnothing(dX) ? (zero(P), zero(P)) : draw_subordinator_adjoint!(dX, x, law.val)
    return (nothing, law_at(law.val, Q.(adjoints)...), nothing)
end
function EnzymeRules.augmented_primal(config::RevConfigWidth{1}, ::Const{typeof(draw_subordinator)}, ::Type{<:Annotation}, law::LawArg{L}, mcBaseData::Annotation{<:MonteCarloConfiguration}) where {Q <: IEEEFloat, L <: LawWithPartials{Q}}
    x = draw_subordinator(law.val, mcBaseData.val)
    return AugmentedReturn(needs_primal(config) ? x : nothing, nothing, x)
end
function EnzymeRules.reverse(config::RevConfigWidth{1}, ::Const{typeof(draw_subordinator)}, dret, x, law::LawArg{L}, mcBaseData::Annotation{<:MonteCarloConfiguration}) where {Q <: IEEEFloat, L <: LawWithPartials{Q}}
    law isa Active || return (nothing, nothing)
    x̄ = dret isa Active ? dret.val : zero(x)
    return (law_at(law.val, Q.(draw_adjoint(x̄, x, law.val))...), nothing)
end

# The laws whose derivative is not known: an error in forward mode, NaN in reverse mode, not the derivative of the sampler.
# These are the laws that hold only numbers: the others (a mixture, on vectors) are left to Enzyme.
numbers(law::L) where {L} = (P = FinancialMonteCarlo.partype(law); reinterpret(NTuple{sizeof(L) ÷ sizeof(P), P}, law))
function EnzymeRules.forward(config::FwdConfig, ::Const{typeof(unknown_derivative)}, ::Type{<:Annotation}, law::Annotation{<:Distribution})
    l = law.val
    law isa Const && return forward_result(config, l, ntuple(_ -> l, Val(width(config))))
    foreach(dlaw -> check_argument(!isbits(dlaw) || all(iszero, numbers(dlaw)), UNKNOWN_DERIVATIVE), shadows(law))
    return forward_result(config, l, shadows(law))
end
function EnzymeRules.augmented_primal(config::RevConfigWidth{1}, ::Const{typeof(unknown_derivative)}, ::Type{<:Annotation}, law::LawArg{L}) where {L <: Distribution}
    return AugmentedReturn(needs_primal(config) ? law.val : nothing, nothing, nothing)
end
function EnzymeRules.reverse(::RevConfigWidth{1}, ::Const{typeof(unknown_derivative)}, dret, tape, law::LawArg{L}) where {L <: Distribution}
    law isa Active || return (nothing,)
    return (reinterpret(L, map(x -> oftype(x, NaN), numbers(law.val))),)
end

end
