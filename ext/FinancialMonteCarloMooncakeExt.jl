module FinancialMonteCarloMooncakeExt

using FinancialMonteCarlo, Mooncake
using Mooncake: @zero_derivative, @is_primitive, MinimalCtx, CoDual, Dual, NoRData, RData, primal, tangent, arrayify, zero_fcodual, zero_dual, zero_rdata
using FinancialMonteCarlo: bm_step!, exp_paths!, affine_carry!, add_carry!, heston_step!, heston_log_step, heston_variance_step, lnm_step!, lnm_euler, path_range
using FinancialMonteCarlo: SobolSeq, next_sobol_point!
using FinancialMonteCarlo: add_jump_sizes!, add_jump_sizes_adjoint!, bm_step_adjoint!, exp_paths_adjoint!, affine_carry_adjoint!, add_carry_adjoint!, heston_step_adjoint!, lnm_step_adjoint!, lnm_variance_and_partials
using FinancialMonteCarlo: Distribution, LawWithPartials, UNKNOWN_DERIVATIVE, check_argument, draw!, draw_normals!, unknown_derivative, MonteCarloConfiguration, draw_adjoint, draw_partials, draw_subordinator, draw_subordinator!, draw_subordinator_adjoint!
using MuladdMacro: @muladd

# The constants for differentiation of the package: Mooncake runs them on the values, for any number and type of arguments,
# instead of tracing them. The list, and what is left out of it here, is in src/01_utils/utils/constants.jl (#155). Some of
# them it cannot trace: reseeding the MersenneTwister (the default rng) ends in a foreigncall.
for f in setdiff(FinancialMonteCarlo.CONSTANTS, FinancialMonteCarlo.NOT_MOONCAKE)
    @eval @zero_derivative MinimalCtx Tuple{$(typeof(f)), Vararg}
end
# The minimum and maximum of every path, which the barrier payoffs only compare. Not in the list: they do have a derivative,
# which is not used.
@zero_derivative MinimalCtx Tuple{typeof(path_range), Any}
# The structure of a plan has no tangent (#94), whatever the method keeps in it (a dictionary, a lock, an FFT plan)
Mooncake.tangent_type(::Type{<:FinancialMonteCarlo.AbstractPlanStructure}) = Mooncake.NoTangent

# Rules for the kernels of the paths, on arrays of floats (paths.jl, heston.jl, log_normal_mixture.jl, fa_levy.jl).
# Without them Mooncake differentiates their broadcasts element by element, pushing the data of every element on its
# stack; with them each step is one pass over the paths, with the derivatives in closed form (src/02_models/models/adjoints.jl).
#
# Anatomy of a rule, for a kernel f!(Y, X, p) that writes Y from the arrays X and the scalars p:
# - `@is_primitive` tells Mooncake to call the rules below instead of differentiating f! itself. The signature restricts
#   them to arrays of IEEE floats: dual numbers, GPU arrays and other types go through the generic code.
# - Forward mode, `frule!!`: every argument is a `Dual` (its value and its tangent, the directional derivative carried
#   along). The rule writes the tangent of the output, dY = ∂f/∂X dX + ∂f/∂p dp, into the tangent of Y, then the value of
#   Y. Tangent first: the formulas read the old values of the arrays the kernel overwrites.
# - Reverse mode, `rrule!!`: every argument is a `CoDual` (its value and its fdata, for an array the buffer in which its
#   adjoint is accumulated). The rule runs the kernel and returns a pullback, which Mooncake calls in the reverse pass
#   with the adjoint of the output already in the fdata of Y. The pullback calls the adjoint of adjoints.jl (it adds the
#   adjoints of the arrays into their fdata, in place, and returns those of the scalars), restores what the kernel
#   overwrote, and returns the rdata: `NoRData()` for the function and for every array (their adjoints are already in
#   their fdata), the adjoint of each scalar argument.
# - Mooncake requires the primal state to be restored in the pullback, as its own in-place rules do: the rule copies,
#   before running the kernel, what the kernel overwrites (Y) and what the adjoint needs that may change afterwards (the
#   normals, which the next step redraws into the same buffer).
const IEEEFloat = Union{Float16, Float32, Float64}
const FloatVector{P} = Union{Vector{P}, SubArray{P, 1, <:Array{P}}}

# bm_step!: dest = src + drift + s Z (one step of a Brownian motion). Forward: dy = dx + ddrift + ds Z + s dZ.
# Reverse: the new column (overwritten, restored) and the normals (redrawn at the next step) are saved.
@is_primitive MinimalCtx Tuple{typeof(bm_step!), FloatVector{P}, FloatVector{P}, P, P, Vector{P}} where {P <: IEEEFloat}
@muladd function Mooncake.frule!!(::Dual{typeof(bm_step!)}, dest::Dual{<:FloatVector{P}}, src::Dual{<:FloatVector{P}}, drift::Dual{P}, s::Dual{P}, Z::Dual{Vector{P}}) where {P <: IEEEFloat}
    y, dy = arrayify(dest)
    x, dx = arrayify(src)
    z, dz = arrayify(Z)
    σ, dσ = primal(s), tangent(s)
    ddrift = tangent(drift)
    @. dy = dx + ddrift + dσ * z + σ * dz
    bm_step!(y, x, primal(drift), σ, z)
    return zero_dual(nothing)
end
@muladd function Mooncake.rrule!!(::CoDual{typeof(bm_step!)}, dest::CoDual{<:FloatVector{P}}, src::CoDual{<:FloatVector{P}}, drift::CoDual{P}, s::CoDual{P}, Z::CoDual{Vector{P}}) where {P <: IEEEFloat}
    y, dy = arrayify(dest)
    x, dx = arrayify(src)
    z, dz = arrayify(Z)
    σ = primal(s)
    y_old, z_saved = copy(y), copy(z)
    bm_step!(y, x, primal(drift), σ, z)
    function bm_step_pb!!(::NoRData)
        ddrift, dσ = bm_step_adjoint!(dx, dz, dy, z_saved, σ)
        y .= y_old
        return NoRData(), NoRData(), NoRData(), ddrift, dσ, NoRData()
    end
    return zero_fcodual(nothing), bm_step_pb!!
end

# exp_paths!: X = S0 exp(X), in place. Forward: dY = (dS0 + S0 dX) exp(X). Reverse: the log paths are saved; the
# adjoint needs the new values (still in X when the pullback runs) and the old ones only if S0 = 0.
@is_primitive MinimalCtx Tuple{typeof(exp_paths!), Array{P}, P} where {P <: IEEEFloat}
@muladd function Mooncake.frule!!(::Dual{typeof(exp_paths!)}, X::Dual{<:Array{P}}, S0::Dual{P}) where {P <: IEEEFloat}
    x, dx = arrayify(X)
    s0, ds0 = primal(S0), tangent(S0)
    exp_paths!(x, one(s0)) # the exp of the kernel
    @. dx = (ds0 + s0 * dx) * x
    x .*= s0
    return zero_dual(nothing)
end
function Mooncake.rrule!!(::CoDual{typeof(exp_paths!)}, X::CoDual{<:Array{P}}, S0::CoDual{P}) where {P <: IEEEFloat}
    x, dx = arrayify(X)
    s0 = primal(S0)
    x_old = copy(x)
    exp_paths!(x, s0)
    function exp_paths_pb!!(::NoRData)
        ds0 = exp_paths_adjoint!(dx, x, x_old, s0)
        x .= x_old
        return NoRData(), NoRData(), ds0
    end
    return zero_fcodual(nothing), exp_paths_pb!!
end

# affine_carry!: X = (a + X) c by column (Bachelier), in place. Forward: dY_ij = (a + X_ij) dc_j + (da + dX_ij) c_j.
# Reverse: the old X is saved (the adjoint of c reads it, and it is restored).
@is_primitive MinimalCtx Tuple{typeof(affine_carry!), Matrix{P}, P, Vector{P}} where {P <: IEEEFloat}
@muladd function Mooncake.frule!!(::Dual{typeof(affine_carry!)}, X::Dual{Matrix{P}}, a::Dual{P}, c::Dual{Vector{P}}) where {P <: IEEEFloat}
    x, dx = arrayify(X)
    cc, dc = arrayify(c)
    a_, da = primal(a), tangent(a)
    @inbounds for j in axes(x, 2), i in axes(x, 1)
        dx[i, j] = (a_ + x[i, j]) * dc[j] + (da + dx[i, j]) * cc[j]
        x[i, j] = (a_ + x[i, j]) * cc[j]
    end
    return zero_dual(nothing)
end
@muladd function Mooncake.rrule!!(::CoDual{typeof(affine_carry!)}, X::CoDual{Matrix{P}}, a::CoDual{P}, c::CoDual{Vector{P}}) where {P <: IEEEFloat}
    x, dx = arrayify(X)
    cc, dc = arrayify(c)
    a_ = primal(a)
    x_old = copy(x)
    affine_carry!(x, a_, cc)
    function affine_carry_pb!!(::NoRData)
        ȧ = affine_carry_adjoint!(dx, dc, x_old, a_, cc)
        x .= x_old
        return NoRData(), NoRData(), ȧ, NoRData()
    end
    return zero_fcodual(nothing), affine_carry_pb!!
end

# add_carry!: X = X + b c by column (the shifted models), in place. Forward: dY_ij = dX_ij + b dc_j + db c_j.
# Reverse: the old X is saved only to be restored (the adjoint does not read it).
@is_primitive MinimalCtx Tuple{typeof(add_carry!), Matrix{P}, P, Vector{P}} where {P <: IEEEFloat}
@muladd function Mooncake.frule!!(::Dual{typeof(add_carry!)}, X::Dual{Matrix{P}}, b::Dual{P}, c::Dual{Vector{P}}) where {P <: IEEEFloat}
    x, dx = arrayify(X)
    cc, dc = arrayify(c)
    b_, db = primal(b), tangent(b)
    @inbounds for j in axes(x, 2), i in axes(x, 1)
        dx[i, j] = dx[i, j] + b_ * dc[j] + db * cc[j]
        x[i, j] = x[i, j] + b_ * cc[j]
    end
    return zero_dual(nothing)
end
@muladd function Mooncake.rrule!!(::CoDual{typeof(add_carry!)}, X::CoDual{Matrix{P}}, b::CoDual{P}, c::CoDual{Vector{P}}) where {P <: IEEEFloat}
    x, dx = arrayify(X)
    cc, dc = arrayify(c)
    b_ = primal(b)
    x_old = copy(x)
    add_carry!(x, b_, cc)
    function add_carry_pb!!(::NoRData)
        ḃ = add_carry_adjoint!(dx, dc, b_, cc)
        x .= x_old
        return NoRData(), NoRData(), ḃ, NoRData()
    end
    return zero_fcodual(nothing), add_carry_pb!!
end

# heston_step!: X_to = X_from + drift - v dt / 2 + √v a e1, v = max(v + κ (θ - v) dt + σ √v a e2, v_floor) in place,
# e2 = ρ e1 + ρ_orthogonal e2_rho; the nine scalars are drift, dt, a, κ, θ, σ, ρ, ρ_orthogonal, v_floor.
# Forward: one loop for the values and the tangents, element by element: the tangent of the log price and of the raw
# variance from the tangents of every input (d√v = dv / (2√v)), then the floor picks the tangent of the raw variance or
# of the floor, as max picks the value. Reverse: the new column, the variance before the step (read by the adjoint and
# restored) and the two normals are saved.
@is_primitive MinimalCtx Tuple{typeof(heston_step!), FloatVector{P}, FloatVector{P}, Vector{P}, Vector{P}, Vector{P}, P, P, P, P, P, P, P, P, P} where {P <: IEEEFloat}
@muladd function Mooncake.frule!!(::Dual{typeof(heston_step!)}, X_to::Dual{<:FloatVector{P}}, X_from::Dual{<:FloatVector{P}}, v::Dual{Vector{P}}, e1::Dual{Vector{P}}, e2_rho::Dual{Vector{P}}, scalars::Vararg{Dual{P}, 9}) where {P <: IEEEFloat}
    y, dy = arrayify(X_to)
    x, dx = arrayify(X_from)
    w, dw = arrayify(v)
    z1, dz1 = arrayify(e1)
    z2, dz2 = arrayify(e2_rho)
    drift, dt, a, κ, θ, σ, ρ, ρo, fl = map(primal, scalars)
    ddrift, ddt, da, dκ, dθ, dσ, dρ, dρo, dfl = map(tangent, scalars)
    @inbounds for i in eachindex(y, x, w, z1, z2)
        vi, dvi = w[i], dw[i]                     # the variance before the step and its tangent
        sv = sqrt(vi)
        dsv = dvi / (2 * sv)                      # tangent of √v
        e2 = z1[i] * ρ + z2[i] * ρo
        de2 = dz1[i] * ρ + z1[i] * dρ + dz2[i] * ρo + z2[i] * dρo
        dy[i] = dx[i] + ddrift - (dvi * dt + vi * ddt) / 2 + (dsv * a + sv * da) * z1[i] + sv * a * dz1[i]
        y[i] = heston_log_step(x[i], vi, z1[i], drift, dt, a)
        raw = heston_variance_step(vi, z1[i], z2[i], dt, a, κ, θ, σ, ρ, ρo)
        # tangent of raw = v + κ (θ - v) dt + σ √v a e2, term by term
        draw = dvi + (dκ * (θ - vi) + κ * (dθ - dvi)) * dt + κ * (θ - vi) * ddt + (dσ * sv + σ * dsv) * a * e2 + σ * sv * (da * e2 + a * de2)
        alive = fl < raw
        w[i] = alive ? raw : fl
        dw[i] = alive ? draw : dfl
    end
    return zero_dual(nothing)
end
@muladd function Mooncake.rrule!!(::CoDual{typeof(heston_step!)}, X_to::CoDual{<:FloatVector{P}}, X_from::CoDual{<:FloatVector{P}}, v::CoDual{Vector{P}}, e1::CoDual{Vector{P}}, e2_rho::CoDual{Vector{P}}, scalars::Vararg{CoDual{P}, 9}) where {P <: IEEEFloat}
    y, dy = arrayify(X_to)
    x, dx = arrayify(X_from)
    w, dw = arrayify(v)
    z1, dz1 = arrayify(e1)
    z2, dz2 = arrayify(e2_rho)
    drift, dt, a, κ, θ, σ, ρ, ρo, fl = map(primal, scalars)
    y_old, w_old, z1_saved, z2_saved = copy(y), copy(w), copy(z1), copy(z2)
    heston_step!(y, x, w, z1, z2, drift, dt, a, κ, θ, σ, ρ, ρo, fl)
    function heston_step_pb!!(::NoRData)
        scalar_adjoints = heston_step_adjoint!(dx, dw, dz1, dz2, dy, w_old, z1_saved, z2_saved, drift, dt, a, κ, θ, σ, ρ, ρo, fl)
        y .= y_old
        w .= w_old
        return NoRData(), NoRData(), NoRData(), NoRData(), NoRData(), NoRData(), scalar_adjoints...
    end
    return zero_fcodual(nothing), heston_step_pb!!
end

# lnm_step!: dest = x + drift - σ² h / 2 + √(σ² h) z with z = sign Z and the local variance σ²(t, x - carry) (σ2_0 at
# t = 0); the scalars are t, h, drift, carry, σ2_0 and the tuples η and logw (their tangents and adjoints are tuples).
# Forward: the tangent of σ² from its partial derivatives (lnm_variance_and_partials), then the tangent of the step.
# Reverse: the new column (restored) and the normals (redrawn) are saved; the old column x is read in the pullback,
# where it holds the same values (the steps after this one write other columns, and exp_paths! restores it first).
@is_primitive MinimalCtx Tuple{typeof(lnm_step!), FloatVector{P}, FloatVector{P}, Vector{P}, Integer, P, P, P, P, P, NTuple{N, P}, NTuple{N, P}} where {N, P <: IEEEFloat}
@muladd function Mooncake.frule!!(::Dual{typeof(lnm_step!)}, dest::Dual{<:FloatVector{P}}, src::Dual{<:FloatVector{P}}, Z::Dual{Vector{P}}, sign::Dual{<:Integer}, t::Dual{P}, h::Dual{P}, drift::Dual{P}, carry::Dual{P}, σ2_0::Dual{P}, η::Dual{NTuple{N, P}}, logw::Dual{NTuple{N, P}}) where {N, P <: IEEEFloat}
    y, dy = arrayify(dest)
    x, dx = arrayify(src)
    z, dz = arrayify(Z)
    sg = primal(sign)
    t_, h_, μ, c, s0, η_, l_ = primal(t), primal(h), primal(drift), primal(carry), primal(σ2_0), primal(η), primal(logw)
    dt_, dh_, dμ, dc, ds0, dη_, dl_ = tangent(t), tangent(h), tangent(drift), tangent(carry), tangent(σ2_0), tangent(η), tangent(logw)
    @inbounds for i in eachindex(y, x, z)
        σ2, py, pt, pη, pl = lnm_variance_and_partials(x[i], t_, c, s0, η_, l_)
        # tangent of the local variance: of σ2_0 at t = 0, else through ψ = x - carry, t, η and logw
        dσ2 = iszero(t_) ? ds0 : py * (dx[i] - dc) + pt * dt_ + sum(map(*, pη, dη_)) + sum(map(*, pl, dl_))
        zi = sg * z[i]
        sq = sqrt(σ2 * h_)
        q = zi * sq / (2 * σ2) - h_ / 2          # ∂y/∂σ²
        qh = zi * sq / (2 * h_) - σ2 / 2          # ∂y/∂h
        dy[i] = dx[i] + dμ + sg * sq * dz[i] + qh * dh_ + q * dσ2
        y[i] = lnm_euler(x[i], t_, h_, μ, zi, c, s0, η_, l_)
    end
    return zero_dual(nothing)
end
@muladd function Mooncake.rrule!!(::CoDual{typeof(lnm_step!)}, dest::CoDual{<:FloatVector{P}}, src::CoDual{<:FloatVector{P}}, Z::CoDual{Vector{P}}, sign::CoDual{<:Integer}, t::CoDual{P}, h::CoDual{P}, drift::CoDual{P}, carry::CoDual{P}, σ2_0::CoDual{P}, η::CoDual{NTuple{N, P}}, logw::CoDual{NTuple{N, P}}) where {N, P <: IEEEFloat}
    y, dy = arrayify(dest)
    x, dx = arrayify(src)
    z, dz = arrayify(Z)
    sg = primal(sign)
    t_, h_, μ, c, s0, η_, l_ = primal(t), primal(h), primal(drift), primal(carry), primal(σ2_0), primal(η), primal(logw)
    y_old, z_saved = copy(y), copy(z)
    lnm_step!(y, x, z, sg, t_, h_, μ, c, s0, η_, l_)
    function lnm_step_pb!!(::NoRData)
        scalar_adjoints = lnm_step_adjoint!(dx, dz, dy, x, z_saved, sg, t_, h_, μ, c, s0, η_, l_)
        y .= y_old
        return NoRData(), NoRData(), NoRData(), NoRData(), NoRData(), scalar_adjoints...
    end
    return zero_fcodual(nothing), lnm_step_pb!!
end

# add_jump_sizes!: X[path[k], step[k]:end] += sizes[k] (the jumps of Kou and Merton), in place. Linear in X and in the
# sizes: the forward rule applies the same kernel to the tangents. Reverse: nothing is saved, the adjoint reads only the
# indices; the pullback restores X by subtracting the sizes (exact up to rounding, and nothing reads X before the
# pullback of the step that wrote it).
@is_primitive MinimalCtx Tuple{typeof(add_jump_sizes!), Matrix{P}, Vector{Int32}, Vector{Int32}, Vector{P}} where {P <: IEEEFloat}
function Mooncake.frule!!(::Dual{typeof(add_jump_sizes!)}, X::Dual{Matrix{P}}, path::Dual{Vector{Int32}}, step::Dual{Vector{Int32}}, sizes::Dual{Vector{P}}) where {P <: IEEEFloat}
    x, dx = arrayify(X)
    s, ds = arrayify(sizes)
    add_jump_sizes!(x, primal(path), primal(step), s)
    add_jump_sizes!(dx, primal(path), primal(step), ds)
    return zero_dual(nothing)
end
function Mooncake.rrule!!(::CoDual{typeof(add_jump_sizes!)}, X::CoDual{Matrix{P}}, path::CoDual{Vector{Int32}}, step::CoDual{Vector{Int32}}, sizes::CoDual{Vector{P}}) where {P <: IEEEFloat}
    x, dx = arrayify(X)
    s, ds = arrayify(sizes)
    p, st = primal(path), primal(step)
    add_jump_sizes!(x, p, st, s)
    function add_jump_sizes_pb!!(::NoRData)
        add_jump_sizes_adjoint!(ds, dx, p, st)
        add_jump_sizes!(x, p, st, -s)
        return NoRData(), NoRData(), NoRData(), NoRData(), NoRData()
    end
    return zero_fcodual(nothing), add_jump_sizes_pb!!
end

# next_sobol_point!: the next point of a Sobol sequence and the normals of its first coordinates, random numbers with no
# derivative (#97). Sobol.next! bitcasts the integers of the sequence to floats, which Mooncake refuses on a
# differentiable vector, so the point is drawn by the primal and its tangent is zero. Reverse: the point and the buffer z
# are overwritten, so the adjoints of their old values are zero; the pullback restores them and the state of the sequence.
@is_primitive MinimalCtx Tuple{typeof(next_sobol_point!), Vector{P}, SobolSeq, Vector{P}} where {P <: IEEEFloat}
function Mooncake.frule!!(::Dual{typeof(next_sobol_point!)}, point::Dual{Vector{P}}, seq::Dual{<:SobolSeq}, z::Dual{Vector{P}}) where {P <: IEEEFloat}
    p, dp = arrayify(point)
    zz, dz = arrayify(z)
    next_sobol_point!(p, primal(seq), zz)
    fill!(dp, zero(P))
    fill!(dz, zero(P))
    return zero_dual(nothing)
end
function Mooncake.rrule!!(::CoDual{typeof(next_sobol_point!)}, point::CoDual{Vector{P}}, seq::CoDual{<:SobolSeq}, z::CoDual{Vector{P}}) where {P <: IEEEFloat}
    p, dp = arrayify(point)
    zz, dz = arrayify(z)
    s = primal(seq)
    p_old, z_old, x_old, b_old, n_old = copy(p), copy(zz), copy(s.x), copy(s.b), s.n
    next_sobol_point!(p, s, zz)
    function next_sobol_point_pb!!(::NoRData)
        copyto!(p, p_old)
        copyto!(zz, z_old)
        copyto!(s.x, x_old)
        copyto!(s.b, b_old)
        s.n = n_old
        fill!(dp, zero(P))
        fill!(dz, zero(P))
        return NoRData(), NoRData(), NoRData(), NoRData()
    end
    return zero_fcodual(nothing), next_sobol_point_pb!!
end

# draw_normals! on the host in Float32, a loop over blocks (D-037), which Mooncake would trace: no parameter and no derivative, as its own rules of
# randn!, which serve the other arrays. The adjoint of what the normals overwrite is zero.
@is_primitive MinimalCtx Tuple{typeof(draw_normals!), Vector{Float32}, MonteCarloConfiguration}
function Mooncake.frule!!(::Dual{typeof(draw_normals!)}, Z::Dual{Vector{Float32}}, mcBaseData::Dual{<:MonteCarloConfiguration})
    z, dz = arrayify(Z)
    draw_normals!(z, primal(mcBaseData))
    fill!(dz, 0)
    return Z
end
function Mooncake.rrule!!(::CoDual{typeof(draw_normals!)}, Z::CoDual{Vector{Float32}}, mcBaseData::CoDual{<:MonteCarloConfiguration})
    z, dz = arrayify(Z)
    z_old = copy(z)
    draw_normals!(z, primal(mcBaseData))
    function draw_normals_pb!!(::NoRData)
        fill!(dz, 0)
        copyto!(z, z_old)
        return NoRData(), NoRData(), zero_rdata(primal(mcBaseData))
    end
    return Z, draw_normals_pb!!
end

# draw_subordinator! and draw_subordinator: the increments of the gamma and inverse Gaussian subordinators, with the derivative of a
# draw at a fixed probability in the two parameters of the law (#159). Tracing the sampler would lose the derivative of its choices.
# Forward: dx = ∂x/∂p1 dp1 + ∂x/∂p2 dp2. Reverse: the adjoint reads the draws of the step, still in the buffer when the pullback runs;
# what they overwrote is saved only to be restored.
law_tangent(law) = Tuple(tangent(law).fields)
law_rdata(::L, a1, a2) where {P, L <: LawWithPartials{P}} = RData(NamedTuple{fieldnames(L)}((P(a1), P(a2))))
@is_primitive MinimalCtx Tuple{typeof(draw_subordinator!), Vector{P}, LawWithPartials{Q}, MonteCarloConfiguration} where {P <: IEEEFloat, Q <: IEEEFloat}
@muladd function Mooncake.frule!!(::Dual{typeof(draw_subordinator!)}, X::Dual{Vector{P}}, law::Dual{<:LawWithPartials{Q}}, mcBaseData::Dual{<:MonteCarloConfiguration}) where {P <: IEEEFloat, Q <: IEEEFloat}
    x, dx = arrayify(X)
    l = primal(law)
    dp1, dp2 = law_tangent(law)
    draw_subordinator!(x, l, primal(mcBaseData))
    # a law of constants: a gradient by directions has one direction in the law among many, and the partials cost more than the draws
    iszero(dp1) && iszero(dp2) && return (fill!(dx, zero(P)); X)
    @inbounds for i in eachindex(x, dx)
        d1, d2 = draw_partials(l, x[i])
        dx[i] = d1 * dp1 + d2 * dp2
    end
    return X
end
function Mooncake.rrule!!(::CoDual{typeof(draw_subordinator!)}, X::CoDual{Vector{P}}, law::CoDual{<:LawWithPartials{Q}}, mcBaseData::CoDual{<:MonteCarloConfiguration}) where {P <: IEEEFloat, Q <: IEEEFloat}
    x, dx = arrayify(X)
    l = primal(law)
    x_old = copy(x)
    draw_subordinator!(x, l, primal(mcBaseData))
    function draw_subordinator_pb!!(::NoRData)
        adjoints = draw_subordinator_adjoint!(dx, x, l)
        copyto!(x, x_old)
        return NoRData(), NoRData(), law_rdata(l, adjoints...), zero_rdata(primal(mcBaseData))
    end
    return X, draw_subordinator_pb!!
end
@is_primitive MinimalCtx Tuple{typeof(draw_subordinator), LawWithPartials{Q}, MonteCarloConfiguration} where {Q <: IEEEFloat}
@muladd function Mooncake.frule!!(::Dual{typeof(draw_subordinator)}, law::Dual{<:LawWithPartials{Q}}, mcBaseData::Dual{<:MonteCarloConfiguration}) where {Q <: IEEEFloat}
    x = draw_subordinator(primal(law), primal(mcBaseData))
    dp1, dp2 = law_tangent(law)
    iszero(dp1) && iszero(dp2) && return Dual(x, zero(x))
    d1, d2 = draw_partials(primal(law), x)
    return Dual(x, oftype(x, d1 * dp1 + d2 * dp2))
end
function Mooncake.rrule!!(::CoDual{typeof(draw_subordinator)}, law::CoDual{<:LawWithPartials{Q}}, mcBaseData::CoDual{<:MonteCarloConfiguration}) where {Q <: IEEEFloat}
    l = primal(law)
    x = draw_subordinator(l, primal(mcBaseData))
    function draw_subordinator_pb!!(x̄)
        return NoRData(), law_rdata(l, draw_adjoint(x̄, x, l)...), zero_rdata(primal(mcBaseData))
    end
    return zero_fcodual(x), draw_subordinator_pb!!
end

# The laws whose derivative is not known, and the draws of whole vectors from any other law, whose derivative in the law Mooncake takes
# as zero (its rules of rand!, randn! and randexp!): an error in forward mode, NaN in reverse mode, not a wrong number.
check_constant(law) = check_argument(iszero(Mooncake._dot(tangent(law), tangent(law))), UNKNOWN_DERIVATIVE)
function nan_adjoint!(law)
    adjoint = Mooncake._scale(NaN, Mooncake.zero_tangent(primal(law)))
    Mooncake.increment!!(tangent(law), Mooncake.fdata(adjoint))
    return Mooncake.rdata(adjoint)
end
@is_primitive MinimalCtx Tuple{typeof(unknown_derivative), Distribution}
Mooncake.frule!!(::Dual{typeof(unknown_derivative)}, law::Dual{<:Distribution}) = (check_constant(law); law)
function Mooncake.rrule!!(::CoDual{typeof(unknown_derivative)}, law::CoDual{<:Distribution})
    unknown_derivative_pb!!(_) = (NoRData(), nan_adjoint!(law))
    return law, unknown_derivative_pb!!
end
@is_primitive MinimalCtx Tuple{typeof(draw!), Any, Vector{P}, Distribution} where {P <: IEEEFloat}
function Mooncake.frule!!(::Dual{typeof(draw!)}, rng::Dual, X::Dual{Vector{P}}, law::Dual{<:Distribution}) where {P <: IEEEFloat}
    check_constant(law)
    draw!(primal(rng), primal(X), primal(law))
    fill!(tangent(X), zero(P))
    return X
end
function Mooncake.rrule!!(::CoDual{typeof(draw!)}, rng::CoDual, X::CoDual{Vector{P}}, law::CoDual{<:Distribution}) where {P <: IEEEFloat}
    x, dx = arrayify(X)
    x_old = copy(x)
    draw!(primal(rng), x, primal(law))
    function draw_pb!!(::NoRData)
        fill!(dx, zero(P))
        copyto!(x, x_old)
        return NoRData(), zero_rdata(primal(rng)), NoRData(), nan_adjoint!(law)
    end
    return X, draw_pb!!
end

end
