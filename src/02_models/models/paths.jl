using Sobol, StatsFuns
using FinancialToolbox: BranchFreeMath

# What the simulate! methods share, so that one body covers antithetic variates, constant and curve rates, and the
# devices: step_drifts handles the rates, path_sides the antithetic variates, and the arrays come from the mode
# (array_type): a device adds its method of array_type and, for the arrays of its own type, of draw_normals! and
# draw_subordinator!.

# The paths of X with the sign of their normal draws: all of them or, with antithetic variates, the two halves. The
# simulate! methods go through the sides with foreach, which unrolls the tuple: a for loop over it iterates with a
# Union{Nothing, Tuple} state, whose type Enzyme cannot prove.
path_sides(X, ::MonteCarloConfiguration) = ((X, Int8(1)),)

function path_sides(X, mcBaseData::MonteCarloConfiguration{<:AntitheticMC})
    Nsim_2 = div(mcBaseData.Nsim, 2)
    return ((view(X, 1:Nsim_2, :), Int8(1)), (view(X, (Nsim_2+1):mcBaseData.Nsim, :), Int8(-1)))
end

# The drift of each time step: a constant rate is one number, only a curve needs a vector
step_drifts(μ::Number, dt::Number, ::Integer) = μ * dt
step_drifts(μ::AbstractCurve, dt::Number, Nstep::Integer) = [incremental_integral(μ, (j - 1) * dt, dt) for j = 1:Nstep]
drift_of_step(drifts::Number, ::Integer) = drifts
drift_of_step(drifts::AbstractVector, j::Integer) = drifts[j]

draws_per_side(sides) = size(sides[1][1], 1)

# The two kernels most models spend their time in, as functions of their own so that the automatic differentiation
# extensions can give them a rule: Mooncake would otherwise record every element of the broadcasts.
# One step of a Brownian motion on all the paths (of one side): dest = src + drift + s Z
function bm_step!(dest, src, drift, s, Z)
    @muladd @. dest = src + drift + s * Z
    return nothing
end
# The prices from the log returns, in place: X = S0 exp(X)
function exp_paths!(X, S0)
    @. X = S0 * exp(X)
    return nothing
end
# On the host: Base's exp has branches, so that the loop computed one number at a time, half of a Black-Scholes simulation, and as slow in
# Float32 as in Float64. FinancialToolbox's exp has none (D-036). ivdep: X is read and written in place, and without it LLVM finds that the two
# overlap and takes the scalar loop.
function exp_paths!(X::Array{T}, S0) where {T <: Union{Float32, Float64}}
    @inbounds @simd ivdep for i in eachindex(X)
        X[i] = S0 * BranchFreeMath.exp(X[i])
    end
    return nothing
end

# The carry factors e^{∫₀ᵗ μ} at the Nstep + 1 times of the grid, one per column of the paths, on the device of the mode:
# the growth of the forward, used by the models defined around it (Bachelier, the shifted models)
function carry_factors(μ, mcBaseData::AbstractMonteCarloConfiguration, T::Number)
    Nstep = mcBaseData.Nstep
    factors = [exp(integral(μ, j * T / Nstep)) for j = 0:Nstep]
    return array_type(execution_mode(mcBaseData)){eltype(factors)}(factors)
end
# The paths of Bachelier from the arithmetic Brownian motion X, in place: X = (a + X) c, c the carry factors by column
function affine_carry!(X, a, c)
    @. X = (a + X) * $transpose(c)
    return nothing
end
# Add to the paths X the shift b times the carry factors c, by column
function add_carry!(X, b, c)
    @muladd @. X = X + b * $transpose(c)
    return nothing
end
# Add to the paths X the deterministic shift that starts at `shift` and grows like the forward
add_shift!(X, shift, μ, mcBaseData::AbstractMonteCarloConfiguration, T::Number) = add_carry!(X, shift, carry_factors(μ, mcBaseData, T))
# The array type of a mode: the CUDA extension adds CuArray for its modes
array_type(::AbstractMode) = Array
draw_buffer(mcBaseData::MonteCarloConfiguration, numtype, N::Integer) = array_type(mcBaseData.mode){numtype}(undef, N)
# The CUDA extension draws the normals of a CuArray from CURAND
draw_normals!(Z, mcBaseData::MonteCarloConfiguration) = fill_normals!(host_rng(mcBaseData), Z)
fill_normals!(rng::Random.AbstractRNG, Z) = randn!(rng, Z)
# Julia's randn! fills an Array{Float64} from the default generators with a method of its own, which draws all the random bits first, and any
# other array one Float64 number at a time: the normals of a Float32 simulation took 1.4 times those of a Float64 one. Here they are drawn in
# Float64 by blocks, which stay in the cache, and rounded (D-037).
const NORMALS_BLOCK = 2048
function fill_normals!(rng::Union{MersenneTwister, Xoshiro}, Z::Array{Float32})
    block = Vector{Float64}(undef, min(length(Z), NORMALS_BLOCK))
    for first = 1:NORMALS_BLOCK:length(Z)
        n = min(length(Z) - first + 1, NORMALS_BLOCK)
        copyto!(Z, first, randn!(rng, n == length(block) ? block : resize!(block, n)), 1, n)
    end
    return Z
end
# Scalar draws on the host (jump times and sizes). A draw carries no derivative, the parameters it is scaled by do: the
# Enzyme extension marks these functions inactive, since Enzyme cannot analyse the scalar draws of the MersenneTwister.
draw_uniform(mcBaseData::AbstractMonteCarloConfiguration) = rand(host_rng(mcBaseData))
draw_exponential(mcBaseData::AbstractMonteCarloConfiguration) = randexp(host_rng(mcBaseData))
draw_normal(mcBaseData::AbstractMonteCarloConfiguration) = randn(host_rng(mcBaseData))
# The subordinator increments of one step, from the laws of Distributions on the host. The CUDA extension draws the
# gamma and inverse Gaussian laws on the device, and any other law on the host and copies it. The derivatives in the parameters
# of the law are those of a draw at a fixed probability, not those of the sampler (#159, subordinator_partials.jl): for dual
# numbers here, for Mooncake and Enzyme in their rules of the two functions below.
draw_subordinator!(dt_s, subordinator_, mcBaseData::MonteCarloConfiguration) = draw!(host_rng(mcBaseData), dt_s, differentiable_law(subordinator_))
# One increment, for the Sobol paths, from what differentiable_law returns: it is called once, out of the loops
@inline draw_subordinator(subordinator_, mcBaseData::MonteCarloConfiguration) = draw(host_rng(mcBaseData), subordinator_)
# The same device draws with their partial derivatives in the two parameters of the law (CUDA extension), for the
# Mooncake rules of the GPU draws (#68).
function device_draws_and_partials! end

# The type of a Sobol sequence holds its dimension, known only at run time, so the paths are drawn behind a
# function barrier: path!(i, normals) fills the path i from the normals of its point of the sequence. Only the first
# `normals` coordinates are turned into normals, the others stay uniform (the jumps of Kou and Merton). path! and the
# number type are type parameters: Julia does not specialize on a Function or a Type only passed on (#104).
on_sobol_paths(path!::P, dimension::Integer, mcBaseData::MonteCarloConfiguration, ::Type{T}; normals::Integer = dimension) where {P, T} = sobol_paths!(path!, SobolSeq(dimension), Vector{T}(undef, dimension), normals, mcBaseData)

# Sobol.skip(seq, n) skips 2^m - 1 points, 2^m <= n + 1 < 2^(m + 1), by drawing every one of them: with n = Nstep * Nsim
# that was 32 times the points of the simulation, most of its time. After k points the state of the sequence has a closed
# form (the Gray code of k selects the direction numbers, every coordinate has its fixed point after bit floor(log2(k))),
# so the same state is set here in O(dimension * log2(k)), with the same points afterwards.
function sobol_skip!(seq::SobolSeq, n::Integer)
    n <= 0 && return seq
    k = (one(UInt64) << floor(Int, log2(n + 1))) - one(UInt64)
    k == 0 && return seq
    B = 63 - leading_zeros(k)
    gray = k ⊻ (k >> 1)
    for i in eachindex(seq.x)
        x = zero(UInt32)
        for c = 0:B
            if isodd(gray >> c)
                x ⊻= seq.m[i, c+1] << (B - c)
            end
        end
        seq.x[i] = x
        seq.b[i] = B
    end
    seq.n = k
    return seq
end

# The inverse normal CDF of the Sobol points (#96). StatsFuns' norminvcdf (-erfcinv(2p) √2) costs about 26 ns a value
# and branches on every one; Wichura's AS241 (PPND16, the algorithm of R's qnorm; Wichura, Applied Statistics 37, 1988)
# is a rational function of (p - 1/2)^2 on the central range |p - 1/2| <= 0.425, 85% of uniform points, and of
# sqrt(-log(min(p, 1 - p))) on the two tails. The central range is evaluated on every point in one vectorised pass, the
# tails are fixed in a second one: about 10 ns a value, within 4 ulps of the exact quantile (StatsFuns: 24). Float32
# points go through the Float64 formulas.
@inline function as241_central(p::Float64)
    q = p - 0.5
    r = @muladd 0.180625 - q * q
    num = evalpoly(r, (3.387132872796366608, 133.14166789178437745, 1971.5909503065514427, 13731.693765509461125, 45921.953931549871457, 67265.770927008700853, 33430.575583588128105, 2509.0809287301226727))
    den = evalpoly(r, (1.0, 42.313330701600911252, 687.1870074920579083, 5394.1960214247511077, 21213.794301586595867, 39307.89580009271061, 28729.085735721942674, 5226.495278852545925))
    return q * num / den
end
function as241_tail(p::Float64)
    q = p - 0.5
    r = sqrt(-log(q < 0 ? p : 1 - p))
    if r <= 5
        s = r - 1.6
        num = evalpoly(s, (1.42343711074968357734, 4.6303378461565452959, 5.7694972214606914055, 3.64784832476320460504, 1.27045825245236838258, 0.24178072517745061177, 0.0227238449892691845833, 7.7454501427834140764e-4))
        den = evalpoly(s, (1.0, 2.05319162663775882187, 1.6763848301838038494, 0.68976733498510000455, 0.14810397642748007459, 0.0151986665636164571966, 5.475938084995344946e-4, 1.05075007164441684324e-9))
    else
        s = r - 5
        num = evalpoly(s, (6.6579046435011037772, 5.4637849111641143699, 1.7848265399172913358, 0.29656057182850489123, 0.026532189526576123093, 0.0012426609473880784386, 2.71155556874348757815e-5, 2.01033439929228813265e-7))
        den = evalpoly(s, (1.0, 0.59983220655588793769, 0.13692988092273580531, 0.0148753612908506148525, 7.868691311456132591e-4, 1.8463183175100546818e-5, 1.4215117583164458887e-7, 2.04426310338993978564e-15))
    end
    val = num / den
    return q < 0 ? -val : val
end
is_central(p::Float64) = abs(p - 0.5) <= 0.425
# z = Φ⁻¹(u) elementwise; other number types keep StatsFuns
function normal_quantiles!(z::AbstractVector{T}, u::AbstractVector{T}) where {T <: Union{Float32, Float64}}
    @inbounds @simd for i in eachindex(z, u)
        z[i] = T(as241_central(Float64(u[i])))
    end
    @inbounds for i in eachindex(z, u)
        p = Float64(u[i])
        is_central(p) || (z[i] = T(as241_tail(p)))
    end
    return z
end
normal_quantiles!(z, u) = (@. z = normal_quantile(u))
# norminvcdf of a BigFloat never returns for some values: erfcinv of SpecialFunctions iterates without end (JuliaMath/SpecialFunctions.jl#557, open on
# 2027-01-02). The quantile in Float64 instead: its error, 1e-15, is far below that of a simulation.
normal_quantile(u) = norminvcdf(u)
normal_quantile(u::BigFloat) = BigFloat(norminvcdf(Float64(u)))

# The next point of the sequence, its first length(z) coordinates turned into normals (z is the buffer of the quantiles).
# Random numbers, with no derivative: the Mooncake extension has a rule for it, since Sobol.next! bitcasts its integers to
# floats, which Mooncake refuses on a differentiable vector (#97).
function next_sobol_point!(point, seq, z)
    next!(seq, point)
    normals = view(point, 1:length(z))
    copyto!(normals, normal_quantiles!(z, normals))
    return nothing
end

function sobol_paths!(path!, seq, point, Nnormals::Integer, mcBaseData::MonteCarloConfiguration)
    sobol_skip!(seq, mcBaseData.Nstep * mcBaseData.Nsim)
    z = similar(view(point, 1:Nnormals))
    for i = 1:mcBaseData.Nsim
        next_sobol_point!(point, seq, z)
        path!(i, point)
    end
    return
end
