# Formulas of the documentation, generated with Symbolics at build time from the package: the martingale drifts of the
# Lévy models are the ones the simulations use (compute_drift), traced with symbolic parameters, and each one is checked
# numerically against the package before it is shown. Each function returns Markdown with display math, for an @eval
# block of the pages. The same approach as the formulas of FinancialFFT.jl and VibratoMonteCarlo.jl (docs/formulas.jl).
using Symbolics, Latexify, Markdown, FinancialMonteCarlo

# Symbolic parameters only: the constructors check their domain (σ > 0, ...), which a symbolic condition cannot decide.
FinancialMonteCarlo.check_domain(::Num, value, msg::AbstractString) = nothing

display_math(lines) = Markdown.parse(join(("```math\n$l\n```" for l in lines), "\n\n"))
# Latexify writes the names with an underscore in \mathtt: back to subscripts.
latex(e) = replace(latexify(e, env = :raw, mult_symbol = ""), "\\mathtt{\\lambda\\_p}" => "\\lambda_+", "\\mathtt{\\lambda\\_m}" => "\\lambda_-", "\\mathtt{\\mu\\_J}" => "\\mu_J", "\\mathtt{\\sigma\\_J}" => "\\sigma_J")

@variables σ λ μ_J σ_J p λ_p λ_m θ κ
# ψ(1) = log E[e^{L_1}] of the driftless Lévy part L: the drift of the log price is μ_t - ψ(1), as in the simulations
# (fa_drift for the jump diffusions, compute_drift alone for the subordinated Brownian motions).
correction(m::BlackScholesProcess) = m.σ^2 / 2
correction(m::Union{MertonProcess, KouProcess}) = m.σ^2 / 2 + m.λ * FinancialMonteCarlo.compute_drift(m)
correction(m::Union{VarianceGammaProcess, NormalInverseGaussianProcess}) = FinancialMonteCarlo.compute_drift(m)
const levy = ((name = "Black–Scholes", symbolic = BlackScholesProcess(σ), numeric = BlackScholesProcess(0.2)), (name = "Merton", symbolic = MertonProcess(σ, λ, μ_J, σ_J), numeric = MertonProcess(0.2, 0.5, -0.1, 0.15)), (name = "Kou", symbolic = KouProcess(σ, λ, p, λ_p, λ_m), numeric = KouProcess(0.2, 1.0, 0.4, 10.0, 5.0)), (name = "Variance Gamma", symbolic = VarianceGammaProcess(σ, θ, κ), numeric = VarianceGammaProcess(0.2, -0.15, 0.2)), (name = "Normal Inverse Gaussian", symbolic = NormalInverseGaussianProcess(σ, θ, κ), numeric = NormalInverseGaussianProcess(0.2, -0.1, 0.2)))
function at_numeric(e, model, symbolic)
    values = Dict(getfield(symbolic, n) => getfield(model, n) for n in fieldnames(typeof(model)) if getfield(symbolic, n) isa Num)
    # substitute does not fold exp, log and sqrt of constants: the expression it leaves is evaluated
    return Core.eval(@__MODULE__, Symbolics.toexpr(substitute(e, values)))
end
function martingale_drifts()
    lines = map(levy) do m
        ω = correction(m.symbolic)
        @assert isapprox(at_numeric(ω, m.numeric, m.symbolic), correction(m.numeric); rtol = 1e-13) "ψ(1) of $(m.name)"
        "\\psi_{\\text{$(m.name)}}(1) = " * latex(ω)
    end
    return display_math(lines)
end
