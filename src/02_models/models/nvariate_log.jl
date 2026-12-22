"""
    GaussianCopulaNVariateLogProcess(ρ, models...)
    GaussianCopulaNVariateLogProcess(models...)
    GaussianCopulaNVariateLogProcess(model_1, model_2, ρ₁₂)

Like [`GaussianCopulaNVariateProcess`](@ref), with the same limits, but the copula is applied to the log returns
``x ↦ S_0 e^x`` of the components. The copula of two variables does not change under increasing maps, so the two models
have the same law at each date; they differ only through the interpolation of the empirical quantiles, on prices there
and on log returns here (1e-4 on a basket call of 17.5 with 10 000 paths).

# Arguments
- `ρ`: symmetric positive definite correlation matrix, one row per model.
- `models`: the single name models of the components.
"""
struct GaussianCopulaNVariateLogProcess{num3 <: Number, numtype <: Number} <: NDimensionalMonteCarloProcess{numtype}
    models::Tuple{Vararg{BaseProcess}}
    rho::Matrix{num3}
    function GaussianCopulaNVariateLogProcess(rho::Matrix{num3}, models::BaseProcess...) where {num3 <: Number}
        check_correlation(rho, models)
        return new{num3, price_type(models..., num3)}(models, rho)
    end
    function GaussianCopulaNVariateLogProcess(models::BaseProcess...)
        len_ = length(models)
        return GaussianCopulaNVariateLogProcess(Matrix{Float64}(I, len_, len_), models...)
    end
    function GaussianCopulaNVariateLogProcess(model1::BaseProcess, model2::BaseProcess, rho::num3) where {num3 <: Number}
        corr_matrix_ = [one(rho) rho; rho one(rho)]
        return GaussianCopulaNVariateLogProcess(corr_matrix_, model1, model2)
    end
end

export GaussianCopulaNVariateLogProcess;

function simulate!(S_Total, mcProcess::GaussianCopulaNVariateLogProcess, unds::UnderlyingTuple, rfCurve::AbstractZeroRateCurve, mcBaseData::AbstractMonteCarloConfiguration, T::Number)
    Nsim = mcBaseData.Nsim
    Nstep = mcBaseData.Nstep
    check_maturity(T)

    ####Simulation
    ## Simulate
    len_ = length(mcProcess.models)

    @inbounds for i = 1:len_
        @views simulate!(S_Total[i], mcProcess.models[i], unds[i], rfCurve, mcBaseData, T)
    end

    rho = mcProcess.rho
    if (isdiag(rho))
        return
    end
    U_joint = Matrix{eltype(rho)}(undef, len_, Nsim)
    @inbounds for j = 1:Nstep
        gausscopulagen2!(U_joint, rho, mcBaseData)
        for i = 1:len_
            # the log returns of the date, one column at a time: the first column stays the spot
            @views tmp_ = S_Total[i][:, j+1]
            tmp_ .= log.(tmp_ ./ unds[i].S0)
            sort!(tmp_)
            @views tmp_ .= (unds[i].S0) .* exp.(Statistics.quantile(tmp_, U_joint[i, :]; sorted = true))
        end
    end

    ## Conclude
    return
end
