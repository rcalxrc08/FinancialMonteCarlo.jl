# simulate! is in the StochasticDiffEq extension. The transform is a type parameter, so that its calls in simulate! are
# compiled for it (#104).
struct MonteCarloDiffEqModel{absdiffeqmodel, F <: Function} <: ScalarMonteCarloProcess{Float64}
    model::absdiffeqmodel
    final_trasform::F
    function MonteCarloDiffEqModel(model::absdiffeqmodel, final_trasform::F) where {absdiffeqmodel, F <: Function}
        return new{absdiffeqmodel, F}(model, final_trasform)
    end
end
MonteCarloDiffEqModel(model) = MonteCarloDiffEqModel(model, identity)

export MonteCarloDiffEqModel;
