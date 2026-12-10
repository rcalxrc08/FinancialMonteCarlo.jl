# Every metric of a surface, for every method: the smiles one after the other, the values concatenated in the order of
# flatview(surface.K) (#83). Over the indices, not a vector of smiles: Enzyme cannot tell the constant smiles stored in
# a vector from active memory. A method that can price all the quotes at once specializes these. args is a typed Vararg,
# so that the call per maturity is compiled for it (#104).
for metric in (:pricer, :variance, :confinter, :delta, :rho)
    @eval function $metric(mcProcess::BaseProcess, und::UnderlyingArg, rfCurve::AbstractZeroRateCurve, method::AbstractMethod, surface::AbstractSurface, args::Vararg{Any, N}) where {N}
        return reduce(vcat, [vec($metric(mcProcess, und, rfCurve, method, smile(surface, i), args...)) for i in eachindex(maturities(surface))])
    end
end
