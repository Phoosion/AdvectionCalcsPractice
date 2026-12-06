module aux_methods

using LinearAlgebra: LinearAlgebra

function recurrence_plot_from_data(u::Vector{Vector{Float64}}, tol::Float64)
    recurrence_plot = [LinearAlgebra.norm(x - y) < tol for x in u, y in u]
    return Float64.(recurrence_plot)
end

function recurrence_plot_from_data(u::Matrix{Float64}, tol::Float64)
    _u = eachcol(u)
    recurrence_plot = [LinearAlgebra.norm(x - y) < tol for x in _u, y in _u]
    return Float64.(recurrence_plot)
end


function recurrence_rate_from_data(u::Matrix{Float64}, tol::Float64)
    _u = eachcol(u)
    n = length(_u)
    recurrence_rate = sum([LinearAlgebra.norm(x - y) < tol for x in _u, y in _u]) / n^2
    return Float64(recurrence_rate)
end


function recurrence_rate_from_data(u::Vector{Vector{Float64}}, tol::Float64)
    n = length(u)
    recurrence_rate = sum([LinearAlgebra.norm(x - y) < tol for x in u, y in u]) / n^2
    return Float64(recurrence_rate)
end


end