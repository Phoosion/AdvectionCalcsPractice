module ode_methods

using LinearAlgebra: LinearAlgebra
using FiniteDifferences: FiniteDifferences

include("ode_calc.jl")
include("aux_methods.jl")

using .ode_calc: ode_calc
using .aux_methods: aux_methods


function ode_flow(
    f::Function,
    p::NamedTuple;
    solver_kwargs::NamedTuple=ode_calc.DIFF_EQ_DEFAULT_SOLVER_KWARGS
)::Function
    function flow(
        ic::Union{Vector{Float64},Vector{Vector{Float64}}},
        t::Union{Float64,Vector{Float64}}
    )
        !isempty(t) || throw(ArgumentError("t is empty!"))
        ode_calc.calc_cauchy_ode(
            f,
            ic,
            (0.0, t[end]),
            p;
            solver_kwargs=merge(solver_kwargs,
                (
                    # save_start=false,
                    save_everystep=false,
                    saveat=t
                )
            ),
            return_time=false
        )
    end
    return flow
end


function poincare_map(
    f::Function,
    ic::Vector{Vector{Float64}},
    p::NamedTuple,
    hyperplane::Function,
    n_points::Int;
    n_transient::Int=0,
    t_max::Float64=1e6,
    solver_kwargs::NamedTuple=ode_calc.DIFF_EQ_DEFAULT_SOLVER_KWARGS,
    return_time::Bool=false,
)
    return map(ode_calc.calc_poincare_map(
        f,
        ic,
        n_points+n_transient,
        hyperplane,
        p;
        solver_kwargs=solver_kwargs,
        return_time=return_time,
        t_max=t_max,
    )) do sol
        return sol[:, (1+n_transient):end]
    end
end

function poincare_map(
    f::Function,
    ic::Vector{Float64},
    p::NamedTuple,
    hyperplane::Function,
    n_points::Int;
    n_transient::Int=0,
    t_max::Float64=1e6,
    solver_kwargs::NamedTuple=ode_calc.DIFF_EQ_DEFAULT_SOLVER_KWARGS,
    return_time::Bool=false,
)
    return ode_calc.calc_poincare_map(
        f,
        ic,
        n_points+n_transient,
        hyperplane,
        p;
        solver_kwargs=solver_kwargs,
        return_time=return_time,
        t_max=t_max,
    )[:, (1+n_transient):end]
end


function phase_trajectory(
    flow::Function,
    ic::Union{Vector{Float64},Vector{Vector{Float64}}},
    t::Vector{Float64};
)
    return flow(ic, t)
end


# function ftle(
#     f::Function,
#     ic::Vector{Float64},
#     p::Vector{Float64},
#     dims::Int,
#     t_end::Float64,
#     solver_kwargs::NamedTuple;
#     parallel::Bool=false
# )
#     solver_kwargs = merge(
#         solver_kwargs,
#         (save_everystep=false, save_start=false, save_end=true),
#     )
#     E = vec(Matrix{Float64}(LinearAlgebra.I, dims, dims))
#     pertub_index = (length(ic)+1):(length(ic)+dims^2)
#     ic_pertub = [ic; E]
#     sol = ode_calc.calc_cauchy_ode(f, ic_pertub, (0, t_end), p, solver_kwargs)
#     lambda = map(eachcol(sol)) do x
#         M = reshape(x[pertub_index], dims, dims)
#         return log(LinearAlgebra.opnorm(M)) / t_end
#     end
#     return lambda
# end



function finite_diff_ftle(
    flow::Function,
    ic::Vector{Float64},
    t_end::Float64;
)
    delta = FiniteDifferences.jacobian(FiniteDifferences.central_fdm(2, 1), Base.Fix{2}(flow, t_end), ic)[1]
    lambda = log(LinearAlgebra.opnorm(delta)) / t_end
    return lambda
end

function finite_diff_ftle(
    flow::Function,
    ics::Vector{Vector{Float64}},
    t_end::Float64;
)
    solution(ic) = finite_diff_ftle(flow, ic, t_end;)
    ics_len = length(ics)
    return fetch.(map(enumerate(ics)) do (i, ic)
        ode_calc.@in_parallel_log(
            solution(ic),
            i,
            ics_len
        )
    end)

end



function recurrence_plot(
    flow::Function,
    ics::Union{Array{Vector{Float64}},Vector{Float64}},
    t::Vector{Float64},
    tol::Float64;
)
    trajectories = phase_trajectory(flow, ics, t)
    solution(trajectory) = aux_methods.recurrence_plot_from_data(trajectory, tol)
    sol_len = length(trajectories)
    return fetch.(map(enumerate(trajectories)) do (i, traj)
        ode_calc.@in_parallel_log(
            solution(traj),
            i,
            sol_len
        )
    end)

end


function recurrence_rate(
    flow::Function,
    ics::Union{Array{Vector{Float64}},Vector{Float64}},
    t::Vector{Float64},
    tol::Float64;
)
    trajectories = phase_trajectory(flow, ics, t)
    solution(trajectory) = aux_methods.recurrence_rate_from_data(trajectory, tol)
    sol_len = length(trajectories)
    return fetch.(map(enumerate(trajectories)) do (i, traj)
        ode_calc.@in_parallel_log(
            solution(traj),
            i,
            sol_len
        )
    end)
end


end
