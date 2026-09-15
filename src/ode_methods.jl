module ode_methods

# using LinearAlgebra: LinearAlgebra
# using FiniteDifferences: FiniteDifferences

include("ode_calc.jl")

using .ode_calc: ode_calc

# function _calc_method_in_parallel(method::Function, ics::Array{Array{Float64,1},1})
#     funcname = join(getproperty.(StackTraces.stacktrace()[1:2], :func), " ")
#     n = length(ics)
#     tasks = map(eachindex(ics)) do i
#         Threads.@spawn begin
#             Printf.@printf(
#                 "%s || thread %3i || %5i of %5i || %16s || start\n",
#                 funcname,
#                 Threads.threadid(),
#                 i,
#                 n,
#                 string(Dates.now())
#             )
#             solution = method(ics[i])
#             Printf.@printf(
#                 "%s || thread %3i || %5i of %5i || %16s ||   end\n",
#                 funcname,
#                 Threads.threadid(),
#                 i,
#                 n,
#                 string(Dates.now())
#             )
#             return solution
#         end
#     end
#     sol = fetch.(tasks)
#     return sol
# end

function phase_trajectory(
    f::Function,
    ic::Union{Array{Float64,1},Array{Array{Float64,1},1}},
    p::Union{NamedTuple,Array{NamedTuple,1}},
    t::Array{Float64,1};
    solver_kwargs::NamedTuple,
    parallel::Bool = false,
)
    !isempty(t) || throw(ArgumentError("t is empty!"))
    solver_kwargs = merge(solver_kwargs, (save_everystep = false, saveat = t))
    tspan = (0.0, t[end])
    return ode_calc.calc_ode(
        f,
        ic,
        tspan,
        p;
        solver_kwargs = solver_kwargs,
        return_time = false,
        parallel = parallel,
    )
end

function phase_trajectory(
    f::Function,
    ic::Union{Array{Float64,1},Array{Array{Float64,1},1}},
    p::Union{Array{Float64,1},Array{Array{Float64,1},1}},
    t::Float64;
    solver_kwargs::NamedTuple,
    parallel::Bool = false,
)
    solver_kwargs = merge(solver_kwargs, (save_everystep = false, saveat = t))
    tspan = (0, t)
    return ode_calc.calc_ode(
        f,
        ic,
        tspan,
        p;
        solver_kwargs = solver_kwargs,
        return_time = false,
        parallel = parallel,
    )
end

# function ftle(
#     f::Function,
#     ic::Array{Float64,1},
#     p::Array{Float64,1},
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
#     sol = ode_calc.calc_ode(f, ic_pertub, (0, t_end), p, solver_kwargs)
#     lambda = map(eachcol(sol)) do x
#         M = reshape(x[pertub_index], dims, dims)
#         return log(LinearAlgebra.opnorm(M)) / t_end
#     end
#     return lambda
# end

function _calc_finite_diff_ftle(
    flow::Function,
    x_0::Array{Float64,1},
    t_end::Float64,
)::Float64
    delta = FiniteDifferences.jacobian(FiniteDifferences.central_fdm(2, 1), flow, x_0)[1]
    lambda = log(LinearAlgebra.opnorm(delta)) / t_end
    return lambda
end

function _flow_function(
    f::Function,
    ic::Array{Float64,1},
    p::Array{Float64,1},
    t_end::Float64;
    solver_kwargs::NamedTuple,
    sol_axis::Union{Nothing,Array{Int,1}} = nothing,
)::Function
    return (x) -> ode_calc.calc_ode(
        f,
        setindex!(ic, x, sol_axis),
        (0, t_end),
        p;
        solver_kwargs = solver_kwargs,
        return_time = false,
    )[sol_axis]
end

function finite_diff_ftle(
    f::Function,
    ic::Array{Float64,1},
    p::Array{Float64,1},
    t_end::Float64;
    solver_kwargs::NamedTuple,
    sol_axis::Union{Nothing,Array{Int,1}} = nothing,
    parallel::Bool = false,
)
    solver_kwargs = merge(
        solver_kwargs,
        (save_everystep = false, save_start = false, save_end = true, saveat = [t_end]),
    )
    sol_axis = isnothing(sol_axis) ? eachindex(ic) : sol_axis
    flow =
        _flow_function(f, ic, p, t_end; solver_kwargs = solver_kwargs, sol_axis = sol_axis)
    x_0 = ic[sol_axis]
    return _calc_finite_diff_ftle(flow, x_0, t_end)
end

function finite_diff_ftle(
    f::Function,
    ics::Array{Array{Float64,1},1},
    p::Array{Float64,1},
    t_end::Float64,
    solver_kwargs::NamedTuple;
    sol_axis::Union{Nothing,Array{Int,1}} = nothing,
    parallel::Bool = false,
)
    solver_kwargs = merge(
        solver_kwargs,
        (save_everystep = false, save_start = false, save_end = true, saveat = t_end),
    )
    sol_axis = isnothing(sol_axis) ? eachindex(ic) : sol_axis
    flow_wrt_ic(ic) =
        _flow_function(f, ic, p, t_end; solver_kwargs = solver_kwargs, sol_axis = sol_axis)
    if parallel
        return fetch.(map(ics) do ic
            Threads.@spawn begin
                x_0 = ic[sol_axis]
                _calc_finite_diff_ftle(flow_wrt_ic(ic), x_0, t_end)
            end
        end)
    else
        return map(ics) do ic
            x_0 = ic[sol_axis]
            return _calc_finite_diff_ftle(flow_wrt_ic(ic), x_0, t_end)
        end
    end
end

function poincare_map(
    f::Function,
    ic::Array{Float64,1},
    p::Array{Float64,1},
    hyperplane::Function,
    npoints::Int;
    solver_kwargs::NamedTuple,
    return_time::Bool = false,
    parallel::Bool = false,
)
    return ode_calc.calc_poincare_map(
        f,
        ic,
        npoints,
        hyperplane,
        p;
        solver_kwargs = solver_kwargs,
        return_time = return_time,
        parallel = parallel,
    )
end

function recurrence_plot_from_data(u::Matrix{Float64}, tol::Float64)
    _u = eachcol(u)
    recurrence_plot = [LinearAlgebra.norm(x - y) < tol for x in _u, y in _u]
    return recurrence_plot
end

function recurrence_plot(
    f::Function,
    ic::Array{Float64,1},
    p::Array{Any,1},
    t::Array{Float64,1},
    tol::Float64;
    solver_kwargs::NamedTuple,
    axis::Union{Nothing,Array{Int,1}} = nothing,
    parallel::Bool,
)
    solver_kwargs = merge(
        solver_kwargs,
        (save_everystep = false, save_start = false, save_end = false, saveat = t),
    )
    axis = isnothing(axis) ? eachindex(ic) : axis
    sol = ode_calc.calc_ode(f, ic, (0, t[end]), p; solver_kwargs = solver_kwargs)[axis, :]
    return recurrence_plot_from_data(sol, tol)
end

function recurrence_plot(
    f::Function,
    ic::Union{Array{Array{Float64,1},1},Array{Float64,1}},
    p::Union{Array{Array{Any,1},1},Array{Any,1}},
    t::Array{Float64,1},
    tol::Float64;
    solver_kwargs::NamedTuple,
    axis::Union{Nothing,Array{Int,1}} = nothing,
    parallel::Bool,
)
    solver_kwargs = merge(
        solver_kwargs,
        (save_everystep = false, save_start = false, save_end = false, saveat = t),
    )
    axis = isnothing(axis) ? eachindex(ic) : axis
    sols = ode_calc.calc_ode(
        f,
        ic,
        (0, t[end]),
        p;
        solver_kwargs = solver_kwargs,
        parallel = parallel,
    )
    return map(sols) do sol
        return recurrence_plot_from_data(sol[axis, :], tol)
    end
end

function recurrence_rate(
    f::Function,
    ic::Array{Float64,1},
    p::Array{Any,1},
    t::Array{Float64,1},
    tol::Float64;
    solver_kwargs::NamedTuple,
    axis::Union{Nothing,Array{Int,1}} = nothing,
    parallel::Bool,
)
    n = lenght(t)
    rp = recurrence_plot(
        f,
        ic,
        p,
        t,
        tol;
        solver_kwargs = solver_kwargs,
        axis = axis,
        parallel = parallel,
    )
    rr = sum(rp) / n^2
    return rr
end

function recurrence_rate(
    f::Function,
    ic::Union{Array{Array{Float64,1},1},Array{Float64,1}},
    p::Union{Array{Array{Any,1},1},Array{Any,1}},
    t::Array{Float64,1},
    tol::Float64;
    solver_kwargs::NamedTuple,
    axis::Union{Nothing,Array{Int,1}} = nothing,
    parallel::Bool,
)
    n = lenght(t)
    rp = recurrence_plot(
        f,
        ic,
        p,
        t,
        tol;
        solver_kwargs = solver_kwargs,
        axis = axis,
        parallel = parallel,
    )
    rr = sum.(rp) ./ n^2
    return rr
end

end
