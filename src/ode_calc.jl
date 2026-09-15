module ode_calc

using Printf: Printf
using DifferentialEquations: DifferentialEquations as DE
using Dates: Dates

const DIFF_EQ_DEFAULT_SOLVER_KWARGS = (
    alg = DE.Vern9(),
    reltol = 1e-8,
    abstol = 1e-8,
    maxiters = 1e32,
    # adaptive=false,
    # dt=1e-1,
)

macro _in_parallel(ex)
    return quote
        Threads.@spawn begin
            Printf.@printf(
                "thread %3i || %16s || start\n",
                Threads.threadid(),
                string(Dates.now())
            )
            val = $ex
            Printf.@printf(
                "thread %3i || %16s ||   end\n",
                Threads.threadid(),
                string(Dates.now())
            )
            return val
        end
    end
end

function _poincare_map_callback(hyperplane::Function, npoints::Int)
    condition1!(u, t, integrator) = begin
        return hyperplane(u)
    end

    affect1!(integrator) = begin
        if (length(integrator.sol.u) % 20 == 0)
            Printf.@printf(
                "thread %2i || n_points = %5i || t = %.1f\n",
                Threads.threadid(),
                length(integrator.sol.u),
                integrator.sol.t[end]
            )
        end
        return nothing
    end
    condition2!(u, t, integrator) = length(integrator.sol.u) >= n_points
    affect2!(integrator) = DE.terminate!(integrator)

    cb1 = DE.ContinuousCallback(
        condition1!,
        affect1!,
        nothing;
        save_positions = (true, false),
    )
    cb2 = DE.DiscreteCallback(condition2!, affect2!; save_positions = (false, false))

    cbset = DE.CallbackSet(cb1, cb2)
    return cbset
end

function calc_ode(
    f::Function,
    ic::Array{Float64,1},
    tspan::Tuple{Float64,Float64},
    p::NamedTuple;
    solver_kwargs::NamedTuple = DEFAULT_SOLVER_KWARGS,
    return_time::Bool = false,
    parallel::Bool = false,
)
    prob = DE.ODEProblem(f, ic, tspan, p)
    sol = DE.solve(prob; solver_kwargs...)
    return return_time ? (sol.t, stack(sol.u)) : stack(sol.u)
end

function calc_ode(
    f::Function,
    ics::Array{Array{Float64,1},1},
    tspan::Tuple{Float64,Float64},
    p::NamedTuple;
    solver_kwargs::NamedTuple = DEFAULT_SOLVER_KWARGS,
    return_time::Bool = false,
    parallel::Bool = false,
)
    if parallel
        return fetch.(
            map(ics) do ic
                @_in_parallel calc_ode(
                    f,
                    ic,
                    tspan,
                    p,
                    solver_kwargs = solver_kwargs,
                    return_time = return_time,
                )
            end,
        )
    else
        return map(ics) do ic
            return calc_ode(
                f,
                ic,
                tspan,
                p;
                solver_kwargs = solver_kwargs,
                return_time = return_time,
            )
        end
    end
end

function calc_ode(
    f::Function,
    ic::Array{Float64,1},
    tspan::Tuple{Float64,Float64},
    ps::Array{NamedTuple,1};
    solver_kwargs::NamedTuple = DEFAULT_SOLVER_KWARGS,
    return_time::Bool = false,
    parallel::Bool = false,
)
    if parallel
        return fetch.(
            map(ps) do p
                @_in_parallel calc_ode(
                    f,
                    ic,
                    tspan,
                    p,
                    solver_kwargs = solver_kwargs,
                    return_time = return_time,
                )
            end,
        )
    else
        return map(ps) do p
            return calc_ode(
                f,
                ic,
                tspan,
                p;
                solver_kwargs = solver_kwargs,
                return_time = return_time,
            )
        end
    end
end

function calc_ode(
    f::Function,
    ics::Array{Array{Float64,1},1},
    tspan::Tuple{Float64,Float64},
    ps::Array{NamedTuple,1};
    solver_kwargs::NamedTuple = DEFAULT_SOLVER_KWARGS,
    return_time::Bool = false,
    parallel::Bool = false,
)
    if parallel
        return fetch.(
            stack(
                map(ics) do ic
                    map(ps) do p
                        @_in_parallel calc_ode(
                            f,
                            ic,
                            tspan,
                            p,
                            solver_kwargs = solver_kwargs,
                            return_time = return_time,
                        )
                    end
                end,
            ),
        )
    else
        return stack(
            map(ics) do ic
                map(ps) do p
                    return calc_ode(
                        f,
                        ic,
                        tspan,
                        p;
                        solver_kwargs = solver_kwargs,
                        return_time = return_time,
                    )
                end
            end,
        )
    end
end

function calc_poincare_map(
    f::Function,
    ic::Union{Array{Float64,1},Array{Array{Float64,1},1}},
    npoints::Int,
    hyperplane::Function,
    p::Union{NamedTuple,Array{NamedTuple,1}};
    solver_kwargs::NamedTuple = DEFAULT_SOLVER_KWARGS,
    return_time::Bool = false,
    parallel::Bool = false,
    t_max::Float64 = 1e6,
)
    solver_kwargs = merge(
        solver_kwargs,
        (
            reltol = 0,
            abstol = 1e-12,
            save_everystep = false,
            save_start = false,
            save_end = false,
            callback = _poincare_map_callback(hyperplane, npoints),
            maxiters = 1e32,
        ),
    )
    return calc_ode(
        f,
        ic,
        (0, t_max),
        p;
        solver_kwargs = solver_kwargs,
        return_time = return_time,
        parallel = parallel,
    )
end

end
