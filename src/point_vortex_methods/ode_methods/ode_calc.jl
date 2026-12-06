module ode_calc

using Printf: Printf
using DifferentialEquations: DifferentialEquations as DE
using Dates: Dates
# using MLStyle


const DIFF_EQ_DEFAULT_SOLVER_KWARGS = (
    alg=DE.Vern9(),
    reltol=1e-8,
    abstol=1e-8,
    maxiters=1e32,
    # adaptive=false,
    # dt=1e-1,
)



function _log_calc(k::Int, n::Int, message::String="")
    Printf.@printf(
        "thread %3i || %16s || %6i / %6i || %s\n",
        Threads.threadid(),
        string(Dates.now()),
        k, n,
        message
    )
    return nothing
end

function _log_calc(message::String="")
    Printf.@printf(
        "thread %3i || %16s || %s\n",
        Threads.threadid(),
        string(Dates.now()),
        message
    )
    return nothing
end

macro in_parallel_log(ex)
    return quote
        Threads.@spawn begin
            _log_calc("start")
            val = $(esc(ex))
            _log_calc("end")
            return val
        end
    end
end

macro in_parallel_log(ex, k, n)
    return quote
        Threads.@spawn begin
            _log_calc($(esc(k)), $(esc(n)), "start")
            val = $(esc(ex))
            _log_calc($(esc(k)), $(esc(n)), "end")
            return val
        end
    end
end


function _poincare_map_callback(hyperplane::Function, npoints::Int; log_flag::Bool=true)
    condition1!(u, t, integrator) = begin
        return hyperplane(u)
    end

    affect1!(integrator) = begin
        if log_flag && (length(integrator.sol.u) % 20 == 0)
            Printf.@printf(
                "thread %2i || n_points = %5i || t = %.1f\n",
                Threads.threadid(),
                length(integrator.sol.u),
                integrator.sol.t[end]
            )
        end
        return nothing
    end
    condition2!(u, t, integrator) = length(integrator.sol.u) >= npoints
    affect2!(integrator) = DE.terminate!(integrator)

    cb1 = DE.ContinuousCallback(
        condition1!,
        affect1!,
        nothing;
        save_positions=(true, false),
    )
    cb2 = DE.DiscreteCallback(condition2!, affect2!; save_positions=(false, false))

    cbset = DE.CallbackSet(cb1, cb2)
    return cbset
end

function calc_cauchy_ode(
    f::Function,
    ic::Vector{Float64},
    tspan::Tuple{Float64,Float64},
    p::NamedTuple;
    solver_kwargs::NamedTuple=DIFF_EQ_DEFAULT_SOLVER_KWARGS,
    return_time::Bool=false
)
    prob = DE.ODEProblem(f, ic, tspan, p)
    sol = DE.solve(prob; solver_kwargs...)
    return return_time ? (sol.t, stack(sol.u)) : stack(sol.u)
end

function calc_cauchy_ode(
    f::Function,
    ics::Vector{Vector{Float64}},
    tspan::Tuple{Float64,Float64},
    p::NamedTuple;
    solver_kwargs::NamedTuple=DIFF_EQ_DEFAULT_SOLVER_KWARGS,
    return_time::Bool=false
)
    solution(ic) = calc_cauchy_ode(
        f,
        ic,
        tspan,
        p,
        solver_kwargs=solver_kwargs,
        return_time=return_time,
    )
    ics_len = length(ics)
    return fetch.(
        map(enumerate(ics)) do (i, ic)
            @in_parallel_log(solution(ic), i, ics_len)
        end
    )

end

function calc_poincare_map(
    f::Function,
    ic::Union{Vector{Float64},Vector{Vector{Float64}}},
    npoints::Int,
    hyperplane::Function,
    p::Union{NamedTuple,Array{NamedTuple,1}};
    solver_kwargs::NamedTuple=DIFF_EQ_DEFAULT_SOLVER_KWARGS,
    return_time::Bool=false,
    t_max::Float64=1e10,
)
    solver_kwargs = merge(
        solver_kwargs,
        (
            reltol=0,
            abstol=1e-12,
            save_everystep=false,
            save_start=false,
            save_end=false,
            callback=_poincare_map_callback(hyperplane, npoints, log_flag=isa(ic, Vector{Float64})),
            maxiters=1e32,
        ),
    )
    return calc_cauchy_ode(
        f,
        ic,
        (0.0, t_max),
        p;
        solver_kwargs=solver_kwargs,
        return_time=return_time,
    )
end

end
