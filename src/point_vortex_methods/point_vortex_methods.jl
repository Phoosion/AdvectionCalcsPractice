module point_vortex_methods

using LinearAlgebra: LinearAlgebra
using Printf: Printf

include("./ode_methods/ode_methods.jl")
include("./rhs/point_vortex_ode_rhs.jl")

using .ode_methods: ode_methods
using .point_vortex_ode_rhs: point_vortex_ode_rhs

function _make_ics_for_ode(
    vortex_ics::Vector{Tuple{Float64,Float64}},
    particle_ics::Vector{Tuple{Float64,Float64}},
)
    vortex_ics = vec(stack(collect.(vortex_ics)))
    ics = map(collect.(particle_ics)) do ic
        return [vortex_ics; ic]
    end
    return ics
end

function _make_vortex_sys_flow(p; solver_kwargs=(;))
    return ode_methods.ode_flow(
        point_vortex_ode_rhs.point_vortex_ode!,
        (p..., np=0);
        solver_kwargs=solver_kwargs
    )
end

function _make_vortex_particle_sys_flow(p; solver_kwargs=(;))
    full_flow = ode_methods.ode_flow(
        point_vortex_ode_rhs.point_vortex_particle_ode!,
        p;
        solver_kwargs=solver_kwargs,
        parallel=parallel
    )
    return full_flow
end

function _make_particle_sys_flow(vortex_ic, p; solver_kwargs=(;))
    (; nv, np) = p
    full_flow = ode_methods.ode_flow(
        point_vortex_ode_rhs.point_vortex_particle_ode!,
        (p..., np=1);
        solver_kwargs=solver_kwargs
    )
    function particle_flow(particle_ics::Vector{Vector{Float64}}, t)
        ics = map(collect.(particle_ics)) do ic
            return [vortex_ic; ic]
        end
        sols = full_flow(ics, t)
        return map(sols) do sol
            sol[(2nv+1):end, :]
        end
    end
    function particle_flow(particle_ics::Vector{Float64}, t)
        return full_flow([vortex_ic; particle_ics], t)[(2nv+1):end, :]
    end
    return particle_flow
end


function _make_particle_ld_flow(vortex_ic, p; solver_kwargs=(;))
    (; nv, np) = p
    full_flow = ode_methods.ode_flow(
        point_vortex_ode_rhs.point_vortex_particle_ld_ode!,
        (p..., np=1);
        solver_kwargs=solver_kwargs
    )
    function ld_flow(particle_ics::Vector{Vector{Float64}}, t)
        ics = map(collect.(particle_ics)) do ic
            return [vortex_ic; ic; 0]
        end
        sols = full_flow(ics, t)
        return map(sols) do sol
            sol[(2(nv+np)+1), end]
        end
    end
    function ld_flow(particle_ics::Vector{Float64}, t)
        return full_flow([vortex_ic; particle_ics; 0], t)[(2(nv+np)+1):end, end]
    end
    return ld_flow
end


function _make_particle_arclength_flow(vortex_ic, p; solver_kwargs=(;))
    (; nv, np) = p
    full_flow = ode_methods.ode_flow(
        point_vortex_ode_rhs.point_vortex_particle_arclength_ode!,
        (p..., np=1);
        solver_kwargs=solver_kwargs
    )
    function arclength_flow(particle_ics::Vector{Vector{Float64}}, t)
        ics = map(collect.(particle_ics)) do ic
            return [vortex_ic; ic; zeros(np)]
        end
        sols = full_flow(ics, t)
        return map(sols) do sol
            sol[(2(nv+np)+1):end, :]
        end
    end
    function arclength_flow(particle_ics::Vector{Float64}, t)
        return full_flow([vortex_ic; particle_ics; 0], t)[(2(nv+np)+1):end, :]
    end
    return arclength_flow
end

function _make_particle_average_distance_flow(vortex_ic, p; solver_kwargs=(;))
    (; nv, np) = p
    full_flow = ode_methods.ode_flow(
        point_vortex_ode_rhs.point_vortex_particle_avg_distance_ode!,
        (p..., np=1);
        solver_kwargs=solver_kwargs
    )
    function avg_distance_flow(particle_ics::Vector{Vector{Float64}}, t)
        ics = map(collect.(particle_ics)) do ic
            return [vortex_ic; ic; zeros(np); ic]
        end
        sols = full_flow(ics, t)
        return map(sols) do sol
            sol[(2(nv+np)+1), :]
        end
    end
    function arclength_flow(particle_ics::Vector{Float64}, t)
        return full_flow([vortex_ic; particle_ics; zeros(np); particle_ics], t)[(2(nv+np)+1):end, :]
    end
    return avg_distance_flow
end



function calc_vortex_solutions(
    ic::Vector{Tuple{Float64,Float64}},
    p::NamedTuple,
    t::Vector{Float64};
    solver_kwargs::NamedTuple=(;),
)
    (; nv) = p

    (length(ic) == nv) || throw(ArgumentError("nv != length(ic)"))
    !isempty(t) || throw(ArgumentError("t is empty!"))

    ic = vec(stack(collect.(ic)))
    vortex_flow = _make_vortex_sys_flow(p, solver_kwargs=solver_kwargs)
    vortex_sols = begin
        sol = ode_methods.phase_trajectory(vortex_flow, ic, t)
        map(i -> sol[(2i-1):2i, :], 1:nv)
    end
    return vortex_sols
end

function calc_vortex_poincare(
    ic::Vector{Tuple{Float64,Float64}},
    p::NamedTuple,
    hyperplane::Function,
    n_points::Int;
    t_max::Float64=1e6,
    solver_kwargs::NamedTuple,
    return_time::Bool=false,
)
    (; nv) = p
    (length(ic) == nv) || throw(ArgumentError("length(ic) != nv"))
    ic = vec(stack(collect.(ic)))
    return ode_methods.poincare_map(
        point_vortex_ode_rhs.point_vortex_ode!,
        ic,
        (p..., np=0),
        hyperplane,
        n_points;
        t_max=t_max,
        solver_kwargs=solver_kwargs,
        return_time=return_time,
        parallel=false,
    )
end


function calc_particle_solutions(
    vortex_ics::Vector{Tuple{Float64,Float64}},
    particle_ics::Vector{Tuple{Float64,Float64}},
    p::NamedTuple,
    t::Vector{Float64};
    solver_kwargs::NamedTuple,
)
    (; nv, np) = p
    (np == 1) || throw(ArgumentError("np != 1"))
    (length(vortex_ics) == nv) || throw(ArgumentError("length(ic) != nv"))
    !isempty(t) || throw(ArgumentError("t is empty!"))

    vortex_ics = vec(stack(collect.(vortex_ics)))
    particle_ics = collect.(particle_ics)
    particle_flow = _make_particle_sys_flow(
        vortex_ics,
        p,
        solver_kwargs=solver_kwargs
    )
    particle_sols = ode_methods.phase_trajectory(particle_flow, particle_ics, t)

    return particle_sols
end


function calc_particle_recurrence_plot(
    vortex_ics::Vector{Tuple{Float64,Float64}},
    particle_ics::Vector{Tuple{Float64,Float64}},
    p::NamedTuple,
    t::Vector{Float64},
    tol::Float64=1e-6;
    solver_kwargs::NamedTuple
)
    (; nv, np) = p
    ###
    (np == 1) || throw(ArgumentError("np != 1"))
    (length(vortex_ics) == nv) || throw(ArgumentError("length(ic) != 2nv"))
    ###
    vortex_ics = vec(stack(collect.(vortex_ics)))
    particle_ics = collect.(particle_ics)
    particle_flow = _make_particle_sys_flow(
        vortex_ics,
        p,
        solver_kwargs=solver_kwargs
    )
    return ode_methods.recurrence_plot(
        particle_flow,
        ics,
        t,
        tol
    )
end

function calc_particle_recurrence_rate(
    vortex_ics::Vector{Tuple{Float64,Float64}},
    particle_ics::Vector{Tuple{Float64,Float64}},
    p::NamedTuple,
    t::Vector{Float64},
    tol::Float64=1e-6;
    solver_kwargs::NamedTuple,
)
    (; nv, np) = p
    ###
    (np == 1) || throw(ArgumentError("np != 1"))
    (length(vortex_ics) == nv) || throw(ArgumentError("length(ic) != 2nv"))
    ###
    vortex_ics = vec(stack(collect.(vortex_ics)))
    particle_ics = collect.(particle_ics)
    particle_flow = _make_particle_sys_flow(
        vortex_ics,
        p,
        solver_kwargs=solver_kwargs
    )
    return ode_methods.recurrence_rate(
        particle_flow,
        ics,
        t,
        tol
    )
end

function calc_particle_recurrence_rate_wrt_vortex(
    vortex_ics::Vector{Tuple{Float64,Float64}},
    particle_ics::Vector{Tuple{Float64,Float64}},
    p::NamedTuple,
    t::Vector{Float64};
    tol::Float64=1e-1,
    solver_kwargs::NamedTuple,
)
    (; nv, np) = p
    ###
    (np == 1) || throw(ArgumentError("np != 1"))
    (length(vortex_ics) == nv) || throw(ArgumentError("length(ic) != 2nv"))
    ###
    vortex_sols = calc_vortex_solutions(vortex_ics, p, t, solver_kwargs=solver_kwargs)
    geom_center = sum(vortex_sols) ./ nv
    particle_sols_wrt_vortex = map(calc_particle_solutions(
        vortex_ics, particle_ics, p, t, solver_kwargs=solver_kwargs
    )) do solution
        solution - geom_center
    end
    rrs = map(particle_sols_wrt_vortex) do sol
        aux_methods.recurrence_plot_from_data(sol, tol)
    end
    return rrs
end



function calc_particle_poincare(
    vortex_ics::Vector{Tuple{Float64,Float64}},
    particle_ics::Vector{Tuple{Float64,Float64}},
    p::NamedTuple,
    hyperplane::Function,
    n_points::Int;
    t_max::Float64=1e6,
    solver_kwargs::NamedTuple,
    return_time::Bool=false
)
    (; nv, np) = p
    ###
    (np == 1) || throw(ArgumentError("np != 1"))
    (length(vortex_ics) == nv) || throw(ArgumentError("length(ic) != 2nv"))
    ###
    ics = _make_ics_for_ode(vortex_ics, particle_ics)
    sols = ode_methods.poincare_map(
        point_vortex_ode_rhs.point_vortex_particle_ode!,
        ics,
        p,
        hyperplane,
        n_points;
        t_max=t_max,
        solver_kwargs=solver_kwargs,
        return_time=return_time,
        parallel=parallel,
    )
    return map(sols) do sol
        return sol[(2nv+1):end, :]
    end
end



function calc_particle_finite_diff_ftle(
    vortex_ics::Vector{Tuple{Float64,Float64}},
    particle_ics::Vector{Tuple{Float64,Float64}},
    p::NamedTuple,
    t::Float64;
    solver_kwargs::NamedTuple,
)
    (; nv, np) = p
    ##
    (np == 1) || throw(ArgumentError("np != 1"))
    (length(vortex_ics) == nv) || throw(ArgumentError("length(ic) != nv"))
    ##
    vortex_ics = vec(stack(collect.(vortex_ics)))
    particle_ics = collect.(particle_ics)
    particle_flow = _make_particle_sys_flow(
        vortex_ics,
        p,
        solver_kwargs=solver_kwargs
    )
    return ode_methods.finite_diff_ftle(
        particle_flow,
        particle_ics,
        t;
    )
end

function calc_particle_ld(
    vortex_ics::Vector{Tuple{Float64,Float64}},
    particle_ics::Vector{Tuple{Float64,Float64}},
    p::NamedTuple,
    tau::Float64;
    solver_kwargs::NamedTuple,
)
    (; nv, np) = p
    ###
    (np == 1) || throw(ArgumentError("np != 1"))
    (length(vortex_ics) == nv) || throw(ArgumentError("length(ic) != nv"))
    ###
    vortex_ics = vec(stack(collect.(vortex_ics)))
    particle_ics = collect.(particle_ics)
    ld_flow = _make_particle_ld_flow(vortex_ics, p; solver_kwargs=solver_kwargs)
    _one_side_ld(tau) = ld_flow(particle_ics, tau)
    ld_forward = _one_side_ld(tau)
    ld_backward = _one_side_ld(-tau)
    return ld_forward .+ ld_backward
end

function calc_particle_distance(
    vortex_ics::Vector{Tuple{Float64,Float64}},
    particle_ics::Vector{Tuple{Float64,Float64}},
    p::NamedTuple,
    t::Float64;
    solver_kwargs::NamedTuple
)
    sols = calc_particle_solutions(
        vortex_ics,
        particle_ics,
        p,
        [0, t];
        solver_kwargs=solver_kwargs,
        parallel=parallel,
    )
    dist = map(sols) do sol
        x = eachcol(sol)
        return LinearAlgebra.norm(x[end] - x[begin])
    end
    return dist
end

function calc_particle_arclength(
    vortex_ics::Vector{Tuple{Float64,Float64}},
    particle_ics::Vector{Tuple{Float64,Float64}},
    p::NamedTuple,
    t::Float64;
    solver_kwargs::NamedTuple
)
    (; nv, np) = p
    ###
    (np == 1) || throw(ArgumentError("np != 1"))
    (length(vortex_ics) == nv) || throw(ArgumentError("length(ic) != nv"))
    ###
    vortex_ics = vec(stack(collect.(vortex_ics)))
    particle_ics = collect.(vortex_ics)
    flow = _make_particle_arclength_flow(vortex_ics, p, solver_kwargs=solver_kwargs)
    sols = flow(particle_ics, t)
    arclengths = map(sol -> sol[end], sols)
    return arclengths
end

function calc_particle_distance_arclength_ratio(
    vortex_ics::Vector{Tuple{Float64,Float64}},
    particle_ics::Vector{Tuple{Float64,Float64}},
    p::NamedTuple,
    t::Float64;
    solver_kwargs::NamedTuple
)
    (; nv, np) = p
    ###
    (np == 1) || throw(ArgumentError("np != 1"))
    (length(vortex_ics) == nv) || throw(ArgumentError("length(ic) != nv"))
    ###
    ics = _make_ics_for_ode(vortex_ics, particle_ics)
    ics = map(_make_ics_for_ode(vortex_ics, particle_ics)) do ic
        [ic; zeros(np)]
    end
    flow = ode_methods.ode_flow(
        point_vortex_ode_rhs.point_vortex_particle_arclength_ode!,
        p,
        solver_kwargs=solver_kwargs
    )
    sols = ode_methods.phase_trajectory(flow, ics, [0, t])
    dists = map(
        sol -> LinearAlgebra.norm(sol[(2(nv)+1):(2(nv)+2), end] - sol[(2(nv)+1):(2(nv)+2), begin]),
        sols
    )
    arclengths = map(sol -> sol[end, end], sols)
    ratios = map(zip(dists, arclengths)) do (x, y)
        return y != 0 ? x / y : 1
    end
    return ratios
end

# function calc_particle_distance_arclength_ratio(
#     vortex_ics::Vector{Tuple{Float64,Float64}},
#     particle_ics::Vector{Tuple{Float64,Float64}},
#     p::NamedTuple,
#     t::Float64;
#     solver_kwargs::NamedTuple,
#  
# )
#     dists = calc_particle_distance(
#         vortex_ics,
#         particle_ics,
#         p,
#         t;
#         solver_kwargs=solver_kwargs,
#         parallel=parallel,
#     )
#     arclengths = calc_particle_arclength(
#         vortex_ics,
#         particle_ics,
#         p,
#         t;
#         solver_kwargs=solver_kwargs,
#         parallel=parallel,
#     )
#     ratios = map(zip(dists, arclengths)) do (x, y)
#         return y != 0 ? x / y : 1
#     end
#     return ratios
# end

function calc_particle_average_distance(
    vortex_ics::Vector{Tuple{Float64,Float64}},
    particle_ics::Vector{Tuple{Float64,Float64}},
    p::NamedTuple,
    t::Float64;
    solver_kwargs::NamedTuple
)
    (; nv, np) = p
    ###
    (t != 0) || throw(ArgumentError("t == 0 !"))
    (np == 1) || throw(ArgumentError("np != 1"))
    (length(vortex_ics) == nv) || throw(ArgumentError("length(ic) != nv"))
    ###
    avg_distance_flow = _make_particle_average_distance_flow(vortex_ics, p, solver_kwargs=solver_kwargs)
    sols = avg_distance_flow(avg_distance_flow, collect.(particle_ics), t)
    avg_distance = sols ./ t
    return avg_distance
end

# function calc_particle_velocity_magnitude_field(
#     vortex_points::Vector{Tuple{Float64,Float64}},
#     particle_points::Vector{Tuple{Float64,Float64}},
#     p::NamedTuple,
# )
#     (; omega, alpha, beta) = p
#     vortex_x = getindex.(vortex_points, 1)
#     vortex_y = getindex.(vortex_points, 2)
#     field =
#         (x) -> LinearAlgebra.norm(
#             particle_velocity(x[1], x[2], vortex_x, vortex_y, omega, alpha, beta)
#         )
#     return map(field, particle_points)
# end
#
# function calc_particle_hamiltonian(
#     vortex_points::Vector{Tuple{Float64,Float64}},
#     particle_points::Vector{Tuple{Float64,Float64}},
#     p::NamedTuple,
# )
#     (; omega, alpha, beta) = p
#     vortex_x = getindex.(vortex_points, 1)
#     vortex_y = getindex.(vortex_points, 2)
#     field = (x) -> particle_hamiltonian(x[1], x[2], vortex_x, vortex_y, omega, alpha, beta)
#     return map(field, particle_points)
# end

end
