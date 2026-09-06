module point_vortex_methods

using Printf: Printf

include("methods.jl")
include("point_vortex_ode_rhs.jl")
include("structs.jl")

using .methods: methods
using .point_vortex_ode_rhs: point_vortex_ode_rhs

function _make_ics_for_ode(
    vortex_ics::Array{Tuple{Float64,Float64},1},
    particle_ics::Array{Tuple{Float64,Float64},1},
)
    vortex_ics = vec(stack(collect.(vortex_ics)))
    ics = map(collect.(particle_ics)) do ic
        return [vortex_ics; ic]
    end
    return ics
end

function _make_ode_parameters(
    ode_system_parameters::Union{PointVortexODEParameters,PointVortexParticleODEParameters}
)
    return (
        ode_system_parameters.parameters...,
        nv=length(ode_system_parameters.vortex_ics),
        np=1,
    )
end

function calc_vortex_solutions(
    ode_parameters::PointVortexODEParameters; solver_kwargs::NamedTuple
)
    solutions = calc_vortex_solutions(
        ode_system_parameters.vortex_ic,
        _make_ode_parameters(ode_system_parameters),
        ode_system_parameters.timesteps;
        solver_kwargs::NamedTuple,
        parallel::Bool=false,
    )
    return PointVortexSolution(;
        initial_parameters=ode_system_parameters, vortex_solutions=solutions
    )
end

function calc_vortex_solutions(
    ic::Array{Tuple{Float64,Float64},1},
    p::NamedTuple,
    t::Array{Float64,1};
    solver_kwargs::NamedTuple,
    parallel::Bool=false,
)
    (; nv) = p

    (length(ic) == nv) || throw(ArgumentError("nv != length(ic)"))
    !isempty(t) || throw(ArgumentError("t is empty!"))

    ic = vec(stack(collect.(ic)))
    vortex_sols = begin
        sol = methods.phase_trajectory(
            point_vortex_ode_rhs.point_vortex_ode!,
            ic,
            collect((p..., np=0)),
            t;
            solver_kwargs=solver_kwargs,
            parallel=false,
        )
        map(i -> sol[(2i - 1):2i, :], 1:nv)
    end
    return vortex_sols
end

function calc_vortex_solutions(
    ics::Array{Array{Tuple{Float64,Float64},1}},
    p::NamedTuple,
    t::Array{Float64,1};
    solver_kwargs::NamedTuple,
    parallel::Bool=false,
)
    (; nv) = p
    !isempty(t) || throw(ArgumentError("t is empty!"))

    ics = map(ics) do ic
        (length(ic) == nv) || throw(ArgumentError("nv != length(ic)"))
        return vec(stack(collect.(ic)))
    end
    vortex_sols = begin
        sol = methods.phase_trajectory(
            point_vortex_ode_rhs.point_vortex_ode!,
            ics,
            collect((p..., np=0)),
            t;
            solver_kwargs=solver_kwargs,
            parallel=parallel,
        )
        map(sols) do sol
            return map(i -> sol[(2i - 1):2i, :], 1:nv)
        end
    end
    return vortex_sols
end

function calc_vortex_solutions(
    ic::Array{Tuple{Float64,Float64},1},
    ps::Array{NamedTuple,1},
    t::Array{Float64,1};
    solver_kwargs::NamedTuple,
    parallel::Bool=false,
)
    !isempty(t) || throw(ArgumentError("t is empty!"))

    ic = vec(stack(collect.(ic)))
    ps = map(ps) do p
        (; nv) = p
        (length(ic) == nv) || throw(ArgumentError("nv != length(ic)"))
        return collect((p..., np=0))
    end
    vortex_sols = begin
        sols = methods.phase_trajectory(
            point_vortex_ode_rhs.point_vortex_ode!,
            ic,
            ps,
            t;
            solver_kwargs=solver_kwargs,
            parallel=parallel,
        )
        map(sols) do sol
            return map(i -> sol[(2i - 1):2i, :], 1:nv)
        end
    end
    return vortex_sols
end

function calc_vortex_recurrence_plot(
    ode_parameters::PointVortexODEParameters,
    tol::Float64=1e-6;
    axis::Array{Int,1}=[1, 2],
    solver_kwargs::NamedTuple,
    parallel::Bool=false,
)
    solution = calc_vortex_recurrence_plot(
        ode_system_parameters.vortex_ic,
        _make_ode_parameters(ode_system_parameters),
        ode_system_parameters.timesteps;
        tol=tol,
        axis=axis,
        solver_kwargs=solver_kwargs,
        parallel::Bool=false,
    )
    return PointVortexRecurrencePlot(;
        initial_parameters=ode_system_parameters, solution=solution, tol=tol, axis=axis
    )
end

function calc_vortex_recurrence_plot(
    ic::Array{Tuple{Float64,Float64},1},
    p::NamedTuple,
    t::Array{Float64,1},
    tol::Float64=1e-6;
    axis::Array{Int,1}=[1, 2],
    solver_kwargs::NamedTuple,
    parallel::Bool=false,
)
    (; nv, np) = p
    !isempty(t) || throw(ArgumentError("t is empty!"))
    (np == 0) || throw(ArgumentError("np != 0"))
    (length(ic) == nv) || throw(ArgumentError("length(ic) != nv"))
    (axis == [1, 2] || axis == [1] || axis == [2]) || throw(ArgumentError("Invalid axis"))

    ic = vec(stack(collect.(ic)))
    return methods.recurrence_plot(
        point_vortex_ode_rhs.point_vortex_ode!,
        ic,
        p,
        t,
        tol;
        axis=axis,
        solver_kwargs=solver_kwargs,
        parallel=false,
    )
end

function calc_vortex_recurrence_plot(
    ic::Array{Tuple{Float64,Float64},1},
    p::NamedTuple,
    t::Array{Floa64,1},
    tol::Float64=1e-6;
    axis::Array{Int,1}=[1, 2],
    solver_kwargs::NamedTuple,
    parallel::Bool=false,
)
    (; nv, np) = p

    !isempty(t) || throw(ArgumentError("t is empty!"))
    (np == 0) || throw(ArgumentError("np != 0"))
    (length(ic) == nv) || throw(ArgumentError("length(ic) != nv"))
    (axis == [1] || axis == [2] || axis == [1, 2]) || throw(ArgumentError("Invalid axis"))
    ic = vec(stack(collect.(ic)))
    return methods.recurrence_plot(
        point_vortex_ode_rhs.point_vortex_ode!,
        ic,
        p,
        t,
        tol;
        axis=axis,
        solver_kwargs=solver_kwargs,
        parallel=false,
    )
end

function calc_particle_recurrence_plot(
    vortex_ics::Array{Tuple{Float64,Float64},1},
    particle_ics::Array{Tuple{Float64,Float64},1},
    p::NamedTuple,
    t::Array{Float64,1},
    tol::Float64=1e-6;
    axis::Array{Int,1}=[1, 2],
    solver_kwargs::NamedTuple,
    parallel::Bool=false,
)
    (; nv, np) = p
    ###
    (np == 1) || throw(ArgumentError("np != 1"))
    (length(vortex_ics) == nv) || throw(ArgumentError("length(ic) != 2nv"))
    (axis == [1, 2] || axis == [1] || axis == [2]) || throw(ArgumentError("Invalid axis"))
    ###
    ics = _make_ics_for_ode(vortex_ics, particle_ics)
    return methods.recurrence_plot(
        point_vortex_ode_rhs.point_vortex_ode!,
        ics,
        p,
        t,
        tol;
        axis=(axis .+ 2nv),
        solver_kwargs=solver_kwargs,
        parallel=parallel,
    )
end

function calc_particle_recurrence_rate(
    ode_parameters::PointVortexParticleODEParameters,
    tol::Float64=1e-6;
    axis::Array{Int,1}=[1, 2],
    solver_kwargs::NamedTuple,
    parallel::Bool=false,
)
    solution = calc_particle_recurrence_rate(
        ode_parameters.vortex_ic,
        ode_parameters.particle_ic,
        _make_ode_parameters(ode_parameters),
        ode_parameters.timesteps;
        tol=tol,
        axis=axos,
        solver_kwargs=solver_kwargs,
        parallel=parallel,
    )
    return PointVortexParticleRecurrenceRate(;
        initial_parameters=ode_parameters, solutions=solution, tol=tol, axis=axis
    )
end

function calc_particle_recurrence_rate(
    vortex_ics::Array{Tuple{Float64,Float64},1},
    particle_ics::Array{Tuple{Float64,Float64},1},
    p::NamedTuple,
    t::Array{Float64},
    tol::Float64=1e-6;
    axis::Array{Int,1}=[1, 2],
    solver_kwargs::NamedTuple,
    parallel::Bool=false,
)
    (; nv, np) = p
    ###
    (np == 1) || throw(ArgumentError("np != 1"))
    (length(vortex_ics) == nv) || throw(ArgumentError("length(ic) != 2nv"))
    (axis == [1, 2] || axis == [1] || axis == [2]) || throw(ArgumentError("Invalid axis"))
    ###
    ics = _make_ics_for_ode(vortex_ics, particle_ics)
    return methods.recurrence_plot(
        point_vortex_ode_rhs.point_vortex_ode!,
        ics,
        p,
        t,
        tol;
        axis=(axis .+ 2nv),
        solver_kwargs=solver_kwargs,
        parallel=parallel,
    )
end

function calc_vortex_poincare(
    ic::Array{Tuple{Float64,Float64},1},
    p::NamedTuple,
    hyperplane::Function,
    n_points::Int;
    t_max::Float64=1e6,
    solver_kwargs::NamedTuple,
    return_time::Bool=false,
    parallel::Bool=false,
)
    (; nv) = p
    (length(ic) == nv) || throw(ArgumentError("length(ic) != nv"))
    ic = vec(stack(collect.(ic)))
    return methods.poincare_map(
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

function calc_vortex_particle_poincare(
    ode_parameters::PointVortexParticleODEParameters,
    hyperplane::Function,
    n_points::Int;
    t_max::Float64=1e6,
    solver_kwargs::NamedTuple,
    return_time::Bool=false,
    parallel::Bool=false,
)
    solution = calc_vortex_particle_poincare(
        ode_parameters.vortex_ic,
        ode_parameters.particle_ic,
        _make_ode_parameters(ode_parameters);
        hyperplane=hyperplane,
        n_points=n_points,
        t_max=t_max,
        solver_kwargs=solver_kwargs,
        return_time=return_time,
        parallel=paralle,
    )
    return ParticlePoincareMapSolution(;
        initial_parameters=ode_parameters,
        poincare_maps=solution,
        hyperplane=hyperplane,
        n_points=n_points,
    )
end

function calc_vortex_particle_poincare(
    vortex_ics::Array{Tuple{Float64,Float64},1},
    particle_ics::Array{Tuple{Float64,Float64},1},
    p::NamedTuple,
    hyperplane::Function,
    n_points::Int;
    t_max::Float64=1e6,
    solver_kwargs::NamedTuple,
    return_time::Bool=false,
    parallel::Bool=false,
)
    (; nv, np) = p
    ###
    (np == 1) || throw(ArgumentError("np != 1"))
    (length(vortex_ics) == nv) || throw(ArgumentError("length(ic) != 2nv"))
    (axis == [1, 2] || axis == [1] || axis == [2]) || throw(ArgumentError("Invalid axis"))
    ###
    ics = _make_ics_for_ode(vortex_ics, particle_ics)
    return methods.poincare_map(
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
end

function calc_particle_solutions(
    ode_parameters::PointVortexParticleODEParameters;
    solver_kwargs::NamedTuple,
    parallel::Bool=false,
)
    vortex_solutions = calc_vortex_solutions(
        ode_system_parameters.vortex_ic,
        _make_ode_parameters(ode_system_parameters),
        ode_system_parameters.timesteps;
        solver_kwargs=solver_kwargs,
        parallel=false,
    )
    particle_solution = calc_particle_solutions(
        ode_parameters.vortex_ic,
        ode_parameters.particle_ic,
        _make_ode_parameters(ode_parameters),
        ode_parameters.timesteps;
        solver_kwargs=solver_kwargs,
        parallel=parallel,
    )
    return PointVortexParticleSolution(;
        initial_parameters=ode_parameters,
        vortex_solutions=vortex_solutions,
        particle_solutions=particle_solution,
    )
end

function calc_particle_solutions(
    vortex_ics::Array{Tuple{Float64,Float64},1},
    particle_ics::Array{Tuple{Float64,Float64},1},
    p::NamedTuple,
    t::Array{Float64,1};
    solver_kwargs::NamedTuple,
    parallel::Bool=false,
)
    (; nv, np) = p
    (np == 1) || throw(ArgumentError("np != 1"))
    (length(vortex_ics) == nv) || throw(ArgumentError("length(ic) != nv"))
    !isempty(t) || throw(ArgumentError("t is empty!"))

    ics = _make_ics_for_ode(vortex_ics, particle_ics)
    particle_sols = begin
        sols = methods.phase_trajectory(
            point_vortex_ode_rhs.point_vortex_particle_ode!,
            ic,
            p,
            t;
            solver_kwargs=solver_kwargs,
            parallel=parallel,
        )
        map(sols) do sol
            return sol[(2nv + 1):end, :]
        end
    end
    return particle_sols
end

function calc_particle_finite_diff_ftle(
    ode_parameters::PointVortexParticleODEParameters,
    t::Float64;
    solver_kwargs::NamedTuple,
    parallel::Bool=false,
)
    solution = calc_particle_finite_diff_ftle(
        ode_parameters.vortex_ic,
        ode_parameters.particle_ic,
        _make_ode_parameters(ode_parameters),
        t;
        solver_kwargs=solver_kwargs,
        parallel=parallel,
    )
    return ParticleFTLEField(; initial_parameters=ode_parameters, solution=solution, t=t)
end

function calc_particle_finite_diff_ftle(
    vortex_ics::Array{Tuple{Float64,Float64},1},
    particle_ics::Array{Tuple{Float64,Float64},1},
    p::NamedTuple,
    t::Float64;
    solver_kwargs::NamedTuple,
    parallel::Bool=false,
)
    (; nv, np) = p
    ##
    (np == 1) || throw(ArgumentError("np != 1"))
    (length(vortex_ics) == nv) || throw(ArgumentError("length(ic) != nv"))
    ##
    ics = _make_ics_for_ode(vortex_ics, particle_ics)
    return methods.finite_diff_ftle(
        point_vortex_ode_rhs.point_vortex_tangent_ode!,
        ics,
        p,
        t;
        solver_kwargs=solver_kwargs,
        sol_axis=[1, 2] .+ 2nv,
    )
end

function calc_particle_ld(
    ode_parameters::PointVortexParticleODEParameters,
    tau::Float64;
    solver_kwargs::NamedTuple,
    parallel::Bool=false,
)
    solution = calc_particle_ld(
        ode_parameters.vortex_ic,
        ode_parameters.particle_ic,
        _make_ode_parameters(ode_parameters),
        tau;
        solver_kwargs=solver_kwargs,
        parallel=parallel,
    )

    return ParticleLDField(; initial_parameters=ode_parameters, solution=solution, tau=tau)
end

function calc_particle_ld(
    vortex_ics::Array{Tuple{Float64,Float64},1},
    particle_ics::Array{Tuple{Float64,Float64},1},
    p::NamedTuple,
    tau::Float64;
    solver_kwargs::NamedTuple,
    parallel::Bool=false,
)
    (; nv, np) = p
    ###
    (np == 1) || throw(ArgumentError("np != 1"))
    (length(vortex_ics) == nv) || throw(ArgumentError("length(ic) != nv"))
    ###
    ics = _make_ics_for_ode(vortex_ics, particle_ics)
    _one_side_ld(tau) = map(
        methods.phase_trajectory(
            point_vortex_ode_rhs.point_vortex_particle_ld_ode!,
            ics,
            p,
            [tau];
            solver_kwargs=solver_kwargs,
            parallel=parallel,
        ),
    ) do sol
        return sol[(2(nv + np) + 1):(2(nv + np) + np), :]
    end
    ld_forward = _one_side_ld(tau)
    ld_backward = _one_side_ld(-tau)
    return ld_forward .+ ld_backward
end

function calc_particle_distance(
    ode_parameters::PointVortexParticleODEParameters,
    t::Float64;
    solver_kwargs::NamedTuple,
    parallel::Bool=false,
)
    solution = calc_particle_distance(
        ode_parameters.vortex_ic,
        ode_parameters.particle_ic,
        _make_ode_parameters(ode_parameters),
        t;
        solver_kwargs=solver_kwargs,
        parallel=parallel,
    )
    return ParticleDistanceField(;
        initial_parameters=ode_parameters, solution=solution, t=t
    )
end

function calc_particle_distance(
    vortex_ics::Array{Tuple{Float64,Float64},1},
    particle_ics::Array{Tuple{Float64,Float64},1},
    p::NamedTuple,
    t::Float64;
    solver_kwargs::NamedTuple,
    parallel::Bool=false,
)
    sols = calc_particle_solutions(
        vortex_ics, particle_ics, p, [0, t]; solver_kwargs=solver_kwargs, parallel=parallel
    )
    dist = map(sols) do sol
        x = eachcol(sol)
        return LinearAlgebra.norm(x[end] - x[begin])
    end
    return dist
end

function calc_particle_arclength(
    ode_parameters::PointVortexParticleODEParameters,
    t::Float64;
    solver_kwargs::NamedTuple,
    parallel::bool=false,
)
    solution = calc_particle_arclength(
        ode_parameters.vortex_ic,
        ode_parameters.particle_ic,
        _make_ode_parameters(ode_parameters),
        t;
        solver_kwargs=solver_kwargs,
        parallel=parallel,
    )
    return ParticleArclengthField(;
        initial_parameters=ode_parameters, solution=solution, t=t
    )
end

function calc_particle_arclength(
    vortex_ics::Array{Tuple{Float64,Float64},1},
    particle_ics::Array{Tuple{Float64,Float64},1},
    p::NamedTuple,
    t::Float64;
    solver_kwargs::NamedTuple,
    parallel::bool=false,
)
    (; np) = p
    ###
    (np == 1) || throw(ArgumentError("np != 1"))
    (length(vortex_ics) == nv) || throw(ArgumentError("length(ic) != nv"))
    ###
    ics = _make_ics_for_ode(vortex_ics, particle_ics)
    sols = methods.phase_trajectory(
        point_vortex_ode_rhs.point_vortex_ode_arclength!,
        ics,
        [t],
        p;
        solver_kwargs=solver_kwargs,
        parallel=parallel,
    )
    arclengths = map(sol -> sol[end], sols)
    return arclengths
end

function calc_particle_distance_arclength_ratio(
    ode_parameters::PointVortexParticleODEParameters,
    t::Float64;
    solver_kwargs::NamedTuple,
    parallel::bool=false,
)
    solution = calc_particle_distance_arclength_ratio(
        ode_parameters.vortex_ic,
        ode_parameters.particle_ic,
        _make_ode_parameters(ode_parameters),
        t;
        solver_kwargs=solver_kwargs,
        parallel=parallel,
    )
    return ParticleDistanceArclengthRatioField(;
        initial_parameters=ode_parameters, solution=solution, t=t
    )
end

function calc_particle_distance_arclength_ratio(
    vortex_ics::Array{Tuple{Float64,Float64},1},
    particle_ics::Array{Tuple{Float64,Float64},1},
    p::NamedTuple,
    t::Float64;
    solver_kwargs::NamedTuple,
    parallel::bool=false,
)
    dists = calc_particle_distance(
        vortex_ics, particle_ics, p, t; solver_kwargs=solver_kwargs, parallel=parallel
    )
    arclengths = calc_particle_arclength(
        vortex_ics, particle_ics, p, t; solver_kwargs=solver_kwargs, parallel=parallel
    )
    ratios = map(zip(dists, arclengths)) do (x, y)
        return y != 0 ? x / y : 1
    end
    return ratios
end

function calc_particle_average_distance(
    ode_parameters::PointVortexParticleODEParameters,
    t::Float64;
    solver_kwargs::NamedTuple,
    parallel::Bool=false,
)
    solution = calc_particle_average_distance(
        ode_parameters.vortex_ic,
        ode_parameters.particle_ic,
        _make_ode_parameters(ode_parameters),
        t;
        solver_kwargs=solver_kwargs,
        parallel=parallel,
    )
    return ParticleDistanceArclengthRatioField(;
        initial_parameters=ode_parameters, solution=solution, t=t
    )
end

function calc_particle_average_distance(
    vortex_ics::Array{Tuple{Float64,Float64},1},
    particle_ics::Array{Tuple{Float64,Float64},1},
    p::NamedTuple,
    t::Float64;
    solver_kwargs::NamedTuple,
    parallel::Bool=false,
)
    (; nv, np) = p
    ###
    (t != 0) || throw(ArgumentError("t == 0 !"))
    (np == 1) || throw(ArgumentError("np != 1"))
    (length(vortex_ics) == nv) || throw(ArgumentError("length(ic) != nv"))
    ###
    ics = _make_ics_for_ode(vortex_ics, particle_ics)
    sols = methods.phase_trajectory(
        point_vortex_ode_particle_avg_distance!,
        ics,
        [t],
        p;
        solver_kwargs=solver_kwargs,
        parallel=parallel,
    )
    avg_distance = map(sol -> sol[end] / t, sols)
    return avg_distance
end

# function calc_particle_velocity_magnitude_field(
#     vortex_points::Array{Tuple{Float64,Float64},1},
#     particle_points::Array{Tuple{Float64,Float64},1},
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
#     vortex_points::Array{Tuple{Float64,Float64},1},
#     particle_points::Array{Tuple{Float64,Float64},1},
#     p::NamedTuple,
# )
#     (; omega, alpha, beta) = p
#     vortex_x = getindex.(vortex_points, 1)
#     vortex_y = getindex.(vortex_points, 2)
#     field = (x) -> particle_hamiltonian(x[1], x[2], vortex_x, vortex_y, omega, alpha, beta)
#     return map(field, particle_points)
# end

end
