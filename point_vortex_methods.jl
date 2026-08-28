module point_vortex_methods

using Printf: Printf

include("methods.jl")
include("point_vortex_ode_rhs.jl")

using .methods: methods
using .point_vortex_ode_rhs: point_vortex_ode_rhs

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
    vortex_ics = vec(stack(collect.(vortex_ics)))
    ics = map(collect.(particle_ics)) do ic
        return [vortex_ics; ic]
    end
    return methods.recurrence_plot(
        point_vortex_ode_rhs.point_vortex_ode!,
        ics,
        p,
        t,
        tol;
        axis=(axis .+ 2nv),
        solver_kwargs=solver_kwargs,
        parallel=parallel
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
    vortex_ics = vec(stack(collect.(vortex_ics)))
    ics = map(collect.(particle_ics)) do ic
        return [vortex_ics; ic]
    end
    return methods.recurrence_plot(
        point_vortex_ode_rhs.point_vortex_ode!,
        ics,
        p,
        t,
        tol;
        axis=(axis .+ 2nv),
        solver_kwargs=solver_kwargs,
        parallel=parallel
    )
end

function calc_vortex_poincare(
    ic::Array{Tuple{Float64,Float64},1},
    p::NamedTuple,
    hyperplane::Function,
    n_points::Int;
    t_max::Float64=1e6,
    solver_kwargs::NamedTuple,
    parallel::Bool=false,
)
    (; nv) = p
    (length(ic) == nv) || throw(ArgumentError("length(ic) != nv"))
    ic = vec(stack(collect.(ic)))
    return methods.poincare_map(
        point_vortex_ode!,
        ic,
        (p..., np=0),
        hyperplane,
        n_points;
        t_max=t_max,
        solver_kwargs=solver_kwargs.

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
)
    (; nv, np) = p
    ###
    @assert (length(vortex_ics) == nv) & (np == 1)
    ###
    vortex_ics = vec(stack(vortex_ics))
    ics = map(ic -> vec(stack([vortex_ics; ic])), collect.(particle_ics))
    poincare_maps = begin
        sols = calc_parallel_poincare_map(
            point_vortex_ode!, ics, p, hyperplane, n_points; t_max=t_max
        )
        map(sols) do (t, map)
            return (t, map[1:2nv, :], map[(2nv + 1):end, :])
        end
    end
    return poincare_maps
end

function calc_particle_solutions(
    vortex_ics::Array{Tuple{Float64,Float64},1},
    particle_ics::Array{Tuple{Float64,Float64},1},
    p::NamedTuple,
    t::Array{Float64,1};
    solver_kwargs::NamedTuple,
)
    # funcname = join(getproperty.(StackTraces.stacktrace()[1:2], :func), " ")
    (; nv, np) = p
    ###
    (np == 1) || throw(ArgumentError("np != 1"))
    (length(vortex_ics) == nv) || throw(ArgumentError("length(ic) != 2nv"))
    ###
    vortex_ics = vec(stack(vortex_ics))
    ics = map(ic -> vec(stack([vortex_ics; ic])), collect.(particle_ics))
    particle_sols = begin
        sols = VortexCalcs.calc_parallel_ode(point_vortex_ode!, ics, (0, t_end), p; kwargs...)
        map(sols) do sol
            return sol[(2nv + 1):end, :]
        end
    end
    return particle_sols
end

function calc_particle_ftle(vortex_ics, particle_ics, p, t; kwargs...)
    (; np) = p
    ###
    @assert np == 1
    ###
    vortex_ics = vec(stack(vortex_ics))
    ics = map(ic -> vec(stack([vortex_ics; ic])), collect.(particle_ics))
    return calc_parallel_ftle(point_vortex_ode_tangent!, ics, p, 2, t; kwargs...)
end

function calc_particle_finite_diff_ftle(vortex_ics, particle_ics, p, t; kwargs...)
    (; nv, np) = p
    ###
    @assert np == 1
    ###
    vortex_ics = vec(stack(vortex_ics))
    ics = map(ic -> vec(stack([vortex_ics; ic])), collect.(particle_ics))
    sol_axis = [1, 2] .+ 2 * nv
    return calc_parallel_finite_diff_ftle(
        VortexCalcs.point_vortex_ode!, ics, p, t; sol_axis=sol_axis, kwargs...
    )
end

function calc_particle_ld(vortex_ics, particle_ics, p, tau; kwargs...)
    (; nv, np) = p
    ###
    @assert np == 1
    ###
    kwargs = merge(
        NamedTuple(kwargs), (save_everystep=false, save_start=false, save_end=true)
    )
    vortex_ics = vec(stack(vortex_ics))
    ics = map(ic -> vec(stack([vortex_ics; ic; zeros(np)])), collect.(particle_ics))
    ld_forward = map(
        calc_parallel_ode(point_vortex_ode_ld!, ics, (0, tau), p; kwargs...)
    ) do sol
        return sol[(2(nv + np) + 1):(2(nv + np) + np), :]
    end
    ld_backward = map(
        calc_parallel_ode(point_vortex_ode_ld!, ics, (0, -tau), p; kwargs...)
    ) do sol
        return sol[(2(nv + np) + 1):(2(nv + np) + np), :]
    end
    return ld_forward .+ ld_backward
end

function calc_particle_distance(vortex_ics, particle_ics, p, t; kwargs...)
    (; np) = p
    ###
    @assert np == 1
    ###
    kwargs = merge(
        NamedTuple(kwargs), (save_everystep=false, save_start=true, save_end=true)
    )
    sols = calc_particle_solutions(vortex_ics, particle_ics, p, t; kwargs...)
    dist = map(sols) do sol
        x = eachcol(sol)
        return LinearAlgebra.norm(x[end] - x[begin])
    end
    return dist
end

function calc_particle_arclength(vortex_ics, particle_ics, p, t; kwargs...)
    (; np) = p
    ###
    @assert np == 1
    ###
    kwargs = merge(
        NamedTuple(kwargs), (save_everystep=false, save_start=false, save_end=true)
    )
    vortex_ics = vec(stack(collect.(vortex_ics)))
    ics = map(x -> [vortex_ics; x; 0], collect.(particle_ics))
    sol = calc_parallel_ode(point_vortex_ode_arclength!, ics, (0, t), p; kwargs...)
    arclengths = map(x -> x[end, end], sol)
    return arclengths
end

function calc_particle_distance_arclength_ratio(vortex_ics, particle_ics, p, t; kwargs...)
    (; np) = p
    ###
    @assert np == 1
    ###
    dists = calc_particle_distance(vortex_ics, particle_ics, p, t; kwargs...)
    arclengths = calc_particle_arclength(vortex_ics, particle_ics, p, t; kwargs...)
    ratios = map(zip(dists, arclengths)) do (x, y)
        return y != 0 ? x / y : 1
    end
    return ratios
end

function calc_particle_average_distance(vortex_ics, particle_ics, p, t; kwargs...)
    (; np) = p
    ###
    @assert np == 1
    ###
    (; nv, np) = p
    kwargs = merge(
        NamedTuple(kwargs), (save_everystep=false, save_start=false, save_end=true)
    )
    vortex_ics = vec(stack(collect.(vortex_ics)))
    ics = map(x -> [vortex_ics; x; 0; x], collect.(particle_ics))
    sol = calc_parallel_ode(
        point_vortex_ode_particle_avg_distance!, ics, (0, t), p; kwargs...
    )
    avg_distance = map(x -> x[2(nv + np) + 1, :] ./ t, sol)
    return avg_distance
end

function calc_particle_velocity_magnitude_field(vortex_points, particle_points, p)
    (; omega, alpha, beta) = p
    vortex_x = getindex.(vortex_points, 1)
    vortex_y = getindex.(vortex_points, 2)
    field =
        (x) -> LinearAlgebra.norm(
            particle_velocity(x[1], x[2], vortex_x, vortex_y, omega, alpha, beta)
        )
    return map(field, particle_points)
end

function calc_particle_hamiltonian(vortex_points, particle_points, p)
    (; omega, alpha, beta) = p
    vortex_x = getindex.(vortex_points, 1)
    vortex_y = getindex.(vortex_points, 2)
    field = (x) -> particle_hamiltonian(x[1], x[2], vortex_x, vortex_y, omega, alpha, beta)
    return map(field, particle_points)
end

end
