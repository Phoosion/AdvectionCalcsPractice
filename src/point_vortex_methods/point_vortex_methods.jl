"""
    point_vortex_methods

High-level routines for the point-vortex model: initial-condition helpers,
flow factories, trajectory/Poincaré/recurrence/FTLE computations for vortices
and passive particles.
"""
module point_vortex_methods

using LinearAlgebra: LinearAlgebra

include("./ode_methods/ode_methods.jl")
include("./ode_methods/aux_methods.jl")
include("./point_vortex_ode_rhs.jl")

import .ode_methods
import .aux_methods
import .point_vortex_ode_rhs

export calc_vortex_solutions
export calc_vortex_poincare
export calc_particle_solutions
export calc_particle_recurrence_plot
export calc_particle_recurrence_rate
export calc_particle_recurrence_rate_wrt_vortex
export calc_particle_poincare
export calc_particle_poincare_wrt_vortex
export calc_particle_finite_diff_ftle
export calc_particle_ld
export calc_particle_distance
export calc_particle_arclength
export calc_particle_distance_arclength_ratio
export calc_particle_average_distance

# --- initial-condition / flattening helpers --------------------------------

"""
    _flatten_vortex_ics(vortex_ics) -> Vector{Float64}

Convert a vector of `(x, y)` tuples into a flat state vector
`[x1, y1, x2, y2, …]` of length `2 * length(vortex_ics)`.
"""
_flatten_vortex_ics(vortex_ics) = vec(stack(collect.(vortex_ics)))

"""
    _flatten_particle_ics(particle_ics) -> Vector{Vector{Float64}}

Convert a vector of `(x, y)` tuples into a vector of 2-element state vectors.
"""
_flatten_particle_ics(particle_ics) = collect.(particle_ics)

"""
    _check_vortex_ics(vortex_ics, nv) -> nothing

Throw an `ArgumentError` if `length(vortex_ics) != nv`.
"""
function _check_vortex_ics(vortex_ics, nv::Int)
    length(vortex_ics) == nv ||
        throw(ArgumentError(
            "length(vortex_ics) = $(length(vortex_ics)) != nv = $nv",
        ))
    return nothing
end

"""
    _check_t(t) -> nothing

Throw an `ArgumentError` if `t` is an empty vector.
"""
function _check_t(t)
    (t isa AbstractVector && isempty(t)) &&
        throw(ArgumentError("t is empty!"))
    return nothing
end

"""
    _make_ics_for_ode(vortex_ics, particle_ics) -> Vector{Vector{Float64}}

Combine flattened vortices with each particle state:
`[vortex_state; particle_state]` for every particle in `particle_ics`.
"""
function _make_ics_for_ode(
    vortex_ics::Vector{Tuple{Float64,Float64}},
    particle_ics::Vector{Tuple{Float64,Float64}},
)
    vortex_flat = _flatten_vortex_ics(vortex_ics)
    return [[vortex_flat; ic] for ic in _flatten_particle_ics(particle_ics)]
end

# --- flow factories ---------------------------------------------------------

"""
    _make_flow(rhs!, p; solver_kwargs) -> Function

Return `ode_methods.ode_flow(rhs!, p; solver_kwargs)`; a thin alias used by
the public `_make_*_flow` helpers.
"""
function _make_flow(rhs!; p, solver_kwargs=(;))
    return ode_methods.ode_flow(rhs!, p; solver_kwargs=solver_kwargs)
end

_make_vortex_sys_flow(p; solver_kwargs=(;)) =
    _make_flow(point_vortex_ode_rhs.point_vortex_ode!; p=p, solver_kwargs=solver_kwargs)

_make_vortex_particle_sys_flow(p; solver_kwargs=(;)) =
    _make_flow(point_vortex_ode_rhs.point_vortex_single_particle_ode!;
        p=p, solver_kwargs=solver_kwargs)

_make_vortex_multiple_particle_sys_flow(p; solver_kwargs=(;)) =
    _make_flow(point_vortex_ode_rhs.point_vortex_multiple_particles_ode!;
        p=p, solver_kwargs=solver_kwargs)

"""
    _make_particle_sys_flow(vortex_ic, p; solver_kwargs) -> Function

Return a flow `particle_flow(particle_ics, t)` that integrates the system of
`nv` vortices plus one passive particle and returns only the particle part
of the trajectory.

Accepts both a single state (`Vector{Float64}`) and a batch
(`Vector{Vector{Float64}}`).
"""
function _make_particle_sys_flow(vortex_ic::Vector{Float64}, p; solver_kwargs=(;))
    (; nv) = p
    full_flow = _make_flow(point_vortex_ode_rhs.point_vortex_single_particle_ode!;
        p=p, solver_kwargs=solver_kwargs)

    function particle_flow(particle_ics::Vector{Vector{Float64}}, t)
        ics = [[vortex_ic; ic] for ic in particle_ics]
        sols = full_flow(ics, t)
        return [sol[(2nv+1):end, :] for sol in sols]
    end

    function particle_flow(particle_ics::Vector{Float64}, t)
        return full_flow([vortex_ic; particle_ics], t)[(2nv+1):end, :]
    end

    return particle_flow
end


"""
    _make_multiple_particles_sys_flow(vortex_ic, p, np; solver_kwargs) -> Function

Same as [`_make_particle_sys_flow`](@ref) for `np` passive particles. Each
particle state must have length `2np`.
"""
function _make_multiple_particles_sys_flow(vortex_ic::Vector{Float64}, p, np::Int; solver_kwargs=(;))
    (; nv) = p
    full_flow = _make_flow(point_vortex_ode_rhs.point_vortex_multiple_particles_ode!;
        p=(p..., np=np), solver_kwargs=solver_kwargs)

    _check_particle_state(ic) =
        length(ic) == 2np ||
            throw(ArgumentError("length(ic) = $(length(ic)) != 2np = $(2np)"))

    function particle_flow(particle_ics::Vector{Vector{Float64}}, t)
        for ic in particle_ics
            _check_particle_state(ic)
        end
        ics = [[vortex_ic; ic] for ic in particle_ics]
        sols = full_flow(ics, t)
        return [sol[(2nv+1):end, :] for sol in sols]
    end

    function particle_flow(particle_ics::Vector{Float64}, t)
        _check_particle_state(particle_ics)
        return full_flow([vortex_ic; particle_ics], t)[(2nv+1):end, :]
    end

    return particle_flow
end

"""
    _make_particle_ld_flow(vortex_ic, p; solver_kwargs) -> Function

Return the flow for the "Lagrangian descriptor" ODE, returning the value of
the scalar accumulator `du[end]` at the final time.
"""
function _make_particle_ld_flow(vortex_ic::Vector{Float64}, p; solver_kwargs=(;))
    full_flow = _make_flow(point_vortex_ode_rhs.point_vortex_single_particle_ld_ode!;
        p=p, solver_kwargs=solver_kwargs)

    function ld_flow(particle_ics::Vector{Vector{Float64}}, t)
        ics = [[vortex_ic; ic; 0] for ic in particle_ics]
        sols = full_flow(ics, t)
        return [sol[end, end] for sol in sols]
    end

    function ld_flow(particle_ics::Vector{Float64}, t)
        return full_flow([vortex_ic; particle_ics; 0], t)[end, end]
    end

    return ld_flow
end

"""
    _make_particle_arclength_flow(vortex_ic, p; solver_kwargs) -> Function

Return the flow for the arc-length ODE, returning the value of the scalar
accumulator `du[end]` at the final time.
"""
function _make_particle_arclength_flow(vortex_ic::Vector{Float64}, p; solver_kwargs=(;))
    full_flow = _make_flow(point_vortex_ode_rhs.point_vortex_single_particle_arclength_ode!;
        p=p, solver_kwargs=solver_kwargs)

    function arclength_flow(particle_ics::Vector{Vector{Float64}}, t)
        ics = [[vortex_ic; ic; 0] for ic in particle_ics]
        sols = full_flow(ics, t)
        return [sol[end, end] for sol in sols]
    end

    function arclength_flow(particle_ics::Vector{Float64}, t)
        return full_flow([vortex_ic; particle_ics; 0], t)[end, end]
    end

    return arclength_flow
end

"""
    _make_particle_average_distance_flow(vortex_ic, p; solver_kwargs) -> Function

Return the flow for the average-distance ODE, returning the value of the
scalar accumulator `du[end]` at the final time.

The state layout matches `point_vortex_single_particle_avg_distance_ode!`:
`[vortex_state; particle_state; particle_ic; accumulator]`, of length `2nv + 5`.
"""
function _make_particle_average_distance_flow(vortex_ic::Vector{Float64}, p; solver_kwargs=(;))
    full_flow = _make_flow(point_vortex_ode_rhs.point_vortex_single_particle_avg_distance_ode!;
        p=p, solver_kwargs=solver_kwargs)

    function avg_distance_flow(particle_ics::Vector{Vector{Float64}}, t)
        ics = [[vortex_ic; ic; ic; 0] for ic in particle_ics]
        sols = full_flow(ics, t)
        return [sol[end, end] for sol in sols]
    end

    function avg_distance_flow(ic::Vector{Float64}, t)
        return full_flow([vortex_ic; ic; ic; 0], t)[end, end]
    end

    return avg_distance_flow
end

# --- vortex calculations ----------------------------------------------------

"""
    calc_vortex_solutions(ic, p, t; solver_kwargs) -> Vector{Matrix{Float64}}

Integrate the vortex-only ODE for `nv` vortices and return, for each vortex,
the `2 × length(t)` trajectory matrix `[x(t); y(t)]`.

# Arguments
- `ic::Vector{Tuple{Float64,Float64}}` — vortex initial positions of length `nv`;
- `p::NamedTuple` — model parameters (`nv`, `omega`, …);
- `t::Vector{Float64}` — output times.

# Keyword arguments
- `solver_kwargs = (;)` — forwarded to `DE.solve`.
"""
function calc_vortex_solutions(
    ic::Vector{Tuple{Float64,Float64}},
    p::NamedTuple,
    t::Vector{Float64};
    solver_kwargs=(;),
)
    (; nv) = p
    _check_vortex_ics(ic, nv)
    _check_t(t)

    vortex_flat = _flatten_vortex_ics(ic)
    vortex_flow = _make_vortex_sys_flow(p; solver_kwargs=solver_kwargs)
    sol = ode_methods.phase_trajectory(vortex_flow, vortex_flat, t)
    return [sol[(2i-1):(2i), :] for i in 1:nv]
end

"""
    calc_vortex_poincare(ic, p, hyperplane, n_points; kwargs...) -> ...

Compute the Poincaré map of the vortex-only flow. Arguments and return value
follow `ode_methods.poincare_map` (single trajectory), with the initial state
being the flattened vortex configuration.
"""
function calc_vortex_poincare(
    ic::Vector{Tuple{Float64,Float64}},
    p::NamedTuple,
    hyperplane::Function,
    n_points::Int;
    n_transient::Int=0,
    t_max::Float64=1e6,
    solver_kwargs=(;),
    return_time::Bool=false,
)
    (; nv) = p
    _check_vortex_ics(ic, nv)
    vortex_flat = _flatten_vortex_ics(ic)
    return ode_methods.poincare_map(
        point_vortex_ode_rhs.point_vortex_ode!,
        vortex_flat, p, hyperplane, n_points;
        n_transient=n_transient,
        t_max=t_max,
        solver_kwargs=solver_kwargs,
        return_time=return_time,
    )
end

# --- particle calculations --------------------------------------------------

"""
    calc_particle_solutions(vortex_ics, particle_ics, p, t; solver_kwargs) -> Vector{Matrix{Float64}}

Integrate the vortex + one-particle system for each particle initial condition
and return, per particle, the `2 × length(t)` trajectory matrix of the
particle.
"""
function calc_particle_solutions(
    vortex_ics::Vector{Tuple{Float64,Float64}},
    particle_ics::Vector{Tuple{Float64,Float64}},
    p::NamedTuple,
    t::Vector{Float64};
    solver_kwargs=(;),
)
    (; nv) = p
    _check_vortex_ics(vortex_ics, nv)
    _check_t(t)

    vortex_flat = _flatten_vortex_ics(vortex_ics)
    particle_flat = _flatten_particle_ics(particle_ics)
    particle_flow = _make_particle_sys_flow(vortex_flat, p; solver_kwargs=solver_kwargs)
    return ode_methods.phase_trajectory(particle_flow, particle_flat, t)
end

function _particle_recurrence(
    f::Function,
    vortex_ics::Vector{Tuple{Float64,Float64}},
    particle_ics::Vector{Tuple{Float64,Float64}},
    p::NamedTuple,
    t::Vector{Float64},
    tol::Float64;
    solver_kwargs=(;),
)
    (; nv) = p
    _check_vortex_ics(vortex_ics, nv)
    _check_t(t)

    vortex_flat = _flatten_vortex_ics(vortex_ics)
    particle_flat = _flatten_particle_ics(particle_ics)
    particle_flow = _make_particle_sys_flow(vortex_flat, p; solver_kwargs=solver_kwargs)
    return f(particle_flow, particle_flat, t, tol)
end

"""
    calc_particle_recurrence_plot(vortex_ics, particle_ics, p, t, tol=1e-6; solver_kwargs)

Compute the recurrence plot of each particle trajectory.
"""
function calc_particle_recurrence_plot(
    vortex_ics::Vector{Tuple{Float64,Float64}},
    particle_ics::Vector{Tuple{Float64,Float64}},
    p::NamedTuple,
    t::Vector{Float64},
    tol::Float64=1e-6;
    solver_kwargs=(;),
)
    return _particle_recurrence(
        ode_methods.recurrence_plot,
        vortex_ics, particle_ics, p, t, tol;
        solver_kwargs=solver_kwargs,
    )
end

"""
    calc_particle_recurrence_rate(vortex_ics, particle_ics, p, t, tol=1e-6; solver_kwargs)

Compute the recurrence rate of each particle trajectory.
"""
function calc_particle_recurrence_rate(
    vortex_ics::Vector{Tuple{Float64,Float64}},
    particle_ics::Vector{Tuple{Float64,Float64}},
    p::NamedTuple,
    t::Vector{Float64},
    tol::Float64=1e-6;
    solver_kwargs=(;),
)
    return _particle_recurrence(
        ode_methods.recurrence_rate,
        vortex_ics, particle_ics, p, t, tol;
        solver_kwargs=solver_kwargs,
    )
end

"""
    calc_particle_recurrence_rate_wrt_vortex(vortex_ics, particle_ics, p, t;
                                             tol=1e-1, solver_kwargs)

Compute, for each particle, the recurrence rate of the trajectory measured
relative to the geometric centre of the vortex configuration.
"""
function calc_particle_recurrence_rate_wrt_vortex(
    vortex_ics::Vector{Tuple{Float64,Float64}},
    particle_ics::Vector{Tuple{Float64,Float64}},
    p::NamedTuple,
    t::Vector{Float64};
    tol::Float64=1e-1,
    solver_kwargs=(;),
)
    (; nv) = p
    _check_vortex_ics(vortex_ics, nv)

    vortex_sols = calc_vortex_solutions(vortex_ics, p, t; solver_kwargs=solver_kwargs)
    particle_sols = calc_particle_solutions(
        vortex_ics, particle_ics, p, t; solver_kwargs=solver_kwargs,
    )
    geom_center = reduce(+, vortex_sols) ./ nv
    n = length(particle_sols)
    shifted = fetch.([
        ode_methods.ode_calc._spawn_logged(() -> sol .- geom_center, i, n)
        for (i, sol) in enumerate(particle_sols)
    ])
    return fetch.([
        ode_methods.ode_calc._spawn_logged(
            () -> aux_methods.recurrence_rate_from_data(sol, tol), i, n,
        )
        for (i, sol) in enumerate(shifted)
    ])
end

"""
    calc_particle_poincare(vortex_ics, particle_ics, p, hyperplane, n_points;
                           kwargs...) -> Vector{Matrix{Float64}}

Compute, for each particle, the Poincaré map of the particle part of the
trajectory (vortices + one passive particle).
"""
function calc_particle_poincare(
    vortex_ics::Vector{Tuple{Float64,Float64}},
    particle_ics::Vector{Tuple{Float64,Float64}},
    p::NamedTuple,
    hyperplane::Function,
    n_points::Int;
    n_transient::Int=0,
    t_max::Float64=1e6,
    solver_kwargs=(;),
    return_time::Bool=false,
)
    (; nv) = p
    _check_vortex_ics(vortex_ics, nv)
    ics = _make_ics_for_ode(vortex_ics, particle_ics)
    sols = ode_methods.poincare_map(
        point_vortex_ode_rhs.point_vortex_single_particle_ode!,
        ics, p, hyperplane, n_points;
        n_transient=n_transient,
        t_max=t_max,
        solver_kwargs=solver_kwargs,
        return_time=return_time,
    )
    return _slice_particle_poincare(sols, nv, return_time)
end

"""
    calc_particle_poincare_wrt_vortex(vortex_ics, particle_ics, p, hyperplane, n_points;
                                      kwargs...)

Same as [`calc_particle_poincare`](@ref), but the particle Poincaré map is
expressed relative to the (instantaneous) mean position of the vortices on
the section. Works for `np == 1` and for `np > 1`; when `return_time = true`,
the returned tuple is `(t, data_shifted)`.
"""
function calc_particle_poincare_wrt_vortex(
    vortex_ics::Vector{Tuple{Float64,Float64}},
    particle_ics::Vector{Tuple{Float64,Float64}},
    p::NamedTuple,
    hyperplane::Function,
    n_points::Int;
    n_transient::Int=0,
    t_max::Float64=1e6,
    solver_kwargs=(;),
    return_time::Bool=false,
)
    (; nv) = p
    _check_vortex_ics(vortex_ics, nv)
    ics = _make_ics_for_ode(vortex_ics, particle_ics)
    sols = ode_methods.poincare_map(
        point_vortex_ode_rhs.point_vortex_single_particle_ode!,
        ics, p, hyperplane, n_points;
        n_transient=n_transient,
        t_max=t_max,
        solver_kwargs=solver_kwargs,
        return_time=return_time,
    )
    particle_sols = _slice_particle_poincare(sols, nv, return_time)

    vortex_sol = calc_vortex_poincare(
        vortex_ics, p, hyperplane, n_points;
        n_transient=n_transient,
        t_max=t_max,
        solver_kwargs=solver_kwargs,
        return_time=return_time,
    )
    vortex_data = return_time ? vortex_sol[2] : vortex_sol
    vortex_mean = vcat(
        sum(vortex_data[1:2:end, :], dims=1),
        sum(vortex_data[2:2:end, :], dims=1),
    ) ./ nv

    _shift(sol) = sol .- _expand_vortex_mean(vortex_mean, size(sol, 1), nv)

    if return_time
        return [
            (t, data .- _expand_vortex_mean(vortex_mean, size(data, 1), nv))
            for (t, data) in particle_sols
        ]
    else
        return [_shift(sol) for sol in particle_sols]
    end
end

"""
    _slice_particle_poincare(sols, nv, return_time)

Slice the particle part (`rows 2nv+1:end`) out of Poincaré maps returned by
`ode_methods.poincare_map`, preserving the `return_time` structure.
"""
function _slice_particle_poincare(sols, nv::Int, return_time::Bool)
    if return_time
        return [(t, data[(2nv+1):end, :]) for (t, data) in sols]
    else
        return [sol[(2nv+1):end, :] for sol in sols]
    end
end

"""
    _expand_vortex_mean(vortex_mean, nrows, nv) -> Matrix{Float64}

Broadcast the `2 × T` vortex mean to `nrows × T` by repeating the pair
`(mean_x, mean_y)` `nrows ÷ 2` times, so it can be subtracted from a stack
of `np` particle coordinates.
"""
function _expand_vortex_mean(vortex_mean::Matrix{Float64}, nrows::Int, nv::Int)
    nrep = nrows ÷ 2
    return repeat(vortex_mean, nrep, 1)
end

"""
    calc_particle_finite_diff_ftle(vortex_ics, particle_ics, p, t; solver_kwargs)

Finite-difference FTLE of each particle trajectory over the time horizon `t`.
"""
function calc_particle_finite_diff_ftle(
    vortex_ics::Vector{Tuple{Float64,Float64}},
    particle_ics::Vector{Tuple{Float64,Float64}},
    p::NamedTuple,
    t::Float64;
    solver_kwargs=(;),
)
    (; nv) = p
    _check_vortex_ics(vortex_ics, nv)
    vortex_flat = _flatten_vortex_ics(vortex_ics)
    particle_flat = _flatten_particle_ics(particle_ics)
    particle_flow = _make_particle_sys_flow(vortex_flat, p; solver_kwargs=solver_kwargs)
    return ode_methods.finite_diff_ftle(particle_flow, particle_flat, t)
end




function calc_particle_central_diff_ftle(
    vortex_ics::Vector{Tuple{Float64,Float64}},
    particle_ics::Vector{Tuple{Float64,Float64}},
    p::NamedTuple,
    t::Float64,
    h::Float64;
    solver_kwargs=(;),
)
    (; nv) = p
    _check_vortex_ics(vortex_ics, nv)

    vortex_flat = _flatten_vortex_ics(vortex_ics)
    particle_flat = _flatten_particle_ics(particle_ics)
    stencil = [[h, 0.0], [0.0, h]]
    stencils_ics = [vec(stack([[ic .- step for step in stencil]; [ic .+ step for step in stencil]])) for ic in particle_flat]
    # display(stencils_ics)
    multi_particle_flow = _make_multiple_particles_sys_flow(vortex_flat, p, 4; solver_kwargs=solver_kwargs)
    sols = multi_particle_flow(stencils_ics, t)
    sigmas = map(sols) do sol
        x = @view sol[1:2:end, end]
        y = @view sol[2:2:end, end]
        fx_x = (x[3] - x[1])/2h
        fy_x = (y[3] - y[1])/2h
        fx_y = (x[4] - x[2])/2h
        fy_y = (y[4] - y[2])/2h
        return LinearAlgebra.opnorm([fx_x fy_x; fx_y fy_y;])
    end
    return log.(sigmas) ./ t
end


function calc_particle_central_diff_ftle_grid(
    vortex_ics::Vector{Tuple{Float64,Float64}},
    particle_ics::Vector{Tuple{Float64,Float64}},
    p::NamedTuple,
    t::Float64,
    nx::Int,
    ny::Int,
    h_x::Float64,
    h_y::Float64;
    solver_kwargs=(;),
)

    (; nv) = p
    _check_vortex_ics(vortex_ics, nv)
    idx = [nx*(i-1)+j for i=1:ny, j=1:nx]
    vortex_flat = _flatten_vortex_ics(vortex_ics)
    particle_flat = _flatten_particle_ics(particle_ics)
    particle_flow = _make_particle_sys_flow(vortex_flat, p; solver_kwargs=solver_kwargs)
    sols = map(particle_flow(particle_flat, t)) do sol
        return sol[:, end]
    end
    sigmas = map(2:(ny-1)) do i
        map(2:(nx-1)) do j
            dx = (sols[idx[i, j+1]] .- sols[idx[i, j-1]])/(2h_x)
            dy = (sols[idx[i+1, j]] .- sols[idx[i-1, j]])/(2h_y)
            sigma = LinearAlgebra.opnorm([dx dy])
        end
    end |> stack |> vec
    return log.(sigmas) ./ t
end

function calc_particle_central_diff_ftle_grid(
    vortex_ics::Vector{Tuple{Float64,Float64}},
    particle_ics::Vector{Tuple{Float64,Float64}},
    p::NamedTuple,
    t::Vector{Float64},
    nx::Int,
    ny::Int,
    h_x::Float64,
    h_y::Float64;
    solver_kwargs=(;),
)

    (; nv) = p
    _check_vortex_ics(vortex_ics, nv)
    idx = [nx*(i-1)+j for i=1:ny, j=1:nx]
    vortex_flat = _flatten_vortex_ics(vortex_ics)
    particle_flat = _flatten_particle_ics(particle_ics)
    particle_flow = _make_particle_sys_flow(vortex_flat, p; solver_kwargs=solver_kwargs)
    sols = particle_flow(particle_flat, t)
    lambdas = map(2:(ny-1)) do i
        map(2:(nx-1)) do j
            dx = (sols[idx[i, j+1]] .- sols[idx[i, j-1]])/(2h_x)
            dy = (sols[idx[i+1, j]] .- sols[idx[i-1, j]])/(2h_y)
            sigma = maximum(map(2:length(t)) do k
                log.(LinearAlgebra.opnorm([dx[:, k] dy[:, k]]))/t[k]
            end)
        end
    end |> stack |> vec
    return lambdas
end

function calc_particle_central_diff_ftle_generic(
    vortex_ics::Vector{Tuple{Float64,Float64}},
    particle_ics::Vector{Tuple{Float64,Float64}},
    p::NamedTuple,
    t::Float64,
    h::Float64;
    solver_kwargs=(;),
)
    (; nv) = p
    _check_vortex_ics(vortex_ics, nv)

    vortex_flat = _flatten_vortex_ics(vortex_ics)
    particle_flat = _flatten_particle_ics(particle_ics)
    particle_flow = _make_particle_sys_flow(vortex_flat, p; solver_kwargs=solver_kwargs)
    return ode_methods.central_diff_ftle(particle_flow, particle_flat, t, h)
end

function calc_particle_five_point_diff_ftle_generic(
    vortex_ics::Vector{Tuple{Float64,Float64}},
    particle_ics::Vector{Tuple{Float64,Float64}},
    p::NamedTuple,
    t::Float64,
    h::Float64;
    solver_kwargs=(;),
)
    (; nv) = p
    _check_vortex_ics(vortex_ics, nv)

    vortex_flat = _flatten_vortex_ics(vortex_ics)
    particle_flat = _flatten_particle_ics(particle_ics)
    particle_flow = _make_particle_sys_flow(vortex_flat, p; solver_kwargs=solver_kwargs)
    return ode_methods._diff_ftle(particle_flow, particle_flat, t, h)
end

"""
    calc_particle_ld(vortex_ics, particle_ics, p, tau; solver_kwargs)

Lagrangian descriptor of each particle over the time window `[-tau, tau]`.
"""
function calc_particle_ld(
    vortex_ics::Vector{Tuple{Float64,Float64}},
    particle_ics::Vector{Tuple{Float64,Float64}},
    p::NamedTuple,
    tau::Float64;
    solver_kwargs=(;),
)
    (; nv) = p
    _check_vortex_ics(vortex_ics, nv)

    vortex_flat = _flatten_vortex_ics(vortex_ics)
    particle_flat = _flatten_particle_ics(particle_ics)
    ld_flow = _make_particle_ld_flow(vortex_flat, p; solver_kwargs=solver_kwargs)
    return ld_flow(particle_flat, tau) .+ ld_flow(particle_flat, -tau)
end

"""
    calc_particle_distance(vortex_ics, particle_ics, p, t; solver_kwargs)

Euclidean distance between the initial and final positions of each particle
after time `t`.
"""
function calc_particle_distance(
    vortex_ics::Vector{Tuple{Float64,Float64}},
    particle_ics::Vector{Tuple{Float64,Float64}},
    p::NamedTuple,
    t::Float64;
    solver_kwargs=(;),
)
    sols = calc_particle_solutions(
        vortex_ics, particle_ics, p, [0.0, t];
        solver_kwargs=solver_kwargs,
    )
    return [LinearAlgebra.norm(sol[:, end] - sol[:, 1]) for sol in sols]
end

"""
    calc_particle_arclength(vortex_ics, particle_ics, p, t; solver_kwargs)

Arc length travelled by each particle over the time interval `[0, t]`.
"""
function calc_particle_arclength(
    vortex_ics::Vector{Tuple{Float64,Float64}},
    particle_ics::Vector{Tuple{Float64,Float64}},
    p::NamedTuple,
    t::Float64;
    solver_kwargs=(;),
)
    (; nv) = p
    _check_vortex_ics(vortex_ics, nv)

    vortex_flat = _flatten_vortex_ics(vortex_ics)
    particle_flat = _flatten_particle_ics(particle_ics)
    flow = _make_particle_arclength_flow(vortex_flat, p; solver_kwargs=solver_kwargs)
    sols = flow(particle_flat, t)
    return [sol[end] for sol in sols]
end

"""
    calc_particle_distance_arclength_ratio(vortex_ics, particle_ics, p, t; solver_kwargs)

Ratio `distance / arclength` for each particle over `[0, t]`, with
`1.0` returned when the arclength is zero.
"""
function calc_particle_distance_arclength_ratio(
    vortex_ics::Vector{Tuple{Float64,Float64}},
    particle_ics::Vector{Tuple{Float64,Float64}},
    p::NamedTuple,
    t::Float64;
    solver_kwargs=(;),
)
    (; nv) = p
    _check_vortex_ics(vortex_ics, nv)

    ics = [[ic; 0.0] for ic in _make_ics_for_ode(vortex_ics, particle_ics)]
    flow = ode_methods.ode_flow(
        point_vortex_ode_rhs.point_vortex_single_particle_arclength_ode!,
        p;
        solver_kwargs=solver_kwargs,
    )
    sols = ode_methods.phase_trajectory(flow, ics, [0.0, t])

    dists = [
        LinearAlgebra.norm(
            sol[(2nv+1):(2nv+2), end] - sol[(2nv+1):(2nv+2), 1],
        )
        for sol in sols
    ]
    arclengths = [sol[end, end] for sol in sols]
    return [s != 0.0 ? d / s : 1.0 for (d, s) in zip(dists, arclengths)]
end

"""
    calc_particle_average_distance(vortex_ics, particle_ics, p, t; solver_kwargs)

Average distance travelled by each particle over the time interval `[0, t]`
(i.e. accumulated distance divided by `t`).
"""
function calc_particle_average_distance(
    vortex_ics::Vector{Tuple{Float64,Float64}},
    particle_ics::Vector{Tuple{Float64,Float64}},
    p::NamedTuple,
    t::Float64;
    solver_kwargs=(;),
)
    (; nv) = p
    iszero(t) && throw(ArgumentError("t == 0 !"))
    _check_vortex_ics(vortex_ics, nv)

    vortex_flat = _flatten_vortex_ics(vortex_ics)
    particle_flat = _flatten_particle_ics(particle_ics)
    avg_distance_flow = _make_particle_average_distance_flow(
        vortex_flat, p; solver_kwargs=solver_kwargs,
    )
    return avg_distance_flow(particle_flat, t) ./ t
end

end