# --- helpers ----------------------------------------------------------------

"""
    _rhs_parameters(ode_parameters::PointVortexParticleODEParameters) -> NamedTuple

Expand the model parameters stored in `ode_parameters.parameters` with `nv`
and `np`, computed from the lengths of `vortex_ic` and `particle_ic`.

If `parameters` already contains `nv` or `np`, the values derived from the
initial conditions take precedence.
"""
function _rhs_parameters(ode_parameters::PointVortexParticleODEParameters)
    nv = length(ode_parameters.vortex_ic)
    np = length(ode_parameters.particle_ic)
    return merge(ode_parameters.parameters, (; nv=nv, np=np))
end

"""
    _check_time(t, name) -> nothing

Throw an `ArgumentError` if `t <= 0`, where `name` is used in the message.
"""
function _check_positive(t::Float64, name::String)
    t > 0 || throw(ArgumentError("$name must be positive, got $t"))
    return nothing
end

"""
    _build_field(::Type{F}, calc!, ode_parameters, time_kw, time_value;
                 solver_kwargs) -> F

Shared implementation of the scalar-field wrappers: call `calc!` on the
flattened initial conditions, then wrap the result in `F` with
`initial_parameters`, `solution`, and the time parameter `time_kw => time_value`.
"""
function _build_field(
    ::Type{F},
    calc!::Function,
    ode_parameters::PointVortexParticleODEParameters,
    time_kw::Symbol,
    time_value::Float64;
    solver_kwargs=(;),
) where {F}
    solution = calc!(
        ode_parameters.vortex_ic,
        ode_parameters.particle_ic,
        _rhs_parameters(ode_parameters),
        time_value;
        solver_kwargs=solver_kwargs,
    )
    return F(;
        initial_parameters=ode_parameters,
        solution=solution,
        time_kw => time_value,
    )
end

# --- full trajectory solutions ---------------------------------------------

"""
    particle_solutions(ode_parameters; solver_kwargs) -> PointVortexParticleSolution

Integrate the vortex + particle system over `ode_parameters.timesteps` and
return both vortex and particle trajectories wrapped in
[`PointVortexParticleSolution`](@ref).

# Arguments
- `ode_parameters::PointVortexParticleODEParameters` — model parameters,
  initial conditions, and output times.

# Keyword arguments
- `solver_kwargs = (;)` — forwarded to `DE.solve`.
"""
function particle_solutions(
    ode_parameters::PointVortexParticleODEParameters;
    solver_kwargs=(;),
)
    p = _rhs_parameters(ode_parameters)
    vortex_solutions = point_vortex_methods.calc_vortex_solutions(
        ode_parameters.vortex_ic,
        p,
        ode_parameters.timesteps;
        solver_kwargs=solver_kwargs,
    )
    particle_solutions = point_vortex_methods.calc_particle_solutions(
        ode_parameters.vortex_ic,
        ode_parameters.particle_ic,
        p,
        ode_parameters.timesteps;
        solver_kwargs=solver_kwargs,
    )
    return PointVortexParticleSolution(;
        initial_parameters=ode_parameters,
        vortex_solutions=vortex_solutions,
        particle_solutions=particle_solutions,
    )
end

# --- Poincaré maps ----------------------------------------------------------

"""
    particle_poincare(ode_parameters, hyperplane, n_points; kwargs...)
        -> ParticlePoincareMapSolution

Compute the Poincaré map of the particle part of the flow.

# Arguments
- `ode_parameters::PointVortexParticleODEParameters`;
- `hyperplane::Function` — scalar section function;
- `n_points::Int` — number of crossings to keep.

# Keyword arguments
- `n_transient::Int = 0` — crossings to discard as transient;
- `t_max::Float64 = 1e10` — maximum integration time;
- `solver_kwargs = (;)` — forwarded to `DE.solve`.

!!! note "return_time"
    This wrapper always stores matrices, so `return_time = true` is not
    supported here; use `point_vortex_methods.calc_particle_poincare`
    directly if crossing times are needed.
"""
function particle_poincare(
    ode_parameters::PointVortexParticleODEParameters,
    hyperplane::Function,
    n_points::Int;
    n_transient::Int=0,
    t_max::Float64=1e10,
    solver_kwargs=(;),
)
    solution = point_vortex_methods.calc_particle_poincare(
        ode_parameters.vortex_ic,
        ode_parameters.particle_ic,
        _rhs_parameters(ode_parameters),
        hyperplane,
        n_points;
        n_transient=n_transient,
        t_max=t_max,
        solver_kwargs=solver_kwargs,
        return_time=false,
    )
    return ParticlePoincareMapSolution(;
        initial_parameters=ode_parameters,
        poincare_maps=solution,
        hyperplane=hyperplane,
        n_points=n_points,
    )
end

"""
    particle_poincare_wrt_vortex(ode_parameters, hyperplane, n_points; kwargs...)
        -> ParticlePoincareMapSolution

Same as [`particle_poincare`](@ref), but the particle map is expressed
relative to the instantaneous mean position of the vortices.
"""
function particle_poincare_wrt_vortex(
    ode_parameters::PointVortexParticleODEParameters,
    hyperplane::Function,
    n_points::Int;
    n_transient::Int=0,
    t_max::Float64=1e10,
    solver_kwargs=(;),
)
    solution = point_vortex_methods.calc_particle_poincare_wrt_vortex(
        ode_parameters.vortex_ic,
        ode_parameters.particle_ic,
        _rhs_parameters(ode_parameters),
        hyperplane,
        n_points;
        n_transient=n_transient,
        t_max=t_max,
        solver_kwargs=solver_kwargs,
        return_time=false,
    )
    return ParticlePoincareMapSolution(;
        initial_parameters=ode_parameters,
        poincare_maps=solution,
        hyperplane=hyperplane,
        n_points=n_points,
    )
end

# --- scalar fields ----------------------------------------------------------

"""
    particle_recurrence_rate(ode_parameters; tol=1e-6, solver_kwargs) -> RecurrenceRateField

Recurrence rate of each particle trajectory over `ode_parameters.timesteps`.
"""
function particle_recurrence_rate(
    ode_parameters::PointVortexParticleODEParameters;
    tol::Float64=1e-6,
    solver_kwargs=(;),
)
    solution = point_vortex_methods.calc_particle_recurrence_rate(
        ode_parameters.vortex_ic,
        ode_parameters.particle_ic,
        _rhs_parameters(ode_parameters),
        ode_parameters.timesteps;
        tol=tol,
        solver_kwargs=solver_kwargs,
    )
    return RecurrenceRateField(;
        initial_parameters=ode_parameters,
        solution=solution,
        tol=tol,
    )
end

"""
    particle_recurrence_rate_wrt_vortex(ode_parameters; tol=1e-6, solver_kwargs)
        -> RecurrenceRateField

Recurrence rate of each particle trajectory measured relative to the
geometric centre of the vortex configuration.
"""
function particle_recurrence_rate_wrt_vortex(
    ode_parameters::PointVortexParticleODEParameters;
    tol::Float64=1e-6,
    solver_kwargs=(;),
)
    solution = point_vortex_methods.calc_particle_recurrence_rate_wrt_vortex(
        ode_parameters.vortex_ic,
        ode_parameters.particle_ic,
        _rhs_parameters(ode_parameters),
        ode_parameters.timesteps;
        tol=tol,
        solver_kwargs=solver_kwargs,
    )
    return ParticleRecurrenceRateField(;
        initial_parameters=ode_parameters,
        solution=solution,
        tol=tol,
    )
end

"""
    particle_finite_diff_ftle(ode_parameters, t; solver_kwargs) -> ParticleFTLEField

Finite-difference FTLE of each particle trajectory over the time horizon `t`.
"""
function particle_finite_diff_ftle(
    ode_parameters::PointVortexParticleODEParameters,
    t::Float64;
    solver_kwargs=(;),
)
    _check_positive(t, "t")
    return _build_field(
        ParticleFTLEField,
        point_vortex_methods.calc_particle_finite_diff_ftle,
        ode_parameters, :t, t;
        solver_kwargs=solver_kwargs,
    )
end

"""
    particle_central_diff_ftle(ode_parameters, h, t; solver_kwargs) -> ParticleFTLEField

Central-difference FTLE of each particle trajectory with step `h` over the
time horizon `t`.
"""
function particle_central_diff_ftle(
    ode_parameters::PointVortexParticleODEParameters,
    t::Float64,
    h::Float64;
    solver_kwargs=(;),
)
    _check_positive(t, "t")
    _check_positive(h, "h")
    solution = point_vortex_methods.calc_particle_central_diff_ftle(
        ode_parameters.vortex_ic,
        ode_parameters.particle_ic,
        _rhs_parameters(ode_parameters),
        t,
        h;
        solver_kwargs=solver_kwargs,
    )
    return ParticleFTLEField(;
        initial_parameters=ode_parameters,
        solution=solution,
        t=t,
    )
end


function particle_central_diff_ftle_grid(
    ode_parameters::PointVortexODEParameters,
    grid::ParticleInitialConditionGrid,
    t::Float64;
    solver_kwargs=(;),
)
    _check_positive(t, "t")

    a, b, c, d = grid.intervals
    nx, ny = grid.nx, grid.ny
    h_x = (b - a)/(nx - 1)
    h_y = (c - d)/(ny - 1)
    extended_grid = ParticleInitialConditionGrid(nx + 2, ny + 2, (a-h_x, b+h_x, c-h_y, d+h_y))
    solution = point_vortex_methods.calc_particle_central_diff_ftle_grid(
        ode_parameters.vortex_ic,
        particle_grid(extended_grid),
        _rhs_parameters(ode_parameters),
        t,
        nx+2,
        ny+2,
        h_x,
        h_y;
        solver_kwargs=solver_kwargs,
    )
    particle_ode_parameters = PointVortexParticleODEParameters(
        vortex_ic=ode_parameters.vortex_ic,
        particle_ic=particle_grid(grid),
        timesteps=ode_parameters.timesteps,
        parameters=ode_parameters.parameters
    )
    return ParticleFTLEField(;
        initial_parameters=particle_ode_parameters,
        solution=solution,
        t=t,
    )
end

function particle_central_diff_ftle_grid(
    ode_parameters::PointVortexODEParameters,
    grid::ParticleInitialConditionGrid,
    t::Vector{Float64};
    solver_kwargs=(;),
)
    # _check_positive(t, "t")

    a, b, c, d = grid.intervals
    nx, ny = grid.nx, grid.ny
    h_x = (b - a)/(nx - 1)
    h_y = (c - d)/(ny - 1)
    extended_grid = ParticleInitialConditionGrid(nx + 2, ny + 2, (a-h_x, b+h_x, c-h_y, d+h_y))
    solution = point_vortex_methods.calc_particle_central_diff_ftle_grid(
        ode_parameters.vortex_ic,
        particle_grid(extended_grid),
        _rhs_parameters(ode_parameters),
        t,
        nx+2,
        ny+2,
        h_x,
        h_y;
        solver_kwargs=solver_kwargs,
    )
    particle_ode_parameters = PointVortexParticleODEParameters(
        vortex_ic=ode_parameters.vortex_ic,
        particle_ic=particle_grid(grid),
        timesteps=ode_parameters.timesteps,
        parameters=ode_parameters.parameters
    )
    return ParticleFTLEField(;
        initial_parameters=particle_ode_parameters,
        solution=solution,
        t=maximum(t),
    )
end

function particle_five_point_diff_ftle(
    ode_parameters::PointVortexParticleODEParameters,
    h::Float64,
    t::Float64;
    solver_kwargs=(;),
)
    _check_positive(t, "t")
    _check_positive(h, "h")
    solution = point_vortex_methods.calc_particle_five_point_diff_ftle(
        ode_parameters.vortex_ic,
        ode_parameters.particle_ic,
        _rhs_parameters(ode_parameters),
        h,
        t;
        solver_kwargs=solver_kwargs,
    )
    return ParticleFTLEField(;
        initial_parameters=ode_parameters,
        solution=solution,
        t=t,
    )
end

"""
    particle_ld(ode_parameters, tau; solver_kwargs) -> ParticleLDField

Lagrangian descriptor of each particle trajectory over `[-tau, tau]`.
"""
function particle_ld(
    ode_parameters::PointVortexParticleODEParameters,
    tau::Float64;
    solver_kwargs=(;),
)
    _check_positive(tau, "tau")
    return _build_field(
        ParticleLDField,
        point_vortex_methods.calc_particle_ld,
        ode_parameters, :tau, tau;
        solver_kwargs=solver_kwargs,
    )
end

"""
    particle_distance(ode_parameters, t; solver_kwargs) -> ParticleDistanceField

Euclidean distance between the initial and final particle positions over `[0, t]`.
"""
function particle_distance(
    ode_parameters::PointVortexParticleODEParameters,
    t::Float64;
    solver_kwargs=(;),
)
    _check_positive(t, "t")
    return _build_field(
        ParticleDistanceField,
        point_vortex_methods.calc_particle_distance,
        ode_parameters, :t, t;
        solver_kwargs=solver_kwargs,
    )
end

"""
    particle_arclength(ode_parameters, t; solver_kwargs) -> ParticleArclengthField

Arc length travelled by each particle over `[0, t]`.
"""
function particle_arclength(
    ode_parameters::PointVortexParticleODEParameters,
    t::Float64;
    solver_kwargs=(;),
)
    _check_positive(t, "t")
    return _build_field(
        ParticleArclengthField,
        point_vortex_methods.calc_particle_arclength,
        ode_parameters, :t, t;
        solver_kwargs=solver_kwargs,
    )
end

"""
    particle_distance_arclength_ratio(ode_parameters, t; solver_kwargs)
        -> ParticleDistanceArclengthRatioField

Ratio `distance / arclength` for each particle over `[0, t]`.
"""
function particle_distance_arclength_ratio(
    ode_parameters::PointVortexParticleODEParameters,
    t::Float64;
    solver_kwargs=(;),
)
    _check_positive(t, "t")
    return _build_field(
        ParticleDistanceArclengthRatioField,
        point_vortex_methods.calc_particle_distance_arclength_ratio,
        ode_parameters, :t, t;
        solver_kwargs=solver_kwargs,
    )
end

"""
    particle_average_distance(ode_parameters, t; solver_kwargs)
        -> ParticleAverageDistanceField

Average distance travelled by each particle over `[0, t]`.
"""
function particle_average_distance(
    ode_parameters::PointVortexParticleODEParameters,
    t::Float64;
    solver_kwargs=(;),
)
    _check_positive(t, "t")
    return _build_field(
        ParticleAverageDistanceField,
        point_vortex_methods.calc_particle_average_distance,
        ode_parameters, :t, t;
        solver_kwargs=solver_kwargs,
    )
end