
function _make_ode_parameters(ode_system_parameters::PointVortexParticleODEParameters)
    return (
        ode_system_parameters.parameters...,
        nv = length(ode_system_parameters.vortex_ics),
        np = 1,
    )
end

function particle_solutions(
    ode_parameters::PointVortexParticleODEParameters;
    solver_kwargs::NamedTuple,
    parallel::Bool = false,
)
    vortex_solutions = point_vortex_methods.calc_vortex_solutions(
        ode_system_parameters.vortex_ic,
        _make_ode_parameters(ode_system_parameters),
        ode_system_parameters.timesteps;
        solver_kwargs = solver_kwargs,
        parallel = false,
    )
    particle_solution = point_vortex_methods.calc_particle_solutions(
        ode_parameters.vortex_ic,
        ode_parameters.particle_ic,
        _make_ode_parameters(ode_parameters),
        ode_parameters.timesteps;
        solver_kwargs = solver_kwargs,
        parallel = parallel,
    )
    return PointVortexParticleSolution(;
        initial_parameters = ode_parameters,
        vortex_solutions = vortex_solutions,
        particle_solutions = particle_solution,
    )
end

function particle_poincare(
    ode_parameters::PointVortexParticleODEParameters,
    hyperplane::Function,
    n_points::Int;
    t_max::Float64 = 1e6,
    solver_kwargs::NamedTuple,
    return_time::Bool = false,
    parallel::Bool = false,
)
    solution = point_vortex_methods.calc_particle_poincare(
        ode_parameters.vortex_ic,
        ode_parameters.particle_ic,
        _make_ode_parameters(ode_parameters);
        hyperplane = hyperplane,
        n_points = n_points,
        t_max = t_max,
        solver_kwargs = solver_kwargs,
        return_time = return_time,
        parallel = paralle,
    )
    return ParticlePoincareMapSolution(;
        initial_parameters = ode_parameters,
        poincare_maps = solution,
        hyperplane = hyperplane,
        n_points = n_points,
    )
end

function particle_recurrence_rate(
    ode_parameters::PointVortexParticleODEParameters,
    tol::Float64 = 1e-6;
    axis::Array{Int,1} = [1, 2],
    solver_kwargs::NamedTuple,
    parallel::Bool = false,
)
    solution = point_vortex_methods.calc_particle_recurrence_rate(
        ode_parameters.vortex_ic,
        ode_parameters.particle_ic,
        _make_ode_parameters(ode_parameters),
        ode_parameters.timesteps;
        tol = tol,
        axis = axos,
        solver_kwargs = solver_kwargs,
        parallel = parallel,
    )
    return PointVortexParticleRecurrenceRate(;
        initial_parameters = ode_parameters,
        solutions = solution,
        tol = tol,
        axis = axis,
    )
end

function particle_finite_diff_ftle(
    ode_parameters::PointVortexParticleODEParameters,
    t::Float64;
    solver_kwargs::NamedTuple,
    parallel::Bool = false,
)
    solution = point_vortex_methods.calc_particle_finite_diff_ftle(
        ode_parameters.vortex_ic,
        ode_parameters.particle_ic,
        _make_ode_parameters(ode_parameters),
        t;
        solver_kwargs = solver_kwargs,
        parallel = parallel,
    )
    return ParticleFTLEField(;
        initial_parameters = ode_parameters,
        solution = solution,
        t = t,
    )
end

function particle_ld(
    ode_parameters::PointVortexParticleODEParameters,
    tau::Float64;
    solver_kwargs::NamedTuple,
    parallel::Bool = false,
)
    solution = point_vortex_methods.calc_particle_ld(
        ode_parameters.vortex_ic,
        ode_parameters.particle_ic,
        _make_ode_parameters(ode_parameters),
        tau;
        solver_kwargs = solver_kwargs,
        parallel = parallel,
    )

    return ParticleLDField(;
        initial_parameters = ode_parameters,
        solution = solution,
        tau = tau,
    )
end

function particle_distance(
    ode_parameters::PointVortexParticleODEParameters,
    t::Float64;
    solver_kwargs::NamedTuple,
    parallel::Bool = false,
)
    solution = point_vortex_methods.calc_particle_distance(
        ode_parameters.vortex_ic,
        ode_parameters.particle_ic,
        _make_ode_parameters(ode_parameters),
        t;
        solver_kwargs = solver_kwargs,
        parallel = parallel,
    )
    return ParticleDistanceField(;
        initial_parameters = ode_parameters,
        solution = solution,
        t = t,
    )
end

function particle_arclength(
    ode_parameters::PointVortexParticleODEParameters,
    t::Float64;
    solver_kwargs::NamedTuple,
    parallel::Bool = false,
)
    solution = point_vortex_methods.calc_particle_arclength(
        ode_parameters.vortex_ic,
        ode_parameters.particle_ic,
        _make_ode_parameters(ode_parameters),
        t;
        solver_kwargs = solver_kwargs,
        parallel = parallel,
    )
    return ParticleArclengthField(;
        initial_parameters = ode_parameters,
        solution = solution,
        t = t,
    )
end

function particle_distance_arclength_ratio(
    ode_parameters::PointVortexParticleODEParameters,
    t::Float64;
    solver_kwargs::NamedTuple,
    parallel::Bool = false,
)
    solution = point_vortex_methods.calc_particle_distance_arclength_ratio(
        ode_parameters.vortex_ic,
        ode_parameters.particle_ic,
        _make_ode_parameters(ode_parameters),
        t;
        solver_kwargs = solver_kwargs,
        parallel = parallel,
    )
    return ParticleDistanceArclengthRatioField(;
        initial_parameters = ode_parameters,
        solution = solution,
        t = t,
    )
end

function particle_average_distance(
    ode_parameters::PointVortexParticleODEParameters,
    t::Float64;
    solver_kwargs::NamedTuple,
    parallel::Bool = false,
)
    solution = point_vortex_methods.calc_particle_average_distance(
        ode_parameters.vortex_ic,
        ode_parameters.particle_ic,
        _make_ode_parameters(ode_parameters),
        t;
        solver_kwargs = solver_kwargs,
        parallel = parallel,
    )
    return ParticleDistanceArclengthRatioField(;
        initial_parameters = ode_parameters,
        solution = solution,
        t = t,
    )
end
