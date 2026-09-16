

function _make_ode_parameters(ode_system_parameters::PointVortexODEParameters)
    return (
        ode_system_parameters.parameters...,
        nv = length(ode_system_parameters.vortex_ic),
        np = 1,
    )
end

function vortex_solutions(
    ode_parameters::PointVortexODEParameters;
    solver_kwargs::NamedTuple,
)
    solutions = point_vortex_methods.calc_vortex_solutions(
        ode_parameters.vortex_ic,
        _make_ode_parameters(ode_parameters),
        ode_parameters.timesteps;
        solver_kwargs = solver_kwargs,
        parallel = false,
    )
    return PointVortexSolution(;
        initial_parameters = ode_parameters,
        vortex_solutions = solutions,
    )
end

function vortex_recurrence_plot(
    ode_parameters::PointVortexODEParameters,
    tol::Float64 = 1e-6;
    axis::Array{Int,1} = [1, 2],
    solver_kwargs::NamedTuple,
    parallel::Bool = false,
)
    solution = point_vortex_methods.calc_vortex_recurrence_plot(
        ode_system_parameters.vortex_ic,
        _make_ode_parameters(ode_system_parameters),
        ode_system_parameters.timesteps;
        tol = tol,
        axis = axis,
        solver_kwargs = solver_kwargs,
        parallel = false,
    )
    return PointVortexRecurrencePlot(;
        initial_parameters = ode_system_parameters,
        solution = solution,
        tol = tol,
        axis = axis,
    )
end
