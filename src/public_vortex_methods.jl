# --- helpers ----------------------------------------------------------------

"""
    _rhs_parameters(ode_parameters::PointVortexODEParameters) -> NamedTuple

Expand the model parameters stored in `ode_parameters.parameters` with `nv`
(computed from `vortex_ic`) and `np = 0`.

If `parameters` already contains `nv` or `np`, the derived values take
precedence.
"""
function _rhs_parameters(ode_parameters::PointVortexODEParameters)
    nv = length(ode_parameters.vortex_ic)
    return merge(ode_parameters.parameters, (; nv=nv, np=0))
end

# --- full trajectory solutions ---------------------------------------------

"""
    vortex_solutions(ode_parameters; solver_kwargs) -> PointVortexSolution

Integrate the vortex-only system over `ode_parameters.timesteps` and return
the vortex trajectories wrapped in [`PointVortexSolution`](@ref).

# Arguments
- `ode_parameters::PointVortexODEParameters` — model parameters, vortex
  initial conditions, and output times.

# Keyword arguments
- `solver_kwargs = (;)` — forwarded to `DE.solve`.
"""
function vortex_solutions(
    ode_parameters::PointVortexODEParameters;
    solver_kwargs=(;),
)
    solutions = point_vortex_methods.calc_vortex_solutions(
        ode_parameters.vortex_ic,
        _rhs_parameters(ode_parameters),
        ode_parameters.timesteps;
        solver_kwargs=solver_kwargs,
    )
    return PointVortexSolution(;
        initial_parameters=ode_parameters,
        vortex_solutions=solutions,
    )
end