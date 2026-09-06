module VortexCalcs

using Dates: Dates

import DifferentialEquations as DE

export calc_vortex_solutions,
    calc_particle_solutions,
    calc_vortex_poincare,
    calc_particle_ftle,
    calc_particle_finite_diff_ftle,
    calc_particle_ld,
    calc_particle_distance,
    calc_particle_arclength,
    calc_ode,
    calc_recurrence_plot,
    particle_velocity,
    point_vortex_ode!,
    PointVortexODEParameters,
    ParticleInitialConditionGrid,
    PointVortexSolution,
    PoincareMapSolution,
    FTLEField,
    LDField,
    RecurrenceRateField,
    DistanceArclengthRatioField,
    DistanceField

include("structs.jl")
include("point_vortex_ode_rhs.jl")
include("point_vortex_methods.jl")

end
