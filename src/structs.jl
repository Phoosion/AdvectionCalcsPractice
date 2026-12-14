# --- particle grid ----------------------------------------------------------

"""
    ParticleInitialConditionGrid

Rectangular grid of particle initial conditions.

The grid points themselves are not stored; use [`particle_grid`](@ref) to
materialise them. This keeps the struct immutable and avoids the risk of
`grid` diverging from `nx`/`ny`/`intervals`.

# Fields
- `nx::Int` — number of points along `x`;
- `ny::Int` — number of points along `y`;
- `intervals::NTuple{4,Float64}` — `(xmin, xmax, ymin, ymax)`.
"""
@kwdef struct ParticleInitialConditionGrid
    nx::Int = 2^4 + 1
    ny::Int = 2^4 + 1
    intervals::NTuple{4,Float64} = (-1.0, 1.0, -1.0, 1.0)
end

"""
    particle_grid(g::ParticleInitialConditionGrid) -> Vector{Tuple{Float64,Float64}}

Materialise the grid points of `g` in row-major order (x varies fastest).
"""
function particle_grid(g::ParticleInitialConditionGrid)
    xs = range(g.intervals[1], g.intervals[2], g.nx)
    ys = range(g.intervals[3], g.intervals[4], g.ny)
    return vec(collect(Iterators.product(xs, ys)))
end

# --- parameters -------------------------------------------------------------

"""
    PointVortexODEParameters

Parameters for the vortex-only ODE.

# Fields
- `vortex_ic::Vector{Tuple{Float64,Float64}}` — vortex initial positions;
- `timesteps::Vector{Float64}` — output times;
- `parameters::NamedTuple` — model parameters (`nv`, `omega`, …).
"""
@kwdef struct PointVortexODEParameters
    vortex_ic::Vector{Tuple{Float64,Float64}}
    timesteps::Vector{Float64}
    parameters::NamedTuple
end

"""
    PointVortexParticleODEParameters

Parameters for the vortex + passive-particle ODE.

# Fields
- `vortex_ic::Vector{Tuple{Float64,Float64}}` — vortex initial positions;
- `particle_ic::Vector{Tuple{Float64,Float64}}` — particle initial positions;
- `timesteps::Vector{Float64}` — output times;
- `parameters::NamedTuple` — model parameters (`nv`, `omega`, …).
"""
@kwdef struct PointVortexParticleODEParameters
    vortex_ic::Vector{Tuple{Float64,Float64}}
    particle_ic::Vector{Tuple{Float64,Float64}}
    timesteps::Vector{Float64}
    parameters::NamedTuple
end

# --- trajectory solutions ---------------------------------------------------

"""
    PointVortexSolution

Vortex trajectories for a given parameter set.

# Fields
- `initial_parameters::PointVortexODEParameters`;
- `vortex_solutions::Vector{Matrix{Float64}}` — one `2 × length(timesteps)`
  matrix per vortex.
"""
@kwdef struct PointVortexSolution
    initial_parameters::PointVortexODEParameters
    vortex_solutions::Vector{Matrix{Float64}}
end

"""
    PointVortexParticleSolution

Vortex and particle trajectories for a given parameter set.

# Fields
- `initial_parameters::PointVortexParticleODEParameters`;
- `vortex_solutions::Vector{Matrix{Float64}}` — one matrix per vortex;
- `particle_solutions::Vector{Matrix{Float64}}` — one matrix per particle.
"""
@kwdef struct PointVortexParticleSolution
    initial_parameters::PointVortexParticleODEParameters
    vortex_solutions::Vector{Matrix{Float64}}
    particle_solutions::Vector{Matrix{Float64}}
end

# --- recurrence plot --------------------------------------------------------

"""
    PointVortexRecurrencePlot

Recurrence plot of a single trajectory.

# Fields
- `initial_parameters::PointVortexODEParameters`;
- `plot::Union{Matrix{Float64},Vector{Float64}}` — recurrence matrix (or its
  vectorised form);
- `tol::Float64` — recurrence tolerance;
- `axis::Vector{Int}` — axis indices used to build the plot.
"""
@kwdef struct PointVortexRecurrencePlot
    initial_parameters::PointVortexODEParameters
    plot::Union{Matrix{Float64},Vector{Float64}}
    tol::Float64
    axis::Vector{Int}
end

# --- Poincaré maps ----------------------------------------------------------

"""
    VortexPoincareMapSolution

Poincaré map of the vortex-only flow.

# Fields
- `initial_parameters::PointVortexODEParameters`;
- `poincare_maps::Vector{Matrix{Float64}}` — one `2nv × n_points` matrix per
  section (typically one);
- `n_points::Int` — requested number of section crossings.
"""
@kwdef struct VortexPoincareMapSolution
    initial_parameters::PointVortexODEParameters
    poincare_maps::Vector{Matrix{Float64}}
    n_points::Int
end

"""
    ParticlePoincareMapSolution

Poincaré map of the particle part of the vortex + particle flow.

# Fields
- `initial_parameters::PointVortexParticleODEParameters`;
- `poincare_maps::Vector{Matrix{Float64}}` — one `2 × n_points` matrix per
  particle;
- `hyperplane::Function` — section function used to compute the map;
- `n_points::Int` — requested number of section crossings.
"""
@kwdef struct ParticlePoincareMapSolution
    initial_parameters::PointVortexParticleODEParameters
    poincare_maps::Vector{Matrix{Float64}}
    hyperplane::Function
    n_points::Int
end

# --- scalar fields on the particle grid -------------------------------------

"""
    AbstractParticleScalarField

Supertype of all scalar fields defined on the particle initial-condition grid.
Concrete subtypes carry the field values in `solution::Vector{Float64}`
(one value per grid point) together with the time/tolerance parameter that
defines the field.
"""
abstract type AbstractParticleScalarField end

"""
    ParticleFTLEField

Finite-time Lyapunov exponent field on the particle grid.

# Fields
- `initial_parameters::PointVortexParticleODEParameters`;
- `solution::Vector{Float64}` — FTLE per grid point;
- `t::Float64` — FTLE horizon.
"""
@kwdef struct ParticleFTLEField <: AbstractParticleScalarField
    initial_parameters::PointVortexParticleODEParameters
    solution::Vector{Float64}
    t::Float64
end

"""
    ParticleLDField

Lagrangian descriptor field on the particle grid.

# Fields
- `initial_parameters::PointVortexParticleODEParameters`;
- `solution::Vector{Float64}` — LD value per grid point;
- `tau::Float64` — half-width of the time window `[-tau, tau]`.
"""
@kwdef struct ParticleLDField <: AbstractParticleScalarField
    initial_parameters::PointVortexParticleODEParameters
    solution::Vector{Float64}
    tau::Float64
end

"""
    ParticleDistanceField

Particle displacement field: distance between the initial and final position
over `[0, t]`.

# Fields
- `initial_parameters::PointVortexParticleODEParameters`;
- `solution::Vector{Float64}` — distance per grid point;
- `t::Float64` — final time.
"""
@kwdef struct ParticleDistanceField <: AbstractParticleScalarField
    initial_parameters::PointVortexParticleODEParameters
    solution::Vector{Float64}
    t::Float64
end

"""
    ParticleArclengthField

Particle arc-length field over `[0, t]`.

# Fields
- `initial_parameters::PointVortexParticleODEParameters`;
- `solution::Vector{Float64}` — arc length per grid point;
- `t::Float64` — final time.
"""
@kwdef struct ParticleArclengthField <: AbstractParticleScalarField
    initial_parameters::PointVortexParticleODEParameters
    solution::Vector{Float64}
    t::Float64
end

"""
    ParticleDistanceArclengthRatioField

Ratio `distance / arclength` field over `[0, t]`.

# Fields
- `initial_parameters::PointVortexParticleODEParameters`;
- `solution::Vector{Float64}` — ratio per grid point;
- `t::Float64` — final time.
"""
@kwdef struct ParticleDistanceArclengthRatioField <: AbstractParticleScalarField
    initial_parameters::PointVortexParticleODEParameters
    solution::Vector{Float64}
    t::Float64
end

"""
    ParticleAverageDistanceField

Average distance field over `[0, t]`.

# Fields
- `initial_parameters::PointVortexParticleODEParameters`;
- `solution::Vector{Float64}` — average distance per grid point;
- `t::Float64` — averaging horizon.
"""
@kwdef struct ParticleAverageDistanceField <: AbstractParticleScalarField
    initial_parameters::PointVortexParticleODEParameters
    solution::Vector{Float64}
    t::Float64
end

"""
    RecurrenceRateField

Recurrence-rate field on the particle grid.

# Fields
- `initial_parameters::PointVortexParticleODEParameters`;
- `solution::Vector{Float64}` — recurrence rate per grid point;
- `tol::Float64` — recurrence tolerance.
"""
@kwdef struct ParticleRecurrenceRateField <: AbstractParticleScalarField
    initial_parameters::PointVortexParticleODEParameters
    solution::Vector{Float64}
    tol::Float64
end

"""
    ScalarFieldUnionType

Alias for [`AbstractParticleScalarField`](@ref), kept for backward
compatibility with code that dispatches on `ScalarFieldUnionType`.
"""
const ScalarFieldUnionType = AbstractParticleScalarField