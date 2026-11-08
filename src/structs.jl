@kwdef mutable struct ParticleInitialConditionGrid
    nx::Int = 2^4 + 1
    ny::Int = 2^4 + 1
    intervals::Tuple{Float64,Float64,Float64,Float64} = (-1, 1, -1, 1)
    grid::Vector{Tuple{Float64,Float64}}
    ParticleInitialConditionGrid(nx, ny, intervals) = new(
        nx,
        ny,
        intervals,
        Iterators.product(
                collect(range(intervals[1], intervals[2], nx)),
                collect(range(intervals[3], intervals[4], ny)),
            ) |>
            collect |>
            vec
    )
end

@kwdef mutable struct PointVortexODEParameters
    vortex_ic::Vector{Tuple{Float64,Float64}}
    timesteps::Vector{Float64}
    parameters::@NamedTuple{omega::Vector{Float64}, alpha::Float64, beta::Float64}
end

@kwdef mutable struct PointVortexParticleODEParameters
    vortex_ic::Vector{Tuple{Float64,Float64}}
    particle_ic::Vector{Tuple{Float64,Float64}}
    timesteps::Vector{Float64}
    parameters::@NamedTuple{omega::Vector{Float64}, alpha::Float64, beta::Float64}
end



@kwdef struct PointVortexSolution
    initial_parameters::PointVortexODEParameters
    vortex_solutions::Union{Vector{Matrix{Float64}},Vector{Vector{Float64}}}
end

@kwdef struct PointVortexRecurrencePlot
    initial_parameters::PointVortexODEParameters
    solution::Union{Matrix{Float64},Vector{Float64}}
    tol::Float64
    axis::Array{Int,1}
end

# @kwdef struct PointVortexParticleRecurrenceRate
#     initial_parameters::PointVortexParticleODEParameters
#     solutions::Vector{Float64}
#     tol::Float64
#     axis::Array{Int,1}
# end

@kwdef struct PointVortexParticleSolution
    initial_parameters::PointVortexParticleODEParameters
    vortex_solutions::Union{Vector{Matrix{Float64}},Vector{Vector{Float64}}}
    particle_solutions::Union{Vector{Matrix{Float64}},Vector{Vector{Float64}}}
end

@kwdef struct VortexPoincareMapSolution
    initial_parameters::PointVortexODEParameters
    poincare_maps::Vector{Matrix{Float64}}
    n_points::Int
end

@kwdef struct ParticlePoincareMapSolution
    initial_parameters::PointVortexParticleODEParameters
    poincare_maps::Vector{Matrix{Float64}}
    hyperplane::Function
    n_points::Int
end

@kwdef struct ParticleFTLEField
    initial_parameters::PointVortexParticleODEParameters
    # solution::Union{Matrix{Float64},Vector{Float64}}
    solution::Union{Vector{Vector{Float64}},Vector{Float64}}
    t::Float64
end

@kwdef struct ParticleLDField
    initial_parameters::PointVortexParticleODEParameters
    # solution::Union{Matrix{Float64},Vector{Float64}}
    solution::Union{Vector{Vector{Float64}},Vector{Float64}}
    tau::Float64
end

@kwdef struct ParticleDistanceField
    initial_parameters::PointVortexParticleODEParameters
    # solution::Union{Matrix{Float64},Vector{Float64}}
    solution::Union{Vector{Vector{Float64}},Vector{Float64}}
    t::Float64
end

@kwdef struct ParticleArclengthField
    initial_parameters::PointVortexParticleODEParameters
    # solution::Union{Matrix{Float64},Vector{Float64}}
    solution::Union{Vector{Vector{Float64}},Vector{Float64}}
    t::Float64
end

@kwdef struct ParticleDistanceArclengthRatioField
    initial_parameters::PointVortexParticleODEParameters
    # solution::Union{Matrix{Float64},Vector{Float64}}
    solution::Union{Vector{Vector{Float64}},Vector{Float64}}
    t::Float64
end

@kwdef struct ParticleAverageDistanceField
    initial_parameters::PointVortexParticleODEParameters
    solution::Union{Vector{Vector{Float64}},Vector{Float64}}
end

@kwdef struct RecurrenceRateField
    initial_parameters::PointVortexParticleODEParameters
    # solution::Union{Matrix{Float64},Vector{Float64}}
    solution::Union{Vector{Vector{Float64}},Vector{Float64}}
    tol::Float64
end

ScalarFieldUnionType = Union{
    ParticleFTLEField,
    ParticleLDField,
    ParticleDistanceField,
    ParticleArclengthField,
    ParticleDistanceArclengthRatioField,
    ParticleAverageDistanceField,
    RecurrenceRateField
}
