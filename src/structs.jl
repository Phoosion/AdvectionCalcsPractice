@kwdef mutable struct ParticleInitialConditionGrid
    nx::Int = 2^4 + 1
    ny::Int = 2^4 + 1
    intervals::Tuple{Float64,Float64,Float64,Float64} = (-1, 1, -1, 1)
    grid::Array{Tuple{Float64,Float64},1}
    ParticleInitialConditionGrid(nx, ny, intervals) = new(
        nx,
        ny,
        intervals,
        Iterators.product(
            collect(range(intervals[1], intervals[2], nx)),
            collect(range(intervals[3], intervals[4], ny)),
            ) |>
                collect |>
                    vec,
                )
end

@kwdef mutable struct PointVortexODEParameters
    vortex_ic::Array{Tuple{Float64,Float64},1}
    timesteps::Array{Float64,1}
    parameters::@NamedTuple{omega::Array{Float64,1}, alpha::Float64, beta::Float64}
end

@kwdef mutable struct PointVortexParticleODEParameters
    vortex_ic::Array{Tuple{Float64,Float64},1}
    particle_ic::Union{Array{Tuple{Float64,Float64},1},ParticleInitialConditionGrid}
    timesteps::Array{Float64,1}
    parameters::@NamedTuple{omega::Array{Float64,1}, alpha::Float64, beta::Float64}
end



@kwdef struct PointVortexSolution
    initial_parameters::PointVortexODEParameters
    vortex_solutions::Union{Array{Matrix{Float64},1},Array{Array{Float64,1},1}}
end

@kwdef struct PointVortexRecurrencePlot
    initial_parameters::PointVortexODEParameters
    solution::Union{Matrix{Float64},Array{Float64,1}}
    tol::Float64
    axis::Array{Int,1}
end

@kwdef struct PointVortexParticleRecurrenceRate
    initial_parameters::PointVortexParticleODEParameters
    solutions::Array{Float64,1}
    tol::Float64
    axis::Array{Int,1}
end

@kwdef struct PointVortexParticleSolution
    initial_parameters::PointVortexParticleODEParameters
    vortex_solutions::Union{Array{Matrix{Float64},1},Array{Array{Float64,1},1}}
    particle_solutions::Union{Array{Matrix{Float64},1},Array{Array{Float64,1},1}}
end

@kwdef struct VortexPoincareMapSolution
    initial_parameters::PointVortexODEParameters
    poincare_maps::Array{Matrix{Float64},1}
    n_points::Int
end

@kwdef struct ParticlePoincareMapSolution
    initial_parameters::PointVortexParticleODEParameters
    poincare_maps::Array{Matrix{Float64},1}
    hyperplane::Function
    n_points::Int
end

@kwdef struct ParticleFTLEField
    initial_parameters::PointVortexParticleODEParameters
    solution::Union{Matrix{Float64},Array{Float64,1}}
    t::Float64
end

@kwdef struct ParticleLDField
    initial_parameters::PointVortexParticleODEParameters
    solution::Union{Matrix{Float64},Array{Float64,1}}
    tau::Float64
end

@kwdef struct ParticleDistanceField
    initial_parameters::PointVortexParticleODEParameters
    solution::Union{Matrix{Float64},Array{Float64,1}}
    t::Float64
end

@kwdef struct ParticleArclengthField
    initial_parameters::PointVortexParticleODEParameters
    solution::Union{Matrix{Float64},Array{Float64,1}}
    t::Float64
end

@kwdef struct ParticleDistanceArclengthRatioField
    initial_parameters::PointVortexParticleODEParameters
    solution::Union{Matrix{Float64},Array{Float64,1}}
    t::Float64
end

@kwdef struct ParticleAverageDistanceField
    initial_parameters::PointVortexParticleODEParameters
    solution::Union{Vector{Vector{Float64}},Array{Float64,1}}
end

@kwdef struct RecurrenceRateField
    initial_parameters::PointVortexParticleODEParameters
    solution::Union{Matrix{Float64},Array{Float64,1}}
    tol::Float64
end

