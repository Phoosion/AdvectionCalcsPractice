module PointVortexCalcs

# using Printf: Printf
# using DifferentialEquations: DifferentialEquations as DE
# using Dates: Dates
# using LinearAlgebra: LinearAlgebra
# using FiniteDifferences: FiniteDifferences
# using CairoMakie: CairoMakie
include("./point_vortex_methods/point_vortex_methods.jl")
include("structs.jl")
include("utilities.jl")
include("public_vortex_methods.jl")
include("public_particle_methods.jl")
include("visuals.jl")

end
