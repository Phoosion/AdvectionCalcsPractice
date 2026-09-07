module VortexCalcs

include("structs.jl")
include("vortex_methods.jl")
include("particle_methods.jl")

using .vortex_methods:vortex_methods
using .particle_methods: particle_methods

end
