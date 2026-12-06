using Pkg
Pkg.activate("../PointVortexCalcs")
include("../src/PointVortexCalcs.jl")
using .PointVortexCalcs
using BenchmarkTools
using Profile

BenchmarkTools.DEFAULT_PARAMETERS.seconds = 30
BenchmarkTools.DEFAULT_PARAMETERS.samples = 1e6
BenchmarkTools.DEFAULT_PARAMETERS.evals = 1
BenchmarkTools.DEFAULT_PARAMETERS.gctrial = true
BenchmarkTools.DEFAULT_PARAMETERS.gcsample = false

nv = 3
np = 2^2
u = rand(2(nv+np))
du = zeros(2(nv+np))
p = (omega=rand(nv), nv=nv, np=np)

rhs = PointVortexCalcs.point_vortex_methods.point_vortex_ode_rhs.point_vortex_multiple_particles_ode!


bench = @benchmarkable rhs(du, u, p, 0) setup=(
    du=100*(rand(2(nv+np)) .- 0.5), u=100*(rand(2(nv+np)) .- 0.5), p=(omega=rand(nv) .+ 1, nv=nv, np=np)
)


test = run(bench)

display(test)
