using Pkg
Pkg.activate("/home/meitariqua/Projects/code/julia/VortexCalcs/PointVortexCalcs/")
using BenchmarkTools

@inline function point_vortex_force(x::SubArray{Float64,1}, y::SubArray{Float64,1}, i::Int, j::Int)
    @inbounds delta_x = x[i] - x[j]
    @inbounds delta_y = y[i] - y[j]
    inv_r = 1/((delta_x)^2 + (delta_y)^2)
    return [-delta_y*inv_r, delta_x*inv_r]
end

@inline function point_vortex_force2!(fx::Ref{Float64}, fy::Ref{Float64}, x::SubArray{Float64,1}, y::SubArray{Float64,1}, i::Int, j::Int)
    @inbounds delta_x = x[i] - x[j]
    @inbounds delta_y = y[i] - y[j]
    inv_r = 1/((delta_x)^2 + (delta_y)^2)
    @inbounds fx[] = -delta_y*inv_r
    @inbounds fy[] = delta_x*inv_r
    return nothing
end

function point_vortex_ode!(du, u, p, t)
    (; omega, nv) = p
    du .= 0
    dx = @view du[1:2:2nv]
    dy = @view du[2:2:2nv]
    x = @view u[1:2:2nv]
    y = @view u[2:2:2nv]

    @inbounds for i=1:(nv-1)
        for j=((i+1):nv)
            fx, fy = point_vortex_force(x, y, i, j)
            dx[i] += omega[j]*fx
            dy[i] += omega[j]*fy
            dx[j] -= omega[i]*fx
            dy[j] -= omega[i]*fy
        end
    end
    @inbounds du ./= (2pi)
    return nothing
end


function point_vortex_single_particle_ode!(du, u, p, t)
    (; omega, nv) = p
    @inbounds du .= 0
    dx = @view du[1:2:end]
    dy = @view du[2:2:end]
    x = @view u[1:2:end]
    y = @view u[2:2:end]

    @inbounds for i=1:(nv-1)
        for j=((i+1):nv)
            fx, fy = point_vortex_force(x, y, i, j)
            dx[i] += omega[j]*fx
            dy[i] += omega[j]*fy
            dx[j] -= omega[i]*fx
            dy[j] -= omega[i]*fy
        end
    end

    @inbounds for i=1:nv
        fx, fy = point_vortex_force(x, y, nv+1, i)
        dx[nv+1] += omega[i]*fx
        dy[nv+1] += omega[i]*fy
    end
    @inbounds du ./= (2pi)
    return nothing
end

function point_vortex_multiple_particles_ode!(du, u, p, t)
    (; omega, nv, np) = p
    du .= 0
    dx = @view du[1:2:end]
    dy = @view du[2:2:end]
    x = @view u[1:2:end]
    y = @view u[2:2:end]

    @inbounds for i=1:(nv-1)
        for j=((i+1):nv)
            fx, fy = point_vortex_force(x, y, i, j)
            dx[i] += omega[j]*fx
            dy[i] += omega[j]*fy
            dx[j] -= omega[i]*fx
            dy[j] -= omega[i]*fy
        end
    end

    @inbounds for i=(1:np) .+ nv
        for j=1:nv
            fx, fy = point_vortex_force(x, y, i, j)
            dx[i] += omega[j]*fx
            dy[i] += omega[j]*fy
        end
    end
    @inbounds du ./= (2pi)
    return nothing
end


function point_vortex_multiple_particles_ode2!(du, u, p, t)
    (; omega, nv, np) = p
    du .= 0
    dx = @view du[1:2:end]
    dy = @view du[2:2:end]
    x = @view u[1:2:end]
    y = @view u[2:2:end]
    fx = Ref{Float64}(0)
    fy = Ref{Float64}(0)
    @inbounds for i=1:(nv-1)
        for j=((i+1):nv)
            point_vortex_force2!(fx, fy, x, y, i, j)
            dx[i] += omega[j]*fx[]
            dy[i] += omega[j]*fy[]
            dx[j] -= omega[i]*fx[]
            dy[j] -= omega[i]*fy[]
        end
    end

    @inbounds for i=(1:np) .+ nv
        for j=1:nv
            point_vortex_force2!(fx, fy, x, y, i, j)
            dx[i] += omega[j]*fx[]
            dy[i] += omega[j]*fy[]
        end
    end
    @inbounds du ./= (2pi)
    return nothing
end



BenchmarkTools.DEFAULT_PARAMETERS.seconds = 30
BenchmarkTools.DEFAULT_PARAMETERS.samples = 1e6
BenchmarkTools.DEFAULT_PARAMETERS.evals = 1
BenchmarkTools.DEFAULT_PARAMETERS.gctrial = true
BenchmarkTools.DEFAULT_PARAMETERS.gcsample = false

nv = 2^9
np = 2^9
u = rand(2(nv+np))
du = zeros(2(nv+np))
p = (omega=rand(nv), nv=nv, np=np)


point_vortex_multiple_particles_ode!(du, u, p, 0)
res_du = copy(du)
du .= 0
point_vortex_multiple_particles_ode2!(du, u, p, 0)
all(res_du .≈ du) |> println


bench = @benchmarkable point_vortex_multiple_particles_ode!(du, u, p, 0) setup=(
    du=100*(rand(2(nv+np)) .- 0.5), u=100*(rand(2(nv+np)) .- 0.5), p=(omega=rand(nv) .+ 1, nv=nv, np=np)
)


test1 = run(bench)

display(test1)

bench = @benchmarkable point_vortex_multiple_particles_ode2!(du, u, p, 0) setup=(
    du=100*(rand(2(nv+np)) .- 0.5), u=100*(rand(2(nv+np)) .- 0.5), p=(omega=rand(nv) .+ 1, nv=nv)
)


test2 = run(bench)

display(test2)

judge(median(test2), median(test1)) |> display