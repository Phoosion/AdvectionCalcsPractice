module point_vortex_ode_rhs

export point_vortex_ode!
export point_vortex_single_particle_ode!
export point_vortex_single_particle_ld_ode!
export point_vortex_single_particle_arclength_ode!
export point_vortex_single_particle_avg_distance_ode!
export point_vortex_multiple_particles_ode!

@inline function point_vortex_force(x::SubArray{Float64,1}, y::SubArray{Float64,1}, i::Int, j::Int)
    @inbounds delta_x = x[i] - x[j]
    @inbounds delta_y = y[i] - y[j]
    inv_r = 1/((delta_x)^2 + (delta_y)^2 + 1e-3)
    return [-delta_y*inv_r, delta_x*inv_r]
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

    @inbounds for i=1:nv
        fx, fy = point_vortex_force(x, y, nv+1, i)
        dx[nv+1] += omega[i]*fx
        dy[nv+1] += omega[i]*fy
    end
    @inbounds du ./= (2pi)
    return nothing
end


function point_vortex_single_particle_ld_ode!(du, u, p, t)
    (; nv) = p
    du_main = @view du[1:2(nv+1)]
    u_main = @view u[1:2(nv+1)]
    point_vortex_single_particle_ode!(du_main, u_main, p, t)
    du[end] = sqrt(abs(du[2nv+1])) + sqrt(abs(du[2nv+2]))
    return nothing
end

function point_vortex_single_particle_arclength_ode!(du, u, p, t)
    (; nv) = p
    du_main = @view du[1:2(nv+1)]
    u_main = @view u[1:2(nv+1)]
    point_vortex_single_particle_ode!(du_main, u_main, p, t)
    du[end] = sqrt(du[2nv+1]^2 + du[2nv+2]^2)
    return nothing
end

function point_vortex_single_particle_avg_distance_ode!(du, u, p, t)
    (; nv) = p
    du_main = @view du[1:2(nv+1)]
    u_main = @view u[1:2(nv+1)]
    point_vortex_single_particle_ode!(du_main, u_main, p, t)
    du[end] = sqrt((u[2(nv)+1] - u[2(nv+1)+1])^2 + (u[2(nv)+2] - u[2(nv+1)+2])^2)
    du[2(nv+1)+2] = 0
    du[2(nv+1)+1] = 0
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

# function point_vortex_particle_tangent_ode!(du, u, p, t)
#     (; omega, alpha, beta, nv, np) = p

#     n = nv + np
#     (vortex_x, vortex_y, vortex_dx, vortex_dy) = _gen_vortex_views(u, du, nv)
#     (particle_x, particle_y, particle_dx, particle_dy) = _gen_particle_views(u, du, nv, np)
#     tangent_x = @view u[(2n+1):2:(2n+4np)]
#     tangent_y = @view u[(2n+2):2:(2n+4np)]
#     tangent_dx = @view du[(2n+1):2:(2n+4np)]
#     tangent_dy = @view du[(2n+2):2:(2n+4np)]

#     _point_vortex_particle_tangent_rhs!(
#         vortex_dx,
#         vortex_dy,
#         particle_dx,
#         particle_dy,
#         vortex_x,
#         vortex_y,
#         particle_x,
#         particle_y,
#         tangent_dx,
#         tangent_dy,
#         tangent_x,
#         tangent_y,
#         omega,
#         alpha,
#         beta,
#     )

#     return nothing
# end



end
