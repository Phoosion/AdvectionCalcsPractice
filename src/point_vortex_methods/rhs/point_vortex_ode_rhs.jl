module point_vortex_ode_rhs

include("./compute_rhs.jl")

# using .compute_rhs: compute_rhs

export point_vortex_ode!
export point_vortex_particle_ode!
export point_vortex_particle_arclength_ode!
export point_vortex_particle_ld_ode!
export point_vortex_particle_avg_distance_ode!
export point_vortex_particle_tangent_ode!

@views function _gen_particle_views(
    u::Vector{Float64},
    du::Vector{Float64},
    nv::Int,
    np::Int
)
    return (
        particle_x=u[(2nv+1):2:2(nv+np)],
        particle_y=u[(2nv+2):2:2(nv+np)],
        particle_dx=du[(2nv+1):2:2(nv+np)],
        particle_dy=du[(2nv+2):2:2(nv+np)],
    )
end

@views function _gen_vortex_views(u::Vector{Float64}, du::Vector{Float64}, nv::Int)
    return (
        vortex_x=u[1:2:2nv],
        vortex_y=u[2:2:2nv],
        vortex_dx=du[1:2:2nv],
        vortex_dy=du[2:2:2nv],
    )
end

function _point_vortex_rhs!(
    vortex_dx::SubArray{Float64},
    vortex_dy::SubArray{Float64},
    vortex_x::SubArray{Float64},
    vortex_y::SubArray{Float64},
    omega,
    alpha,
    beta
)
    compute_rhs.compute_point_vortex_rhs!(
        vortex_dx,
        vortex_dy,
        vortex_x,
        vortex_y,
        omega,
        alpha,
        beta,
    )
    return nothing
end

function _point_vortex_particle_rhs!(
    vortex_dx::SubArray{Float64},
    vortex_dy::SubArray{Float64},
    particle_dx::SubArray{Float64},
    particle_dy::SubArray{Float64},
    vortex_x::SubArray{Float64},
    vortex_y::SubArray{Float64},
    particle_x::SubArray{Float64},
    particle_y::SubArray{Float64},
    omega,
    alpha,
    beta,
)
    compute_rhs.compute_point_vortex_rhs!(
        vortex_dx,
        vortex_dy,
        vortex_x,
        vortex_y,
        omega,
        alpha,
        beta,
    )
    compute_rhs.compute_particle_rhs!(
        particle_dx,
        particle_dy,
        particle_x,
        particle_y,
        vortex_x,
        vortex_y,
        omega,
        alpha,
        beta,
    )
    return nothing
end

function _point_vortex_particle_tangent_rhs!(
    vortex_dx::SubArray{Float64},
    vortex_dy::SubArray{Float64},
    particle_dx::SubArray{Float64},
    particle_dy::SubArray{Float64},
    vortex_x::SubArray{Float64},
    vortex_y::SubArray{Float64},
    particle_x::SubArray{Float64},
    particle_y::SubArray{Float64},
    tangent_dx::SubArray{Float64},
    tangent_dy::SubArray{Float64},
    tangent_x::SubArray{Float64},
    tangent_y::SubArray{Float64},
    omega,
    alpha,
    beta,
)
    compute_rhs.compute_point_vortex_rhs!(
        vortex_dx,
        vortex_dy,
        vortex_x,
        vortex_y,
        omega,
        alpha,
        beta,
    )
    compute_rhs.compute_particle_and_tangent_rhs!(
        particle_dx,
        particle_dy,
        particle_x,
        particle_y,
        tangent_dx,
        tangent_dy,
        tangent_x,
        tangent_y,
        vortex_x,
        vortex_y,
        omega,
        alpha,
        beta,
    )

    return nothing
end

function point_vortex_ode!(du, u, p, t)
    (omega, alpha, beta, nv, np) = p
    (vortex_x, vortex_y, vortex_dx, vortex_dy) = _gen_vortex_views(u, du, nv)
    _point_vortex_rhs!(vortex_dx, vortex_dy, vortex_x, vortex_y, omega, alpha, beta)
    return nothing
end

function point_vortex_particle_ode!(du, u, p, t)
    (omega, alpha, beta, nv, np) = p
    (vortex_x, vortex_y, vortex_dx, vortex_dy) = _gen_vortex_views(u, du, nv)
    (particle_x, particle_y, particle_dx, particle_dy) = _gen_particle_views(u, du, nv, np)
    _point_vortex_particle_rhs!(
        vortex_dx,
        vortex_dy,
        particle_dx,
        particle_dy,
        vortex_x,
        vortex_y,
        particle_x,
        particle_y,
        omega,
        alpha,
        beta,
    )
    return nothing
end

function point_vortex_particle_ld_ode!(du, u, p, t)
    (omega, alpha, beta, nv, np) = p
    vortex_x, vortex_y, vortex_dx, vortex_dy = _gen_vortex_views(u, du, nv)
    particle_x, particle_y, particle_dx, particle_dy = _gen_particle_views(u, du, nv, np)
    d_ld = @view du[(2(nv+np)+1):(2(nv+np)+np)]

    _point_vortex_particle_rhs!(
        vortex_dx,
        vortex_dy,
        particle_dx,
        particle_dy,
        vortex_x,
        vortex_y,
        particle_x,
        particle_y,
        omega,
        alpha,
        beta,
    )

    d_ld .= sqrt.(abs.(particle_dx)) .+ sqrt.(abs.(particle_dy))

    return nothing
end

function point_vortex_particle_arclength_ode!(du, u, p, t)
    (omega, alpha, beta, nv, np) = p
    (vortex_x, vortex_y, vortex_dx, vortex_dy) = _gen_vortex_views(u, du, nv)
    (particle_x, particle_y, particle_dx, particle_dy) = _gen_particle_views(u, du, nv, np)
    d_arclength = @view du[(2(nv+np)+1):(2(nv+np)+np)]

    _point_vortex_particle_rhs!(
        vortex_dx,
        vortex_dy,
        particle_dx,
        particle_dy,
        vortex_x,
        vortex_y,
        particle_x,
        particle_y,
        omega,
        alpha,
        beta,
    )
    d_arclength .= sqrt.(particle_dx .^ 2 .+ particle_dy .^ 2)
    return nothing
end

function point_vortex_particle_tangent_ode!(du, u, p, t)
    (; omega, alpha, beta, nv, np) = p

    n = nv + np
    (vortex_x, vortex_y, vortex_dx, vortex_dy) = _gen_vortex_views(u, du, nv)
    (particle_x, particle_y, particle_dx, particle_dy) = _gen_particle_views(u, du, nv, np)
    tangent_x = @view u[(2n+1):2:(2n+4np)]
    tangent_y = @view u[(2n+2):2:(2n+4np)]
    tangent_dx = @view du[(2n+1):2:(2n+4np)]
    tangent_dy = @view du[(2n+2):2:(2n+4np)]

    _point_vortex_particle_tangent_rhs!(
        vortex_dx,
        vortex_dy,
        particle_dx,
        particle_dy,
        vortex_x,
        vortex_y,
        particle_x,
        particle_y,
        tangent_dx,
        tangent_dy,
        tangent_x,
        tangent_y,
        omega,
        alpha,
        beta,
    )

    return nothing
end

function point_vortex_particle_avg_distance_ode!(du, u, p, t)
    (omega, alpha, beta, nv, np) = p
    (vortex_x, vortex_y, vortex_dx, vortex_dy) = _gen_vortex_views(u, du, nv)
    (particle_x, particle_y, particle_dx, particle_dy) = _gen_particle_views(u, du, nv, np)
    d_distance = @view du[(2(nv+np)+1):(2(nv+np)+np)]
    particle_ic_x = @view u[(2(nv+np)+np+1):2:(2(nv+np)+np+2np)]
    particle_ic_y = @view u[(2(nv+np)+np+2):2:(2(nv+np)+np+2np)]

    _point_vortex_particle_rhs!(
        vortex_dx,
        vortex_dy,
        particle_dx,
        particle_dy,
        vortex_x,
        vortex_y,
        particle_x,
        particle_y,
        omega,
        alpha,
        beta,
    )

    d_distance .=
        sqrt.((particle_x .- particle_ic_x) .^ 2 .+ (particle_y .- particle_ic_y) .^ 2)

    return nothing
end

end
