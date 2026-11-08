module compute_rhs

# export compute_point_vortex_rhs
# export compute_particle_rhs
# export compute_tangent_rhs
# export compute_particle_and_tangent_rhs

function _delta(x::SubArray{Float64}, y::SubArray{Float64})
    return x .- y'
end

function _delta(x::SubArray{Float64})
    return x .- x'
end

function compute_point_vortex_rhs!(
    vortex_dx::SubArray{Float64},
    vortex_dy::SubArray{Float64},
    vortex_x::SubArray{Float64},
    vortex_y::SubArray{Float64},
    omega,
    alpha,
    beta,
)
    R = 1 / 2 / pi
    delta_x = _delta(vortex_x)
    delta_y = _delta(vortex_y)
    inv_r_sqr = map(x -> (x != 0.0) ? 1 / x : 0, delta_x .^ 2 .+ delta_y .^ 2)
    flow_x = (alpha - beta) .* vortex_y
    flow_y = -(alpha + beta) .* vortex_x
    vortex_dx .= -R .* (delta_y .* inv_r_sqr) * omega .+ flow_x
    vortex_dy .= R .* (delta_x .* inv_r_sqr) * omega .+ flow_y
    return nothing
end

function compute_particle_rhs!(
    particle_dx::SubArray{Float64},
    particle_dy::SubArray{Float64},
    particle_x::SubArray{Float64},
    particle_y::SubArray{Float64},
    vortex_x::SubArray{Float64},
    vortex_y::SubArray{Float64},
    omega,
    alpha,
    beta,
)
    R = 1 / 2 / pi
    delta_x = _delta(particle_x, vortex_x)
    delta_y = _delta(particle_y, vortex_y)
    inv_r_sqr = 1 ./ (delta_x .^ 2 .+ delta_y .^ 2)
    flow_x = (alpha - beta) .* particle_y
    flow_y = -(alpha + beta) .* particle_x
    particle_dx .= -R .* (delta_y .* inv_r_sqr) * omega .+ flow_x
    particle_dy .= R .* (delta_x .* inv_r_sqr) * omega .+ flow_y
    return nothing
end

function compute_tangent_rhs!(
    tangent_dx::SubArray{Float64},
    tangent_dy::SubArray{Float64},
    tangent_x::SubArray{Float64},
    tangent_y::SubArray{Float64},
    particle_dxdx::Vector{Float64},
    particle_dxdy::Vector{Float64},
    particle_dydx::Vector{Float64},
    particle_dydy::Vector{Float64},
)
    tangent_index = collect(eachindex(tangent_dx))
    particle_index = div.(tangent_index .- 1, 2) .+ 1
    tangent_dx .=
        particle_dxdx[particle_index] .* tangent_x .+
            particle_dxdy[particle_index] .* tangent_y
    tangent_dy .=
        particle_dydx[particle_index] .* tangent_x .+
            particle_dydy[particle_index] .* tangent_y
    return nothing
end

function compute_particle_and_tangent_rhs!(
    particle_dx::SubArray{Float64},
    particle_dy::SubArray{Float64},
    particle_x::SubArray{Float64},
    particle_y::SubArray{Float64},
    tangent_dx::SubArray{Float64},
    tangent_dy::SubArray{Float64},
    tangent_x::SubArray{Float64},
    tangent_y::SubArray{Float64},
    vortex_x::SubArray{Float64},
    vortex_y::SubArray{Float64},
    omega,
    alpha,
    beta,
)
    R = 1 / 2 / pi
    delta_x = _delta(particle_x, vortex_x)
    delta_y = _delta(particle_y, vortex_y)
    inv_r_sqr = 1 ./ (delta_x .^ 2 .+ delta_y .^ 2)

    flow_x = (alpha - beta) .* particle_y
    flow_y = -(alpha + beta) .* particle_x
    flow_x_dy = (alpha - beta)
    flow_y_dx = -(alpha + beta)

    particle_dxdx = 2R .* (delta_x .* delta_y .* inv_r_sqr .^ 2) * omega
    particle_dydy = -particle_dxdx
    particle_dxdy = -R .* (inv_r_sqr .* (1 .- 2 .* delta_y .^ 2 .* inv_r_sqr)) * omega .+ flow_x_dy
    particle_dydx = R .* (inv_r_sqr .* (1 .- 2 .* delta_x .^ 2 .* inv_r_sqr)) * omega .+ flow_y_dx

    particle_dx .= -R .* (delta_y .* inv_r_sqr) * omega .+ flow_x
    particle_dy .= R .* (delta_x .* inv_r_sqr) * omega .+ flow_y

    compute_tangent_rhs!(
        tangent_dx,
        tangent_dy,
        tangent_x,
        tangent_y,
        particle_dxdx,
        particle_dxdy,
        particle_dydx,
        particle_dydy,
    )
    return nothing
end

end
