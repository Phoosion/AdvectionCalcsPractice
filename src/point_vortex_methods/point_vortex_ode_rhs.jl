module point_vortex_ode_rhs

export point_vortex_ode!
export point_vortex_single_particle_ode!
export point_vortex_single_particle_ld_ode!
export point_vortex_single_particle_arclength_ode!
export point_vortex_single_particle_avg_distance_ode!
export point_vortex_multiple_particles_ode!

"""
    INV2PI

Precomputed factor `1/(2π)` by which the right-hand sides of the ODEs are
multiplied after summing the contributions of all vortex pairs (and
vortex–particle pairs). Stored as a constant to avoid recomputing `inv(2π)`
on every right-hand-side evaluation.
"""
const INV2PI = inv(2π)


const REG_EPS = 1e-3


"""
    point_vortex_force(x, y, i, j) -> (fx, fy)

Compute the contribution of the `j`-th vortex to the velocity of the `i`-th
vortex (or passive particle) in the point-vortex model with a regularized
kernel.

Returns a tuple `(fx, fy)` (allocation-free) corresponding to the vector

    ( -Δy, Δx ) / (Δx² + Δy² + 1e-3),

where `Δx = x[i] - x[j]`, `Δy = y[i] - y[j]`, and `1e-3` is the
regularization parameter.

# Arguments
- `x::SubArray{Float64,1}` — view of the `x`-coordinates of all state points;
- `y::SubArray{Float64,1}` — view of the `y`-coordinates of all state points;
- `i::Int` — index of the test point;
- `j::Int` — index of the field source.

The factor `1/(2π)` is not applied here; it is factored out of the outer
summation loop.
"""
@inline function point_vortex_force(
    x::SubArray{Float64,1},
    y::SubArray{Float64,1},
    i::Int,
    j::Int,
)
    @inbounds begin
        delta_x = x[i] - x[j]
        delta_y = y[i] - y[j]
        inv_r = 1.0 / (delta_x * delta_x + delta_y * delta_y + REG_EPS)
    end
    return (-delta_y * inv_r, delta_x * inv_r)
end


"""
    _scale_inv2pi!(du) -> nothing

Multiply all elements of `du` by `INV2PI = 1/(2π)` in place.

Helper function used at the end of each ODE right-hand side to avoid
repeated division by `2π` inside the double loops.
"""
@inline function _scale_inv2pi!(du)
    @inbounds for k in eachindex(du)
        du[k] *= INV2PI
    end
    return nothing
end


"""
    point_vortex_ode!(du, u, p, t) -> nothing

Right-hand side of the ODE governing the motion of `nv` point vortices.

The state `u` has the layout `[x_1, y_1, x_2, y_2, …, x_nv, y_nv]`.
The parameters `p` are a `NamedTuple` with fields:
- `omega::AbstractVector{<:Real}` — vortex circulations of length `nv`;
- `nv::Int` — number of vortices.

The right-hand side is written into `du` (same length as `u`) and divided
by `2π`.
"""
function point_vortex_ode!(du, u, p, t)
    (; omega, nv) = p
    fill!(du, 0.0)

    dx = @view du[1:2:2nv]
    dy = @view du[2:2:2nv]
    x = @view u[1:2:2nv]
    y = @view u[2:2:2nv]

    @inbounds for i in 1:(nv-1)
        wi = omega[i]
        for j in (i+1):nv
            fx, fy = point_vortex_force(x, y, i, j)
            wj = omega[j]
            dx[i] += wj * fx
            dy[i] += wj * fy
            dx[j] -= wi * fx
            dy[j] -= wi * fy
        end
    end

    _scale_inv2pi!(du)
    return nothing
end


"""
    point_vortex_single_particle_ode!(du, u, p, t) -> nothing

Right-hand side of the ODE governing the motion of `nv` vortices and one
passive particle.

The state `u` has the layout

    [x_1, y_1, …, x_nv, y_nv, x_p, y_p],

where `(x_p, y_p)` are the coordinates of the passive particle (index `nv+1`).

The parameters `p` are a `NamedTuple` with fields:
- `omega::AbstractVector{<:Real}` — vortex circulations of length `nv`;
- `nv::Int` — number of vortices.

The vortices move under their mutual influence; the particle moves under the
influence of all vortices. The result is written into `du` and multiplied
by `1/(2π)`.
"""
function point_vortex_single_particle_ode!(du, u, p, t)
    (; omega, nv) = p
    fill!(du, 0.0)

    dx = @view du[1:2:end]
    dy = @view du[2:2:end]
    x = @view u[1:2:end]
    y = @view u[2:2:end]

    @inbounds for i in 1:(nv-1)
        wi = omega[i]
        for j in (i+1):nv
            fx, fy = point_vortex_force(x, y, i, j)
            wj = omega[j]
            dx[i] += wj * fx
            dy[i] += wj * fy
            dx[j] -= wi * fx
            dy[j] -= wi * fy
        end
    end

    ip = nv + 1
    sx = 0.0
    sy = 0.0
    @inbounds for i in 1:nv
        fx, fy = point_vortex_force(x, y, ip, i)
        w = omega[i]
        sx += w * fx
        sy += w * fy
    end
    dx[ip] = sx
    dy[ip] = sy

    _scale_inv2pi!(du)
    return nothing
end


"""
    point_vortex_single_particle_ld_ode!(du, u, p, t) -> nothing

Right-hand side of the extended ODE for the system "`nv` vortices + 1 passive
particle", in which an additional scalar component accumulates the quantity

    d/dt ξ = √|ẋ_p| + √|ẏ_p|.

The state `u` has the layout

    [x_1, y_1, …, x_nv, y_nv, x_p, y_p, ξ],

so the length of `u` is `2(nv+1) + 1`. The first `2(nv+1)` components are
handled by [`point_vortex_single_particle_ode!`](@ref); the last one,
`du[end]`, describes the accumulation of the quantity above.

The parameters `p` are a `NamedTuple` with field `nv::Int`.
"""
function point_vortex_single_particle_ld_ode!(du, u, p, t)
    (; nv) = p
    du_main = @view du[1:2(nv+1)]
    u_main = @view u[1:2(nv+1)]
    point_vortex_single_particle_ode!(du_main, u_main, p, t)
    du[end] = sqrt(abs(du[2nv+1])) + sqrt(abs(du[2nv+2]))
    return nothing
end


"""
    point_vortex_single_particle_arclength_ode!(du, u, p, t) -> nothing

Right-hand side of the extended ODE for "`nv` vortices + 1 passive particle",
in which an additional scalar component accumulates the arc length of the
particle trajectory:

    d/dt s = √(ẋ_p² + ẏ_p²).

The state `u` has the layout

    [x_1, y_1, …, x_nv, y_nv, x_p, y_p, s]

(length `2(nv+1) + 1`). The first `2(nv+1)` components are computed via
[`point_vortex_single_particle_ode!`](@ref); the last one, `du[end]`, gives
the arc-length derivative.

The parameters `p` are a `NamedTuple` with field `nv::Int`.
"""
function point_vortex_single_particle_arclength_ode!(du, u, p, t)
    (; nv) = p
    du_main = @view du[1:2(nv+1)]
    u_main = @view u[1:2(nv+1)]
    point_vortex_single_particle_ode!(du_main, u_main, p, t)
    du[end] = sqrt(du[2nv+1]^2 + du[2nv+2]^2)
    return nothing
end


"""
    point_vortex_single_particle_avg_distance_ode!(du, u, p, t) -> nothing

Right-hand side of the extended ODE for "`nv` vortices + 1 passive particle",
in which an additional scalar component `du[end]` describes the accumulation
of a distance-related quantity associated with the particle motion.

The state `u` has the layout

    [x_1, y_1, …, x_nv, y_nv, x_p, y_p, ξ],

so the length of `u` is `2(nv+1) + 1`. The first `2(nv+1)` components are
computed via [`point_vortex_single_particle_ode!`](@ref).

!!! warning "Indexing"
    The current implementation uses the indices `u[2(nv+1)+1]` and
    `u[2(nv+1)+2]` in the right-hand side. For `u` of length `2(nv+1) + 1`,
    `u[2(nv+1)+1]` coincides with `u[end]` (the accumulator), and
    `u[2(nv+1)+2]` is out of bounds; moreover, the line
    `du[2(nv+1)+1] = 0` overwrites the just-computed `du[end]`.
    Before using this function in actual simulations, verify the problem
    formulation and, if necessary, fix the indexing.

The parameters `p` are a `NamedTuple` with field `nv::Int`.
"""
function point_vortex_single_particle_avg_distance_ode!(du, u, p, t)
    (; nv) = p
    du_main = @view du[1:2(nv+1)]
    u_main = @view u[1:2(nv+1)]
    point_vortex_single_particle_ode!(du_main, u_main, p, t)
    du[2(nv+1)+1] = 0
    du[2(nv+1)+2] = 0
    du[2(nv+1)+3] = sqrt((u[2(nv)+1] - u[2(nv+1)+1])^2 + (u[2(nv)+2] - u[2(nv+1)+2])^2)
    return nothing
end


"""
    point_vortex_multiple_particles_ode!(du, u, p, t) -> nothing

Right-hand side of the ODE governing the motion of `nv` vortices and `np`
passive particles.

The state `u` has the layout

    [x_1, y_1, …, x_nv, y_nv, x_{nv+1}, y_{nv+1}, …, x_{nv+np}, y_{nv+np}],

that is, the first `nv` points are vortices and the following `np` points are
passive particles. The vortices interact with each other; each passive
particle moves in the field generated by all vortices (there is no
particle–particle interaction and no back-reaction of the particles on the
vortices).

The parameters `p` are a `NamedTuple` with fields:
- `omega::AbstractVector{<:Real}` — vortex circulations of length `nv`;
- `nv::Int` — number of vortices;
- `np::Int` — number of passive particles.

The result is written into `du` and multiplied by `1/(2π)`.
"""
function point_vortex_multiple_particles_ode!(du, u, p, t)
    (; omega, nv, np) = p
    fill!(du, 0.0)

    dx = @view du[1:2:end]
    dy = @view du[2:2:end]
    x = @view u[1:2:end]
    y = @view u[2:2:end]

    @inbounds for i in 1:(nv-1)
        wi = omega[i]
        for j in (i+1):nv
            fx, fy = point_vortex_force(x, y, i, j)
            wj = omega[j]
            dx[i] += wj * fx
            dy[i] += wj * fy
            dx[j] -= wi * fx
            dy[j] -= wi * fy
        end
    end

    @inbounds for ip in (nv+1):(nv+np)
        sx = 0.0
        sy = 0.0
        for j in 1:nv
            fx, fy = point_vortex_force(x, y, ip, j)
            w = omega[j]
            sx += w * fx
            sy += w * fy
        end
        dx[ip] = sx
        dy[ip] = sy
    end

    _scale_inv2pi!(du)
    return nothing
end

end