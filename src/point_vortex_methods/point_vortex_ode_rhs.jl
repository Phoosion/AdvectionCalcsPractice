module point_vortex_ode_rhs

export point_vortex_ode!
export point_vortex_single_particle_ode!
export point_vortex_single_particle_ld_ode!
export point_vortex_single_particle_arclength_ode!
export point_vortex_single_particle_avg_distance_ode!
export point_vortex_multiple_particles_ode!


const INV2PI = inv(2π)

function point_vortex_ode!(du, u, p, t)
    (; omega, nv, reg_epsilon) = p

    @inbounds @simd for k in 1:(nv)
        du[2k-1] = 0.0
        du[2k] = 0.0
    end

    @inbounds for i in 1:(nv-1)
        wi = -omega[i]
        xi = u[2i-1]
        yi = u[2i]
        sx = 0.0
        sy = 0.0
        @simd ivdep for j in (i+1):nv
            wj = omega[j]
            dx = xi - u[2j-1]
            dy = u[2j] - yi
            inv_r = inv(muladd(dx, dx, muladd(dy, dy, reg_epsilon)))
            fx = dy * inv_r
            fy = dx * inv_r
            sx = muladd(wj, fx, sx)
            sy = muladd(wj, fy, sy)
            du[2j-1] = muladd(wi, fx, du[2j-1])
            du[2j] = muladd(wi, fy, du[2j])
        end
        du[2i-1] += sx
        du[2i] += sy
    end
    @inbounds @simd for k=eachindex(du)
        du[k] *= INV2PI
    end
    return nothing
end


function point_vortex_single_particle_ode!(du, u, p, t)
    (; omega, nv, reg_epsilon) = p

    @inbounds @simd for k in 1:(nv)
        du[2k-1] = 0.0
        du[2k] = 0.0
    end

    @inbounds for i in 1:(nv-1)
        wi = -omega[i]
        xi = u[2i-1]
        yi = u[2i]
        sx = 0.0
        sy = 0.0
        @simd ivdep for j in (i+1):nv
            wj = omega[j]
            dx = xi - u[2j-1]
            dy = u[2j] - yi
            inv_r = inv(muladd(dx, dx, muladd(dy, dy, reg_epsilon)))
            fx = dy * inv_r
            fy = dx * inv_r
            sx = muladd(wj, fx, sx)
            sy = muladd(wj, fy, sy)
            du[2j-1] = muladd(wi, fx, du[2j-1])
            du[2j] = muladd(wi, fy, du[2j])
        end
        du[2i-1] += sx
        du[2i] += sy
    end
    @inbounds begin
        xi = u[2nv+1]
        yi = u[2nv+2]
        sx = 0.0
        sy = 0.0
        @simd for j in 1:nv
            dx = xi - u[2j-1]
            dy = yi - u[2j]
            inv_r = omega[j]*inv(muladd(dx, dx, muladd(dy, dy, reg_epsilon)))
            sx = muladd(-dy, inv_r, sx)
            sy = muladd(dx, inv_r, sy)
        end
        du[2nv+1] = sx
        du[2nv+2] = sy
    end
    @inbounds @simd for k=eachindex(du)
        du[k] *= INV2PI
    end
    return nothing
end


function point_vortex_single_particle_ld_ode!(du, u, p, t)
    (; nv) = p
    du_main = @view du[1:2(nv+1)]
    u_main = @view u[1:2(nv+1)]
    point_vortex_single_particle_ode!(du_main, u_main, p, t)
    @inbounds du[end] = sqrt(abs(du[2nv+1])) + sqrt(abs(du[2nv+2]))
    return nothing
end


function point_vortex_single_particle_arclength_ode!(du, u, p, t)
    (; nv) = p
    du_main = @view du[1:2(nv+1)]
    u_main = @view u[1:2(nv+1)]
    point_vortex_single_particle_ode!(du_main, u_main, p, t)
    @inbounds du[end] = sqrt(du[2nv+1]^2 + du[2nv+2]^2)
    return nothing
end


function point_vortex_single_particle_avg_distance_ode!(du, u, p, t)
    (; nv) = p
    du_main = @view du[1:2(nv+1)]
    u_main = @view u[1:2(nv+1)]
    point_vortex_single_particle_ode!(du_main, u_main, p, t)
    @inbounds begin
        du[2(nv+1)+1] = 0
        du[2(nv+1)+2] = 0
        du[2(nv+1)+3] = sqrt((u[2(nv)+1] - u[2(nv+1)+1])^2 + (u[2(nv)+2] - u[2(nv+1)+2])^2)
    end
    return nothing
end


function point_vortex_multiple_particles_ode!(du, u, p, t)
    (; omega, nv, np, reg_epsilon) = p

    @inbounds @simd for k in 1:(nv)
        du[2k-1] = 0.0
        du[2k] = 0.0
    end

    @inbounds for i in 1:(nv-1)
        wi = -omega[i]
        xi = u[2i-1]
        yi = u[2i]
        sx = 0.0
        sy = 0.0
        @simd ivdep for j in (i+1):nv
            wj = omega[j]
            dx = xi - u[2j-1]
            dy = yi - u[2j]
            inv_r = inv(muladd(dx, dx, muladd(dy, dy, reg_epsilon)))
            fx = -dy * inv_r
            fy = dx * inv_r
            sx = muladd(wj, fx, sx)
            sy = muladd(wj, fy, sy)
            du[2j-1] = muladd(wi, fx, du[2j-1])
            du[2j] = muladd(wi, fy, du[2j])
        end
        du[2i-1] += sx
        du[2i] += sy
    end

    @inbounds for ip in (nv+1):(nv+np)
        sx = 0.0
        sy = 0.0
        xi = u[2ip-1]
        yi = u[2ip]
        @simd ivdep for j in 1:nv
            dx = xi - u[2j-1]
            dy = yi - u[2j]
            inv_r = omega[j]*inv(muladd(dx, dx, muladd(dy, dy, reg_epsilon)))
            sx = muladd(-dy, inv_r, sx)
            sy = muladd(dx, inv_r, sy)
        end
        du[2ip-1] = sx
        du[2ip] = sy
    end

    @inbounds @simd for k=eachindex(du)
        du[k] *= INV2PI
    end
    return nothing
end


@doc """
    INV2PI

Precomputed `1/(2π)` factor applied to the ODE right-hand sides after summing
all vortex-pair (and vortex–particle) contributions. Stored as a constant to
avoid recomputing `inv(2π)` on every RHS evaluation.
""" INV2PI

@doc """
    point_vortex_ode!(du, u, p, t) -> nothing

RHS for `nv` point vortices under mutual influence with a regularized
Biot–Savart kernel.

State layout: `[x_1, y_1, …, x_nv, y_nv]`.

Parameters `p`: `omega` (length `nv`), `nv`, `reg_epsilon`.
Result is written into `du` and multiplied by `1/(2π)`.
""" point_vortex_ode!

@doc """
    point_vortex_single_particle_ode!(du, u, p, t) -> nothing

RHS for `nv` vortices plus one passive particle.

State layout: `[x_1, y_1, …, x_nv, y_nv, x_p, y_p]` (particle at index `nv+1`).

Parameters `p`: `omega` (length `nv`), `nv`, `reg_epsilon`.
Vortices interact with each other; the particle moves in the field of all
vortices. Result is written into `du` and multiplied by `1/(2π)`.
""" point_vortex_single_particle_ode!

@doc """
    point_vortex_single_particle_ld_ode!(du, u, p, t) -> nothing

Extended RHS for `nv` vortices + 1 passive particle, accumulating

    d/dt ξ = √|ẋ_p| + √|ẏ_p|.

State layout: `[x_1, y_1, …, x_nv, y_nv, x_p, y_p, ξ]` (length `2(nv+1) + 1`).
First `2(nv+1)` components computed by
[`point_vortex_single_particle_ode!`](@ref); `du[end]` is the accumulation.

Parameters `p`: `omega`, `nv`, `reg_epsilon` (see
[`point_vortex_single_particle_ode!`](@ref)).
""" point_vortex_single_particle_ld_ode!

@doc """
    point_vortex_single_particle_arclength_ode!(du, u, p, t) -> nothing

Extended RHS for `nv` vortices + 1 passive particle, accumulating the
particle trajectory arc length:

    d/dt s = √(ẋ_p² + ẏ_p²).

State layout: `[x_1, y_1, …, x_nv, y_nv, x_p, y_p, s]` (length `2(nv+1) + 1`).
First `2(nv+1)` components computed by
[`point_vortex_single_particle_ode!`](@ref); `du[end]` is the arc-length
derivative.

Parameters `p`: `omega`, `nv`, `reg_epsilon` (see
[`point_vortex_single_particle_ode!`](@ref)).
""" point_vortex_single_particle_arclength_ode!

@doc """
    point_vortex_single_particle_avg_distance_ode!(du, u, p, t) -> nothing

Extended RHS for `nv` vortices + 1 passive particle, with `du[end]`
accumulating a distance-related quantity of the particle motion.

State layout: `[x_1, y_1, …, x_nv, y_nv, x_p, y_p, ξ]` (length `2(nv+1) + 1`).
First `2(nv+1)` components computed by
[`point_vortex_single_particle_ode!`](@ref).

!!! warning "Indexing"
    The implementation indexes `u[2(nv+1)+1]` and `u[2(nv+1)+2]`, but for
    `u` of length `2(nv+1) + 1` the latter is out of bounds, and
    `du[2(nv+1)+1] = 0` overwrites the just-computed `du[end]`. Verify the
    formulation and fix the indexing before use.

Parameters `p`: `omega`, `nv`, `reg_epsilon` (see
[`point_vortex_single_particle_ode!`](@ref)).
""" point_vortex_single_particle_avg_distance_ode!

@doc """
    point_vortex_multiple_particles_ode!(du, u, p, t) -> nothing

RHS for `nv` vortices and `np` passive particles.

State layout: `[x_1, y_1, …, x_nv, y_nv, x_{nv+1}, y_{nv+1}, …,
x_{nv+np}, y_{nv+np}]` — first `nv` points are vortices, remaining `np` are
passive particles.

Vortices interact with each other; each passive particle moves in the field
of all vortices (no particle–particle interaction, no back-reaction).

Parameters `p`: `omega` (length `nv`), `nv`, `np`, `reg_epsilon`.
Result is written into `du` and multiplied by `1/(2π)`.
""" point_vortex_multiple_particles_ode!

end