using Pkg
Pkg.activate("/home/meitariqua/Projects/code/julia/VortexCalcs/PointVortexCalcs/")

function point_vortex_ode_test1(u, p, t)
    (; omega, nv) = p
    du = zeros(2nv)

    dx = @view du[1:2:2nv]
    dy = @view du[2:2:2nv]
    x = @view u[1:2:2nv]
    y = @view u[2:2:2nv]

    m = omega ./ (2pi)

    @inline r_sq(i, j) = (x[i] - x[j])^2 + (y[i] - y[j])^2
    @inline f_x(i, j) = -(y[i] - y[j])/r_sq(i, j)
    @inline f_y(i, j) = (x[i] - x[j])/r_sq(i, j)

    fx = [[f_x(i, j) for j=(i+1):nv] for i=1:(nv-1)]
    fy = [[f_y(i, j) for j=(i+1):nv] for i=1:(nv-1)]

    for i=1:(nv-1)
        for j=(i+1):nv
            dx[i] += m[j]*fx[i][j-i]
            dy[i] += m[j]*fy[i][j-i]
            dx[j] -= m[i]*fx[i][j-i]
            dy[j] -= m[i]*fy[i][j-i]
        end
    end


    return du
end

function point_vortex_ode_test2(u, p, t)
    (; omega, nv) = p
    du = zeros(2nv)
    dx = @view du[1:2:2nv]
    dy = @view du[2:2:2nv]
    x = @view u[1:2:2nv]
    y = @view u[2:2:2nv]

    @inbounds @inline r_sq(i, j) = (x[i] - x[j])^2 + (y[i] - y[j])^2
    @inbounds @inline f_x(i, j) = -(y[i] - y[j])/r_sq(i, j)
    @inbounds @inline f_y(i, j) = (x[i] - x[j])/r_sq(i, j)


    @inbounds for i=(1:(nv-1))
        @inbounds for j=((i+1):nv)
            fx = f_x(i, j)
            fy = f_y(i, j)
            dx[i] += omega[j]*fx
            dy[i] += omega[j]*fy
            dx[j] -= omega[i]*fx
            dy[j] -= omega[i]*fy
        end
    end
    du ./= (2pi)
    return du
end





function point_vortex_ode_test2_improv!(du, u, p, t)
    (; omega, nv) = p
    du .= 0
    dx = @view du[1:2:2nv]
    dy = @view du[2:2:2nv]
    x = @view u[1:2:2nv]
    y = @view u[2:2:2nv]

    @inline function f_rhs(i, j)
        @inbounds delta_x = x[i] - x[j]
        @inbounds delta_y = y[i] - y[j]
        inv_r = 1/((delta_x)^2 + (delta_y)^2)
        return (-delta_y*inv_r, delta_x*inv_r)
    end

    @inbounds for i=1:(nv-1)
        for j=((i+1):nv)
            fx, fy = f_rhs(i, j)
            dx[i] += omega[j]*fx
            dy[i] += omega[j]*fy
            dx[j] -= omega[i]*fx
            dy[j] -= omega[i]*fy
        end
    end
    @inbounds du ./= (2pi)
    return nothing
end



function point_vortex_ode_test2!(du, u, p, t)
    (; omega, nv) = p
    du .= 0
    dx = @view du[1:2:2nv]
    dy = @view du[2:2:2nv]
    x = @view u[1:2:2nv]
    y = @view u[2:2:2nv]

    @inline function f_rhs(i, j)
        @inbounds delta_x = x[i] - x[j]
        @inbounds delta_y = y[i] - y[j]
        inv_r = 1/((delta_x)^2 + (delta_y)^2)
        return [-delta_y*inv_r, delta_x*inv_r]
    end

    @inbounds for i=1:(nv-1)
        for j=((i+1):nv)
            fx, fy = f_rhs(i, j)
            dx[i] += omega[j]*fx
            dy[i] += omega[j]*fy
            dx[j] -= omega[i]*fx
            dy[j] -= omega[i]*fy
        end
    end
    @inbounds du ./= (2pi)
    return nothing
end

function point_vortex_ode_test3(u, p, t)
    (; omega, nv) = p
    du = zeros(2nv)

    dx = @view du[1:2:2nv]
    dy = @view du[2:2:2nv]
    x = @view u[1:2:2nv]
    y = @view u[2:2:2nv]
    m = omega ./ (2pi)

    @inline r_sq(i, j) = (x[i] - x[j])^2 + (y[i] - y[j])^2
    @inline f_x(i, j) = -(y[i] - y[j])/r_sq(i, j)
    @inline f_y(i, j) = (x[i] - x[j])/r_sq(i, j)


    for i=(1:(nv))
        dx[i] = sum((j != i) ? m[j]*f_x(i, j) : 0 for j=1:nv)
        dy[i] = sum((j != i) ? m[j]*f_y(i, j) : 0 for j=1:nv)
    end
    return du
end

function point_vortex_ode_test3!(du, u, p, t)
    (; omega, nv) = p

    dx = @view du[1:2:2nv]
    dy = @view du[2:2:2nv]
    x = @view u[1:2:2nv]
    y = @view u[2:2:2nv]
    m = omega ./ (2pi)

    @inline r_sq(i, j) = (x[i] - x[j])^2 + (y[i] - y[j])^2
    @inline f_x(i, j) = -(y[i] - y[j])/r_sq(i, j)
    @inline f_y(i, j) = (x[i] - x[j])/r_sq(i, j)


    for i=(1:(nv))
        dx[i] = sum((j != i) ? m[j]*f_x(i, j) : 0 for j=1:nv)
        dy[i] = sum((j != i) ? m[j]*f_y(i, j) : 0 for j=1:nv)
    end
    return nothing
end

function point_vortex_ode_test4(u, p, t)
    (; omega, nv) = p
    du = zeros(2nv)
    dx = @view du[1:2:2nv]
    dy = @view du[2:2:2nv]
    x = @view u[1:2:2nv]
    y = @view u[2:2:2nv]
    m = omega ./ (2pi)
    delta_x = x .- x'
    delta_y = y .- y'
    inv_r_sqr = 1 ./ (delta_x .^ 2 .+ delta_y .^ 2)
    inv_r_sqr[inv_r_sqr .== Inf] .= 0
    dx .= -(delta_y .* inv_r_sqr) * m
    dy .= (delta_x .* inv_r_sqr) * m
    return du
end

function point_vortex_ode_test4!(du, u, p, t)
    (; omega, nv) = p
    dx = @view du[1:2:2nv]
    dy = @view du[2:2:2nv]
    x = @view u[1:2:2nv]
    y = @view u[2:2:2nv]
    m = omega ./ (2pi)
    delta_x = x .- x'
    delta_y = y .- y'
    inv_r_sqr = 1 ./ (delta_x .^ 2 .+ delta_y .^ 2)
    inv_r_sqr[inv_r_sqr .== Inf] .= 0
    dx .= -(delta_y .* inv_r_sqr) * m
    dy .= (delta_x .* inv_r_sqr) * m
    return nothing
end

using BenchmarkTools

BenchmarkTools.DEFAULT_PARAMETERS.seconds = 30
BenchmarkTools.DEFAULT_PARAMETERS.samples = 1e9
BenchmarkTools.DEFAULT_PARAMETERS.evals = 1
BenchmarkTools.DEFAULT_PARAMETERS.gctrial = true
BenchmarkTools.DEFAULT_PARAMETERS.gcsample = false

using Profile

nv = 3
u = rand(2nv)
du = rand(2nv)
p = (omega=rand(nv), nv=nv)

all(point_vortex_ode_test1(u, p, 0) .≈ point_vortex_ode_test2(u, p, 0)) |> println
all(point_vortex_ode_test2(u, p, 0) .≈ point_vortex_ode_test3(u, p, 0)) |> println
all(point_vortex_ode_test3(u, p, 0) .≈ point_vortex_ode_test4(u, p, 0)) |> println

point_vortex_ode_test2!(du, u, p, 0)
all(point_vortex_ode_test1(u, p, 0) .≈ du) |> println
point_vortex_ode_test2_improv!(du, u, p, 0)
all(point_vortex_ode_test1(u, p, 0) .≈ du) |> println
point_vortex_ode_test4!(du, u, p, 0)
all(point_vortex_ode_test1(u, p, 0) .≈ du) |> println

# bench = @benchmarkable point_vortex_ode_test1(u, p, 0) setup=(u=rand(2nv), p=(omega=rand(nv), nv=nv))

# run(bench, seconds=30, evals=5) |> display

# bench = @benchmarkable point_vortex_ode_test2(u, p, 0) setup=(u=rand(2nv), p=(omega=rand(nv), nv=nv))

# test2 = run(
#     bench, seconds=60, evals=15,
#     # gcsample=true, gctrial=true
# )
# display(test2)



bench = @benchmarkable point_vortex_ode_test2!(du, u, p, 0) setup=(du=rand(2nv), u=100*rand(2nv), p=(omega=rand(nv), nv=nv))


test2 = run(bench)

display(test2)

bench = @benchmarkable point_vortex_ode_test2_improv!(du, u, p, 0) setup=(du=rand(2nv), u=100*rand(2nv), p=(omega=rand(nv), nv=nv))


test2_improv = run(bench)

display(test2_improv)


# bench = @benchmarkable point_vortex_ode_test3(u, p, 0) setup=(u=rand(2nv), p=(omega=rand(nv), nv=nv))

# run(bench, seconds=30, evals=5) |> display


# bench = @benchmarkable point_vortex_ode_test4(u, p, 0) setup=(u=rand(2nv), p=(omega=rand(nv), nv=nv))

# test4 = run(
#     bench, seconds=60, evals=15,
#     # gcsample=true, gctrial=true
# )
# display(test4)

bench = @benchmarkable point_vortex_ode_test4!(du, u, p, 0) setup=(du=rand(2nv), u=100*rand(2nv), p=(omega=rand(nv), nv=nv))

test4 = run(bench)

display(test4)

judge(median(test2_improv), median(test2)) |> display
judge(median(test2), median(test4)) |> display
judge(median(test2_improv), median(test4)) |> display
