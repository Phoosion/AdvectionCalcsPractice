using LinearAlgebra: LinearAlgebra

function creategrid(xmin, xmax, ymin, ymax, nx, ny)
    return Iterators.product(
            collect(range(xmin, xmax, length=nx)),
            collect(range(ymin, ymax, length=ny)),
        ) |>
        collect |>
        vec
end

function createcircle(xc, yc, r, n)
    s = range(0, 2 - 2 / (n - 1), n)
    x = r * cospi.(s) .+ xc
    y = r * sinpi.(s) .+ yc
    return collect(zip(x, y))
end

# function uniform_square(a, b, c, d, n)
#     d = product_distribution((x = Uniform(a, b), y = Uniform(c, d)))
#     return values.(rand(d, n * n))
# end

function condition(epsilon, vortex_ic)
    return x -> all(map(vx -> LinearAlgebra.norm(x .- vx) > epsilon, vortex_ic))
end

function polars(r, t)
    return r .* (cospi(t), sinpi(t))
end
