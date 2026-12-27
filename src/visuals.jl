using CairoMakie: CairoMakie
using ColorSchemes
using Colors
using LaTeXStrings

const LINE_WIDTH = 0.67
const COLOR_ALPHA = 0.95
const SAVE_PX_PER_UNIT = 4
const VORTEX_COLORSCHEME = ColorSchemes.rainbow
const DEFAULT_THEME = merge(
    CairoMakie.theme_latexfonts(),
    CairoMakie.Theme(;
        backgroundcolor=:white,
        Figure=(backgroundcolor=:transparent, figure_padding=4),
        GridLayout=(alignmode=CairoMakie.Outside(),),
        Legend=(framewidth=LINE_WIDTH,),
        Axis=(
            backgroundcolor=:white,
            ylabelrotation=0,
            xticks=CairoMakie.WilkinsonTicks(5; k_min=3, k_max=7),
            yticks=CairoMakie.WilkinsonTicks(5; k_min=3, k_max=7),
            aspect=CairoMakie.DataAspect(),
            spinewidth=LINE_WIDTH,
            xtickwidth=LINE_WIDTH,
            ytickwidth=LINE_WIDTH,
            xminortickwidth=LINE_WIDTH,
            yminortickwidth=LINE_WIDTH,
            xgridvisible=false,
            ygridvisible=false,
            xminorgridvisible=false,
            yminorgridvisible=false,
            xlabelfont=:italic,
            ylabelfont=:italic,
            xminorticksvisible=true,
            yminorticksvisible=true,
            titlealign=:left,
            alignmode=CairoMakie.Inside(),
        ),
        Colorbar=(
            size=8,
            tellheight=false,
            labelrotation=0,
            spinewidth=LINE_WIDTH,
            tickwidth=LINE_WIDTH,
            alignmode=CairoMakie.Inside(),
        ),
        text=(font=:italic, fontsize=32, alpha=COLOR_ALPHA, overdraw=true),
        lines=(linewidth=LINE_WIDTH / 2, alpha=COLOR_ALPHA/2),
    ),
)

# --- titles -----------------------------------------------------------------

"""
    _DEFAULT_TITLE(sol_params) -> String

Default title for trajectory plots. Uses `sol_params.vortex_ic[2][2]` and
`sol_params.timesteps[end]`; relies on those fields being present in the
parameter object (no type restriction).
"""
function _DEFAULT_TITLE(sol_params)
    delta = round(sol_params.vortex_ic[2][2]; digits=3)
    t_end = round(sol_params.timesteps[end]; digits=3)
    return "\\delta = $(delta),\\quad t = $(t_end)"
end

"""
    _DEFAULT_MAP_TITLE(sol_params) -> String

Default title for Poincaré-map plots. Uses only `sol_params.vortex_ic[2][2]`.
"""
function _DEFAULT_MAP_TITLE(sol_params)
    delta = round(sol_params.vortex_ic[2][2]; digits=3)
    return "\\delta = $(delta)"
end

# --- title validation -------------------------------------------------------

@inline function _check_title(title)
    (title isa AbstractString) ||
        throw(ArgumentError("title_callback must return an AbstractString"))
    return LaTeXString(title)
end

# --- drawing primitives -----------------------------------------------------

function _draw_vortex_trajectories!(
    axis::CairoMakie.Axis,
    solutions::Vector{Matrix{Float64}},
)
    v_colors = ColorScheme(get(VORTEX_COLORSCHEME, range(0.0, 1.0, length=length(solutions))))
    for (sol, v_color) in zip(solutions, v_colors)
        CairoMakie.scatter!(
            axis, sol[1, 1], sol[2, 1];
            alpha=COLOR_ALPHA, marker=('x'), markersize=4, color=CairoMakie.RGBf(v_color)
        )
        CairoMakie.scatter!(
            axis, sol[1, end], sol[2, end];
            alpha=COLOR_ALPHA, marker=('.'), markersize=4, color=CairoMakie.RGBf(v_color)
        )
        CairoMakie.scatterlines!(
            axis, sol[1, :], sol[2, :];
            alpha=COLOR_ALPHA, linewidth=LINE_WIDTH/2, marker=('.'), markersize=2, color=fill(CairoMakie.RGBf(v_color), size(sol, 2))
        )
    end
    return nothing
end

function _draw_particle_trajectories!(
    axis::CairoMakie.Axis,
    solutions::Vector{Matrix{Float64}},
)
    for sol in solutions
        CairoMakie.scatter!(
            axis, sol[1, 1], sol[2, 1];
            alpha=COLOR_ALPHA/2, marker=('x'), markersize=3, color=:black,
        )
        CairoMakie.scatter!(
            axis, sol[1, end], sol[2, end];
            alpha=COLOR_ALPHA/2, marker=('.'), markersize=3, color=:black,
        )
        CairoMakie.lines!(
            axis, sol[1, :], sol[2, :];
            alpha=COLOR_ALPHA/2, linewidth=LINE_WIDTH/4, color=:black,
        )
    end
    return nothing
end

function _connect_vortices_by_line!(
    axis::CairoMakie.Axis,
    solutions::Vector{Matrix{Float64}},
    num::Int,
)
    isempty(solutions) && return nothing
    sol_length = size(solutions[1], 2)
    (sol_length >= 2 && sol_length >= num) || return nothing
    skip_index = div(sol_length, num)
    draw_index = unique([1; skip_index .* (1:(num-1))])
    v_colors = CairoMakie.RGBf.(ColorScheme(get(VORTEX_COLORSCHEME, range(0.0, 1.0, length=length(solutions)))))
    for i in draw_index
        line_x = map(sol -> sol[1, i], solutions)
        line_y = map(sol -> sol[2, i], solutions)
        CairoMakie.scatterlines!(
            axis, line_x, line_y;
            alpha=COLOR_ALPHA, linewidth=LINE_WIDTH/4,
            linestyle=:dash, markersize=2, markercolor=v_colors,
            color=:magenta
        )
    end
    return nothing
end

function _draw_poincare_map!(ax::CairoMakie.Axis, sol::Matrix{Float64})
    CairoMakie.scatter!(ax, sol[1, :], sol[2, :]; markersize=1, alpha=COLOR_ALPHA/2)
    return nothing
end

# --- axis builders ----------------------------------------------------------

function _get_aspect(ax::CairoMakie.Axis)
    if ax.aspect.val in (CairoMakie.DataAspect(), nothing)
        xmin, xmax = ax.xaxis.attributes[:limits].val
        ymin, ymax = ax.yaxis.attributes[:limits].val
        return (ymax - ymin) / (xmax - xmin)
    else
        return ax.aspect.val
    end
end


function _hide_decorations!(ax::CairoMakie.Axis, hide::Bool)
    hide && CairoMakie.hidedecorations!(ax)
    return nothing
end

function _make_axis(
    pos;
    xlabel=L"x",
    ylabel=L"y",
    title::AbstractString,
    axis_config::NamedTuple,
    hide_decorations::Bool,
)
    ax = CairoMakie.Axis(
        pos;
        xlabel=xlabel,
        ylabel=ylabel,
        title=LaTeXString(title),
        axis_config...,
    )
    _hide_decorations!(ax, hide_decorations)
    return ax
end

function _draw_axis_with_vortex_trajectories!(
    pos::CairoMakie.GridPosition,
    solution::PointVortexSolution;
    title_callback::Function=_DEFAULT_TITLE,
    axis_config::NamedTuple=(;),
    hide_decorations::Bool=false,
)
    sols = solution.vortex_solutions
    title = _check_title(title_callback(solution.initial_parameters))
    ax = _make_axis(
        pos;
        title=title,
        axis_config=axis_config,
        hide_decorations=hide_decorations,
    )
    _draw_vortex_trajectories!(ax, sols)
    _connect_vortices_by_line!(ax, sols, 16)
    ratio = _get_aspect(ax)
    return ratio
end

function _draw_axis_with_vortex_and_particle_trajectories!(
    pos::CairoMakie.GridPosition,
    solution::PointVortexParticleSolution;
    title_callback::Function=_DEFAULT_TITLE,
    axis_config::NamedTuple=(;),
    hide_decorations::Bool=false,
)
    vortex_sols = solution.vortex_solutions
    particle_sols = solution.particle_solutions
    title = _check_title(title_callback(solution.initial_parameters))
    ax = _make_axis(
        pos;
        title=title,
        axis_config=axis_config,
        hide_decorations=hide_decorations,
    )
    _draw_particle_trajectories!(ax, particle_sols)
    _draw_vortex_trajectories!(ax, vortex_sols)
    _connect_vortices_by_line!(ax, vortex_sols, 16)
    ratio = _get_aspect(ax)
    display(ratio)
    return ratio
end

function _draw_axis_with_poincare_map!(
    pos::CairoMakie.GridPosition,
    solution::ParticlePoincareMapSolution;
    title_callback::Function=_DEFAULT_MAP_TITLE,
    axis_config::NamedTuple=(;),
    hide_decorations::Bool=false,
)
    sols = solution.poincare_maps
    title = _check_title(title_callback(solution.initial_parameters))
    ax = _make_axis(
        pos;
        title=title,
        axis_config=axis_config,
        hide_decorations=hide_decorations,
    )
    for sol in sols
        _draw_poincare_map!(ax, sol)
    end
    ratio = _get_aspect(ax)
    return ratio
end

function _draw_axis_with_scalar_field!(
    pos::CairoMakie.GridPosition,
    solution::ScalarFieldUnionType;
    title_callback::Function=_DEFAULT_TITLE,
    axis_config::NamedTuple=(;),
    hide_decorations::Bool=false,
    colormap=ColorSchemes.viridis,
)
    init_params = solution.initial_parameters
    particle_ics = init_params.particle_ic
    x = getindex.(particle_ics, 1)
    y = getindex.(particle_ics, 2)
    u = solution.solution
    xmin, xmax = extrema(x)
    ymin, ymax = extrema(y)
    title = _check_title(title_callback(init_params))
    grid = CairoMakie.GridLayout(pos)
    limits=(xmin, xmax, ymin, ymax)
    ax = _make_axis(
        grid[1, 1],
        limits=limits,
        title=title,
        axis_config=axis_config,
        hide_decorations=hide_decorations
    )
    hm = CairoMakie.heatmap!(ax, x, y, u; colormap=colormap)
    CairoMakie.Colorbar(grid[1, 2], hm; tellheight=true, tellwidth=true)
    _grid_config!(grid)
    ratio = _get_aspect(ax)
    return ratio
end

# --- figure plumbing --------------------------------------------------------

function _figure_config!(fig::CairoMakie.Figure)
    CairoMakie.rowgap!(fig.layout, CairoMakie.Relative(1/100))
    CairoMakie.colgap!(fig.layout, CairoMakie.Relative(1/100))
    CairoMakie.trim!(fig.layout)
    CairoMakie.resize_to_layout!(fig)
    return nothing
end

function _grid_config!(grid::CairoMakie.GridLayout)
    CairoMakie.rowgap!(grid.layout, CairoMakie.Relative(1/100))
    CairoMakie.colgap!(grid.layout, CairoMakie.Relative(1/100))
    CairoMakie.trim!(grid.layout)
    return nothing
end


"""
    _fig_index(n, ncols) -> Vector{Tuple{Int,Int}}

Compute the `(row, col)` grid position for each of `n` panels laid out in
`ncols` columns.
"""
function _fig_index(n::Int, ncols::Int)
    return [((k - 1) ÷ ncols + 1, (k - 1) % ncols + 1) for k in 1:n]
end

"""
    _visualize_impl(draw!, solutions, ncols, outputfile) -> Figure

Shared implementation of all `visualize` methods: builds a `Figure` under
`DEFAULT_THEME`, arranges the panels in a grid with `ncols` columns, applies
`_figure_config!`, optionally saves the figure to `outputfile`, and returns it.

# Arguments
- `draw!::Function` — `draw!(pos, solution)` for one panel;
- `solutions` — collection of solutions to visualize;
- `ncols::Int` — number of columns in the grid;
- `outputfile::String` — if non-empty, `save(outputfile, fig; px_per_unit=SAVE_PX_PER_UNIT)`.
"""
function _visualize_impl(
    draw!::Function,
    solutions,
    ncols::Int,
    outputfile::String,
)
    positions = _fig_index(length(solutions), ncols)
    return CairoMakie.with_theme(DEFAULT_THEME) do
        fig = CairoMakie.Figure()
        for (k, solution) in enumerate(solutions)
            i, j = positions[k]
            ratio = draw!(fig[i, j], solution)
            CairoMakie.rowsize!(fig.layout, i, CairoMakie.Aspect(j, ratio))
        end
        _figure_config!(fig)
        if !isempty(outputfile)
            CairoMakie.save(outputfile, fig; px_per_unit=SAVE_PX_PER_UNIT)
        end
        fig
    end
end

# --- visualize: single solution --------------------------------------------

function visualize(
    solution::PointVortexSolution;
    outputfile::String="",
    title_callback::Function=_DEFAULT_TITLE,
    axis_config::NamedTuple=(;),
    hide_decorations::Bool=false,
)
    return _visualize_impl(
        (pos, sol) -> _draw_axis_with_vortex_trajectories!(
            pos, sol;
            title_callback=title_callback,
            axis_config=axis_config,
            hide_decorations=hide_decorations,
        ),
        [solution], 1, outputfile,
    )
end

function visualize(
    solution::ParticlePoincareMapSolution;
    outputfile::String="",
    title_callback::Function=_DEFAULT_MAP_TITLE,
    axis_config::NamedTuple=(;),
    hide_decorations::Bool=false,
)
    return _visualize_impl(
        (pos, sol) -> _draw_axis_with_poincare_map!(
            pos, sol;
            title_callback=title_callback,
            axis_config=axis_config,
            hide_decorations=hide_decorations,
        ),
        [solution], 1, outputfile,
    )
end

function visualize(
    solution::PointVortexParticleSolution;
    outputfile::String="",
    title_callback::Function=_DEFAULT_TITLE,
    axis_config::NamedTuple=(;),
    hide_decorations::Bool=false,
)
    return _visualize_impl(
        (pos, sol) -> _draw_axis_with_vortex_and_particle_trajectories!(
            pos, sol;
            title_callback=title_callback,
            axis_config=axis_config,
            hide_decorations=hide_decorations,
        ),
        [solution], 1, outputfile,
    )
end

function visualize(
    solution::ScalarFieldUnionType;
    outputfile::String="",
    title_callback::Function=_DEFAULT_TITLE,
    axis_config::NamedTuple=(;),
    hide_decorations::Bool=false,
    colormap=ColorSchemes.viridis,
)
    return _visualize_impl(
        (pos, sol) -> _draw_axis_with_scalar_field!(
            pos, sol;
            title_callback=title_callback,
            axis_config=axis_config,
            hide_decorations=hide_decorations,
            colormap=colormap,
        ),
        [solution], 1, outputfile,
    )
end

# --- visualize: batch -------------------------------------------------------

function visualize(
    solutions::Vector{PointVortexSolution},
    ncols::Int=2;
    outputfile::String="",
    title_callback::Function=_DEFAULT_TITLE,
    axis_config::NamedTuple=(;),
    hide_decorations::Bool=false,
)
    return _visualize_impl(
        (pos, sol) -> _draw_axis_with_vortex_trajectories!(
            pos, sol;
            title_callback=title_callback,
            axis_config=axis_config,
            hide_decorations=hide_decorations,
        ),
        solutions, ncols, outputfile,
    )
end

function visualize(
    solutions::Vector{PointVortexParticleSolution},
    ncols::Int=2;
    outputfile::String="",
    title_callback::Function=_DEFAULT_TITLE,
    axis_config::NamedTuple=(;),
    hide_decorations::Bool=false,
)
    return _visualize_impl(
        (pos, sol) -> _draw_axis_with_vortex_and_particle_trajectories!(
            pos, sol;
            title_callback=title_callback,
            axis_config=axis_config,
            hide_decorations=hide_decorations,
        ),
        solutions, ncols, outputfile,
    )
end

function visualize(
    solutions::Vector{ParticlePoincareMapSolution},
    ncols::Int=2;
    outputfile::String="",
    title_callback::Function=_DEFAULT_MAP_TITLE,
    axis_config::NamedTuple=(;),
    hide_decorations::Bool=false,
)
    return _visualize_impl(
        (pos, sol) -> _draw_axis_with_poincare_map!(
            pos, sol;
            title_callback=title_callback,
            axis_config=axis_config,
            hide_decorations=hide_decorations,
        ),
        solutions, ncols, outputfile,
    )
end

function visualize(
    solutions::AbstractVector{<:ScalarFieldUnionType},
    ncols::Int=2;
    outputfile::String="",
    title_callback::Function=_DEFAULT_TITLE,
    axis_config::NamedTuple=(;),
    hide_decorations::Bool=false,
    colormap=ColorSchemes.viridis,
)
    return _visualize_impl(
        (pos, sol) -> _draw_axis_with_scalar_field!(
            pos, sol;
            title_callback=title_callback,
            axis_config=axis_config,
            hide_decorations=hide_decorations,
            colormap=colormap,
        ),
        solutions, ncols, outputfile,
    )
end