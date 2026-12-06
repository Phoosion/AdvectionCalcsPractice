using CairoMakie: CairoMakie
using ColorSchemes
using LaTeXStrings

const LINE_WIDTH = 0.67
const DPI_MULTIPLIER = 18
const DEFAULT_THEME = merge(
    CairoMakie.theme_latexfonts(),
    CairoMakie.Theme(;
        backgroundcolor=:white,
        # fontsize=12,
        Figure=(backgroundcolor=:transparent, figure_padding=4),
        GridLayout=(alignmode=CairoMakie.Outside(),),
        Legend=(framewidth=LINE_WIDTH,),
        Axis=(
            backgroundcolor=:white,
            ylabelrotation=0,
            xticks=CairoMakie.WilkinsonTicks(5; k_min=3, k_max=7),
            yticks=CairoMakie.WilkinsonTicks(5; k_min=3, k_max=7),
            #             aspect = CairoMakie.DataAspect(),
            aspect=CairoMakie.AxisAspect(1),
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
            # xlabelpadding=2,
            # ylabelpadding=2,
            xminorticksvisible=true,
            yminorticksvisible=true,
            # yautolimitmargin=(1.05, 1.05),
            # xautolimitmargin=(1.05, 1.05),
            titlealign=:left,
            alignmode=CairoMakie.Inside(),
        ),
        Colorbar=(
            size=8,
            tellheight=false,
            labelrotation=0,
            spinewidth=LINE_WIDTH,
            tickwidth=LINE_WIDTH,
            # valign=:bottom,
            alignmode=CairoMakie.Inside(),
            # tickformat="{:.2f}"
        ),
        text=(font=:italic, fontsize=32, alpha=0.66, overdraw=true),
        lines=(linewidth=LINE_WIDTH / 2,),
    ),
)

function _DEFAULT_TITLE(
    sol_params::Union{PointVortexODEParameters,PointVortexParticleODEParameters},
)
    #     t = parameters.timesteps
    # (; omega, alpha, beta) = sol_params.parameters
    #     return (
    #         join([
    #             "\\omega_{$(i)} \\approx $(round(omega[i], digits=2)),\\ " for
    #             i in eachindex(omega)
    #         ]) * "\\quad \\delta = $(round(parameters.vortex_ic[2]))"
    #     )
    return "\\delta = $(round(sol_params.vortex_ic[2][2]; digits=3)),\\quad t = $(round(sol_params.timesteps[end]; digits=3))"
end

function _DEFAULT_MAP_TITLE(
    sol_params::Union{PointVortexODEParameters,PointVortexParticleODEParameters},
)
    #     t = parameters.timesteps
    # (; omega, alpha, beta) = sol_params.parameters
    #     return (
    #         join([
    #             "\\omega_{$(i)} \\approx $(round(omega[i], digits=2)),\\ " for
    #             i in eachindex(omega)
    #         ]) * "\\quad \\delta = $(round(parameters.vortex_ic[2]))"
    #     )
    return "\\delta = $(round(sol_params.vortex_ic[2][2]; digits=3))"
end

function _draw_axis_with_vortex_trajectories!(
    pos::CairoMakie.GridPosition,
    solution::PointVortexSolution;
    title_callback::Function=_DEFAULT_TITLE,
    axis_config::NamedTuple=(;),
    hide_decorations::Bool=false,
    limits=(-3, 3, -3, 3),
)
    sols = solution.vortex_solutions
    parameters = solution.initial_parameters
    #     t = parameters.timesteps
    # (; omega, alpha, beta) = parameters.parameters
    title = title_callback(parameters)
    (title isa String) || throw(ArgumentError("title_callback: sol_params -> string"))
    ax = CairoMakie.Axis(
        pos;
        xlabel=L"x",
        ylabel=L"y",
        limits=limits,
        #         aspect = CairoMakie.DataAspect(),
        title=LaTeXString(title),
        axis_config...,
    )
    if hide_decorations
        CairoMakie.hidedecorations!(ax)
    end
    _draw_vortex_trajectories!(ax, sols)
    _connect_vortices_by_line!(ax, sols, 16)
    return nothing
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
    parameters = solution.initial_parameters
    #     t = parameters.timesteps
    # (; omega, alpha, beta) = parameters.parameters
    title = title_callback(parameters)
    (title isa String) || throw(ArgumentError("title_callback: sol_params -> string"))
    ax = CairoMakie.Axis(
        pos;
        xlabel=L"x",
        ylabel=L"y",
        limits=(-3, 6, -3, 3),
        #         aspect = CairoMakie.DataAspect(),
        title=LaTeXString(title),
        axis_config...,
    )
    if hide_decorations
        CairoMakie.hidedecorations!(ax)
    end

    _draw_particle_trajectories!(ax, particle_sols)
    _draw_vortex_trajectories!(ax, vortex_sols)
    _connect_vortices_by_line!(ax, vortex_sols, 16)
    return nothing
end

function _draw_vortex_trajectories!(
    axis::CairoMakie.Axis,
    solutions::Vector{Matrix{Float64}},
)
    foreach(solutions) do sol
        CairoMakie.scatter!(
            axis,
            sol[1, 1],
            sol[2, 1];
            alpha=1,
            marker=('x'),
            markersize=4,
        )
        CairoMakie.scatter!(
            axis,
            sol[1, end],
            sol[2, end];
            alpha=1,
            marker=('o'),
            markersize=4,
        )
        CairoMakie.scatterlines!(
            axis,
            sol[1, :],
            sol[2, :];
            alpha=1,
            linewidth=2 / 3,
            marker=('.'),
            markersize=4,
        )
    end
    return nothing
end

function _draw_axis_with_scalar_field!(
    pos::CairoMakie.GridPosition,
    solution::ScalarFieldUnionType;
    title_callback::Function=_DEFAULT_TITLE,
    axis_config::NamedTuple=(;),
    hide_decorations::Bool=false,
    colormap=ColorSchemes.viridis
)
    init_params = solution.initial_parameters
    particle_ics = init_params.particle_ic
    x = getindex.(particle_ics, 1)
    y = getindex.(particle_ics, 2)
    u = solution.solution
    xmin, xmax = extrema(x)
    ymin, ymax = extrema(y)
    title = title_callback(init_params)
    (title isa String) || throw(ArgumentError("title_callback: sol_params -> string"))
    grid = CairoMakie.GridLayout(pos)
    ax = CairoMakie.Axis(
        grid[1, 1];
        limits=(xmin, xmax, ymin, ymax),
        xlabel=L"x",
        ylabel=L"y",
        title=LaTeXString(title),
        axis_config...,
    )
    if hide_decorations
        CairoMakie.hidedecorations!(ax)
    end
    hm = CairoMakie.heatmap!(ax, x, y, u; colormap=colormap)
    CairoMakie.Colorbar(
        grid[1, 2],
        hm;
        # vertical=false,
        # flipaxis=false,
        tellheight=true,
        tellwidth=true,
    )
    CairoMakie.trim!(grid)
    CairoMakie.rowsize!(grid, 1, CairoMakie.Aspect(1, 1))
    CairoMakie.rowgap!(grid, 4)
    CairoMakie.colgap!(grid, 4)
    return nothing

end


function _draw_particle_trajectories!(
    axis::CairoMakie.Axis,
    solutions::Vector{Matrix{Float64}},
)
    foreach(solutions) do sol
        CairoMakie.scatter!(
            axis,
            sol[1, 1],
            sol[2, 1];
            alpha=3 / 5,
            marker=('x'),
            markersize=3,
            color=:black,
        )
        CairoMakie.scatter!(
            axis,
            sol[1, end],
            sol[2, end];
            alpha=3 / 5,
            marker=('.'),
            markersize=3,
            color=:black,
        )
        CairoMakie.lines!(
            axis,
            sol[1, :],
            sol[2, :];
            alpha=3 / 5,
            linewidth=1 / 4,
            #             marker = ('.'),
            #             markersize = 3,
            color=:black,
        )
    end
    return nothing
end


function _connect_vortices_by_line!(axis, solutions::Vector{Matrix{Float64}}, num::Int)
    sol_length = size(solutions[1])[2]
    if sol_length >= num
        skip_index = div(sol_length, num)
        draw_index = [1; skip_index .* (1:(num-1))]
        foreach(draw_index) do i
            line_x = map(sol -> sol[1, i], solutions)
            line_y = map(sol -> sol[2, i], solutions)
            CairoMakie.scatterlines!(
                axis,
                line_x,
                line_y;
                alpha=1 / 3,
                linewidth=1 / 3,
                linestyle=:dash,
                markersize=4,
                color=:black,
            )
        end
    end
    return nothing
end

function _figure_config!(fig::CairoMakie.Figure)
    CairoMakie.rowgap!(fig.layout, 4)
    CairoMakie.colgap!(fig.layout, 4)
    CairoMakie.trim!(fig.layout)
    CairoMakie.resize_to_layout!(fig)
    return nothing
end

function _draw_poincare_map!(ax, sol::Matrix{Float64})
    CairoMakie.scatter!(ax, sol[1, :], sol[2, :], markersize=1, alpha=0.67)
    return nothing
end


function _draw_axis_with_poincare_map!(
    pos::CairoMakie.GridPosition,
    solution::ParticlePoincareMapSolution;
    title_callback::Function=_DEFAULT_MAP_TITLE,
    axis_config::NamedTuple=(;),
    hide_decorations::Bool=false,
    limits=(-3, 3, -3, 3)
)
    sols = solution.poincare_maps
    parameters = solution.initial_parameters
    #     t = parameters.timesteps
    # (; omega, alpha, beta) = parameters.parameters
    title = title_callback(parameters)
    (title isa String) || throw(ArgumentError("title_callback: sol_params -> string"))
    ax = CairoMakie.Axis(
        pos;
        xlabel=L"x",
        ylabel=L"y",
        limits=limits,
        #         aspect = CairoMakie.DataAspect(),
        title=LaTeXString(title),
        axis_config...,
    )
    if hide_decorations
        CairoMakie.hidedecorations!(ax)
    end
    foreach(sols) do sol
        _draw_poincare_map!(ax, sol)
    end
    return nothing
end

function visualize(
    solution::PointVortexSolution;
    outputfile::String="",
    title_callback::Function=_DEFAULT_TITLE,
    axis_config::NamedTuple=(;),
    hide_decorations::Bool=false,
)
    CairoMakie.with_theme(DEFAULT_THEME) do
        fig = CairoMakie.Figure()
        _draw_axis_with_vortex_trajectories!(
            fig[1, 1],
            solution,
            title_callback=title_callback,
            axis_config=axis_config,
            hide_decorations=hide_decorations
        )
        _figure_config!(fig)
        if !isempty(outputfile)
            CairoMakie.save(outputfile, fig, px_per_unit=DPI_MULTIPLIER)
        end
        return fig
    end
end

function visualize(
    solution::ParticlePoincareMapSolution;
    outputfile::String="",
    title_callback::Function=_DEFAULT_MAP_TITLE,
    axis_config::NamedTuple=(;),
    hide_decorations::Bool=false,
)
    CairoMakie.with_theme(DEFAULT_THEME) do
        fig = CairoMakie.Figure()
        _draw_axis_with_poincare_map!(
            fig[1, 1],
            solution,
            title_callback=title_callback,
            axis_config=axis_config,
            hide_decorations=hide_decorations
        )
        _figure_config!(fig)
        if !isempty(outputfile)
            CairoMakie.save(outputfile, fig, px_per_unit=DPI_MULTIPLIER)
        end
        return fig
    end
end

function visualize(
    solutions::Vector{ParticlePoincareMapSolution},
    ncols::Int=2;
    outputfile::String="",
    title_callback::Function=_DEFAULT_MAP_TITLE,
    axis_config::NamedTuple=(;),
    hide_decorations::Bool=false,
)
    fig_index = map(eachindex(solutions) .- 1) do k
        return (div(k, ncols), mod(k, ncols)) .+ 1
    end
    CairoMakie.with_theme(DEFAULT_THEME) do
        fig = CairoMakie.Figure()
        foreach(enumerate(solutions)) do (k, solution)
            i, j = fig_index[k]
            _draw_axis_with_poincare_map!(
                fig[i, j],
                solution,
                title_callback=title_callback,
                axis_config=axis_config,
                hide_decorations=hide_decorations
            )
            CairoMakie.rowsize!(fig.layout, i, CairoMakie.Aspect(1, 1))
            #             CairoMakie.colsize!(fig.layout, j, CairoMakie.Relative(1 / ncols))
        end
        _figure_config!(fig)
        if !isempty(outputfile)
            CairoMakie.save(outputfile, fig, px_per_unit=DPI_MULTIPLIER)
        end
        return fig
    end
end

function visualize(
    solutions::Vector{PointVortexSolution},
    ncols::Int=2;
    outputfile::String="",
    title_callback::Function=_DEFAULT_TITLE,
    axis_config::NamedTuple=(;),
    hide_decorations::Bool=false,
)
    fig_index = map(eachindex(solutions) .- 1) do k
        return (div(k, ncols), mod(k, ncols)) .+ 1
    end
    CairoMakie.with_theme(DEFAULT_THEME) do
        fig = CairoMakie.Figure()
        foreach(enumerate(solutions)) do (k, solution)
            i, j = fig_index[k]
            _draw_axis_with_vortex_trajectories!(
                fig[i, j],
                solution,
                title_callback=title_callback,
                axis_config=axis_config,
                hide_decorations=hide_decorations
            )
            CairoMakie.rowsize!(fig.layout, i, CairoMakie.Aspect(1, 1))
            #             CairoMakie.colsize!(fig.layout, j, CairoMakie.Relative(1 / ncols))
        end
        _figure_config!(fig)
        if !isempty(outputfile)
            CairoMakie.save(outputfile, fig, px_per_unit=DPI_MULTIPLIER)
        end
        return fig
    end
end

function visualize(
    solution::PointVortexParticleSolution;
    outputfile::String="",
    title_callback::Function=_DEFAULT_TITLE,
    axis_config::NamedTuple=(;),
    hide_decorations::Bool=false,
)
    CairoMakie.with_theme(DEFAULT_THEME) do
        fig = CairoMakie.Figure()
        _draw_axis_with_vortex_and_particle_trajectories!(
            fig[1, 1],
            solution,
            title_callback=title_callback,
            axis_config=axis_config,
            hide_decorations=hide_decorations
        )
        _figure_config!(fig)
        if !isempty(outputfile)
            CairoMakie.save(outputfile, fig, px_per_unit=DPI_MULTIPLIER)
        end
        return fig
    end
end



function visualize(
    solutions::Vector{PointVortexParticleSolution},
    ncols::Int=2;
    outputfile::String="",
    title_callback::Function=_DEFAULT_TITLE,
    axis_config::NamedTuple=(;),
    hide_decorations::Bool=false,
)
    fig_index = map(eachindex(solutions) .- 1) do k
        return (div(k, ncols), mod(k, ncols)) .+ 1
    end
    CairoMakie.with_theme(DEFAULT_THEME) do
        fig = CairoMakie.Figure()
        foreach(enumerate(solutions)) do (k, solution)
            i, j = fig_index[k]
            _draw_axis_with_vortex_and_particle_trajectories!(
                fig[i, j],
                solution,
                title_callback=title_callback,
                axis_config=axis_config,
                hide_decorations=hide_decorations
            )
            CairoMakie.rowsize!(fig.layout, i, CairoMakie.Aspect(1, 1))
            #             CairoMakie.colsize!(fig.layout, j, CairoMakie.Relative(1 / ncols))
        end
        _figure_config!(fig)
        if !isempty(outputfile)
            CairoMakie.save(outputfile, fig, px_per_unit=DPI_MULTIPLIER)
        end
        return fig
    end
end



function visualize(
    solution::ScalarFieldUnionType;
    outputfile::String="",
    title_callback::Function=_DEFAULT_TITLE,
    axis_config::NamedTuple=(;),
    hide_decorations::Bool=false,
    colormap=ColorSchemes.viridis
)
    title = title_callback(solution.initial_parameters)
    (title isa String) || throw(ArgumentError("title_callback: sol_params -> string"))
    CairoMakie.with_theme(DEFAULT_THEME) do
        fig = CairoMakie.Figure()
        _draw_axis_with_scalar_field!(
            fig[1, 1],
            solution,
            title_callback=title_callback,
            axis_config=axis_config,
            hide_decorations=hide_decorations,
            colormap=colormap
        )
        CairoMakie.rowsize!(fig.layout, 1, CairoMakie.Aspect(1, 1))
        _figure_config!(fig)
        if !isempty(outputfile)
            CairoMakie.save(outputfile, fig, px_per_unit=DPI_MULTIPLIER)
        end
        return fig
    end
end


function visualize(
    solutions::Union{Vector{<:ScalarFieldUnionType},Vector{Any}},
    ncols::Int=2;
    outputfile::String="",
    title_callback::Function=_DEFAULT_TITLE,
    axis_config::NamedTuple=(;),
    hide_decorations::Bool=false,
    colormap=ColorSchemes.turbo
)
    fig_index = map(eachindex(solutions) .- 1) do k
        return (div(k, ncols), mod(k, ncols)) .+ 1
    end
    CairoMakie.with_theme(DEFAULT_THEME) do
        fig = CairoMakie.Figure()
        foreach(enumerate(solutions)) do (k, solution)
            i, j = fig_index[k]
            _draw_axis_with_scalar_field!(
                fig[i, j],
                solution,
                title_callback=title_callback,
                axis_config=axis_config,
                hide_decorations=hide_decorations,
                colormap=colormap
            )
            CairoMakie.rowsize!(fig.layout, i, CairoMakie.Aspect(1, 1))
            #             CairoMakie.colsize!(fig.layout, j, CairoMakie.Relative(1 / ncols))
        end
        _figure_config!(fig)
        if !isempty(outputfile)
            CairoMakie.save(outputfile, fig, px_per_unit=DPI_MULTIPLIER)
        end
        return fig
    end

end
