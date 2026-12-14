"""
    ode_calc

Low-level wrappers around `DifferentialEquations.jl` used by the rest of the
project:

- `calc_cauchy_ode` — solve a single Cauchy problem or a batch of Cauchy
  problems that share the same parameter set `p`;
- `calc_poincare_map` — compute a Poincaré map (single trajectory or batch,
  with shared `p`);
- `DIFF_EQ_DEFAULT_SOLVER_KWARGS` — default solver options;
- `@in_parallel_log` — spawn a task with start/end progress logging.

All public functions accept a `NamedTuple` of parameters `p` that is shared
by every trajectory in a batch; per-trajectory parameters are not supported.
"""
module ode_calc

using Printf: Printf, format
using Dates: Dates
import DifferentialEquations: DifferentialEquations as DE

export DIFF_EQ_DEFAULT_SOLVER_KWARGS
export calc_cauchy_ode
export calc_poincare_map
export @in_parallel_log

# --- constants --------------------------------------------------------------

"""
    DIFF_EQ_DEFAULT_SOLVER_KWARGS

Default keyword arguments passed to `DifferentialEquations.solve` by the
functions in this module.

Fields:
- `alg = DE.Vern9()` — 9th-order explicit Runge–Kutta method;
- `reltol = 1e-8` — relative tolerance;
- `abstol = 1e-8` — absolute tolerance;
- `maxiters = typemax(Int)` — effectively unbounded iteration count.

Can be overridden per call via the `solver_kwargs` keyword argument.
"""
const DIFF_EQ_DEFAULT_SOLVER_KWARGS = (
    alg=DE.Vern9(),
    reltol=1e-8,
    abstol=1e-8,
    maxiters=typemax(Int),
)

"""
    POINCARE_DEFAULT_T_MAX

Default maximum integration time used by [`calc_poincare_map`](@ref).
"""
const POINCARE_DEFAULT_T_MAX = 1e10

# --- logging ----------------------------------------------------------------

"""
    _log_calc(message::String, k::Int, n::Int) -> nothing

Print a progress line to `stdout` in the format

    thread <tid> || <timestamp> || <k> / <n> || <message>

Used inside `@in_parallel_log` to report the start and end of each parallel
task together with its ordinal `k` and total `n`.

# Arguments
- `message::String` — text label (`"start"`, `"end"`, etc.);
- `k::Int` — 1-based index of the current task;
- `n::Int` — total number of tasks.
"""
function _log_calc(message::String, k::Int, n::Int)
    Printf.@printf("thread %3i || %16s || %6i / %6i || %s\n", Threads.threadid(), string(Dates.now()), k, n, message)
    return nothing
end

"""
    _log_calc(message::String) -> nothing

Print a progress line without an ordinal counter in the format

    thread <tid> || <timestamp> || <message>

Used by `@in_parallel_log` when `k` and `n` are not available
(e.g. single-trajectory case).

# Arguments
- `message::String` — text label (`"start"`, `"end"`, etc.).
"""
function _log_calc(message::String)
    Printf.@printf("thread %3i || %16s || %s\n", Threads.threadid(), string(Dates.now()), message)
    return nothing
end

"""
    _log_poincare_progress(n::Int, t::Float64) -> nothing

Print the current number of recorded section crossings `n` and the current
integration time `t`. Used by `_poincare_map_callback` to report progress.
"""
function _log_poincare_progress(n::Int, t::Float64)
    Printf.@printf("thread %2i || n_points = %5i || t = %.1f\n", Threads.threadid(), n, t)
    return nothing
end

"""
    _spawn_logged(f::Function[, k, n]) -> Task

Run `f()` on a separate thread via `Threads.@spawn`, logging `"start"`
before and `"end"` after. If `k` and `n` are supplied, each log line also
contains the ordinal `k` and total `n`.
"""
function _spawn_logged(f::Function, k::Int, n::Int)
    Threads.@spawn begin
        _log_calc("start", k, n)
        val = f()
        _log_calc("end", k, n)
        val
    end
end

function _spawn_logged(f::Function)
    Threads.@spawn begin
        _log_calc("start")
        val = f()
        _log_calc("end")
        val
    end
end

# --- solve helpers ----------------------------------------------------------

"""
    _stack_solution(sol) -> Matrix{Float64}

Convert the solution object `sol` returned by `DE.solve` into a matrix whose
columns are the time slices and whose rows are the state components.

Returns an empty `(0 × n_state)` matrix when `sol.u` is empty (e.g. no
Poincaré crossings were recorded), instead of throwing the `ArgumentError`
produced by `stack` on an empty vector.

# Arguments
- `sol` — a `DE.ODESolution` (or compatible) object.
"""
function _stack_solution(sol)
    isempty(sol.u) && return Matrix{Float64}(undef, 0, length(sol.prob.u0))
    return stack(sol.u)
end

# --- Poincaré callback ------------------------------------------------------

"""
    _poincare_map_callback(hyperplane::Function, npoints::Int;
                           log_flag::Bool = true) -> DE.CallbackSet

Build a `DifferentialEquations.CallbackSet` that records the state each time
a trajectory crosses the section defined by `hyperplane` and stops the
integration once `npoints` crossings have been recorded.

The callback consists of:
- a `ContinuousCallback` that triggers on sign changes of `hyperplane(u)`
  and saves the state (with `save_positions = (true, false)`);
- a `DiscreteCallback` that terminates integration when the number of saved
  states reaches `npoints`.

!!! note "Reliance on save options"
    The condition of `cb2` uses `length(integrator.sol.u)` to count crossings.
    This is correct only when the surrounding `solve` is called with
    `save_everystep = false`, `save_start = false`, `save_end = false`, and
    `save_positions = (true, false)`. `calc_poincare_map` sets these options
    explicitly; changing them elsewhere will break the counting.

# Arguments
- `hyperplane::Function` — function `u -> Real` whose sign change indicates
  a crossing of the Poincaré section;
- `npoints::Int` — number of crossings after which integration is terminated;
- `log_flag::Bool` — if `true`, print progress every 20 crossings.

# Returns
A `DE.CallbackSet` suitable for passing as the `callback` keyword argument
to `DE.solve`.
"""
function _poincare_map_callback(
    hyperplane::Function,
    npoints::Int;
    log_flag::Bool=true,
)
    section_crossing(u, t, integrator) = hyperplane(u)

    function record_crossing!(integrator)
        n = length(integrator.sol.u)
        if log_flag && n % 20 == 0
            _log_poincare_progress(n, integrator.sol.t[end])
        end
        return nothing
    end

    enough_crossings(u, t, integrator) = length(integrator.sol.u) >= npoints
    stop!(integrator) = DE.terminate!(integrator)

    cb_continuous = DE.ContinuousCallback(
        section_crossing, record_crossing!, nothing;
        save_positions=(true, false),
    )
    cb_stop = DE.DiscreteCallback(
        enough_crossings, stop!;
        save_positions=(false, false),
    )
    return DE.CallbackSet(cb_continuous, cb_stop)
end

# --- Cauchy problem ---------------------------------------------------------

"""
    calc_cauchy_ode(f, ic, tspan, p; solver_kwargs, return_time) -> ...

Solve a single Cauchy problem `du/dt = f(u, p, t)` with initial condition
`ic` on the interval `tspan`.

# Arguments
- `f::Function` — right-hand side `f(du, u, p, t)` (in-place form) or
  `f(u, p, t) -> du` (out-of-place form), as accepted by `DE.ODEProblem`;
- `ic::Vector{Float64}` — initial state;
- `tspan::Tuple{Float64,Float64}` — integration interval;
- `p::NamedTuple` — parameters passed to `f`.

# Keyword arguments
- `solver_kwargs` — `NamedTuple` of keyword arguments forwarded to
  `DE.solve`. Defaults to [`DIFF_EQ_DEFAULT_SOLVER_KWARGS`](@ref);
- `return_time::Bool` — if `true`, return `(sol.t, data)` where `data` is
  the stacked state matrix; otherwise return only `data`.

# Returns
- `return_time = false` — `Matrix{Float64}` of shape `(n_state, n_saved)`;
- `return_time = true` — `Tuple{Vector{Float64}, Matrix{Float64}}`.
"""
function calc_cauchy_ode(
    f::Function,
    ic::Vector{Float64},
    tspan::Tuple{Float64,Float64},
    p::NamedTuple;
    solver_kwargs=DIFF_EQ_DEFAULT_SOLVER_KWARGS,
    return_time::Bool=false,
)
    prob = DE.ODEProblem(f, ic, tspan, p)
    sol = DE.solve(prob; solver_kwargs...)
    data = _stack_solution(sol)
    return return_time ? (sol.t, data) : data
end

"""
    calc_cauchy_ode(f, ics, tspan, p; solver_kwargs, return_time) -> Vector

Solve a batch of Cauchy problems that share the same parameter set `p`.
Each initial condition in `ics` is integrated on a separate thread via
[`@in_parallel_log`](@ref), and progress is logged with per-task indices.

# Arguments
- `f::Function` — right-hand side, as in the single-trajectory method;
- `ics::Vector{Vector{Float64}}` — list of initial states;
- `tspan::Tuple{Float64,Float64}` — integration interval (shared);
- `p::NamedTuple` — parameters passed to each `f` (shared by all trajectories).

# Keyword arguments
- `solver_kwargs` — forwarded to `DE.solve`;
- `return_time::Bool` — controls the return value of each element (see the
  single-trajectory method).

# Returns
`Vector` of the same length as `ics`, each element being whatever
`calc_cauchy_ode(f, ic, tspan, p; ...)` returns for the corresponding `ic`.
"""
function calc_cauchy_ode(
    f::Function,
    ics::Vector{Vector{Float64}},
    tspan::Tuple{Float64,Float64},
    p::NamedTuple;
    solver_kwargs=DIFF_EQ_DEFAULT_SOLVER_KWARGS,
    return_time::Bool=false,
)
    n = length(ics)
    tasks = [
        _spawn_logged(() -> calc_cauchy_ode(f, ic, tspan, p;
            solver_kwargs=solver_kwargs,
            return_time=return_time),
            i, n)
        for (i, ic) in enumerate(ics)
    ]
    return fetch.(tasks)
end

# --- Poincaré map -----------------------------------------------------------

"""
    calc_poincare_map(f, ic, npoints, hyperplane, p;
                      solver_kwargs, return_time, t_max, log_flag) -> ...

Compute the Poincaré map of the flow defined by `f`: integrate the trajectory
starting from `ic` and record the state each time it crosses the section
defined by `hyperplane`, stopping after `npoints` crossings or at
`t = t_max`.

The `solve` options are adjusted from `solver_kwargs` to be suitable for
Poincaré sections: `reltol = 0`, `abstol = 1e-12`, `save_everystep = false`,
`save_start = false`, `save_end = false`, `save_positions = (true, false)`
(in the callback), and `maxiters = typemax(Int)`.

# Arguments
- `f::Function` — right-hand side, as in `calc_cauchy_ode`;
- `ic` — either a single `Vector{Float64}` or a `Vector{Vector{Float64}}`
  for a batch of trajectories;
- `npoints::Int` — number of section crossings to collect before termination;
- `hyperplane::Function` — scalar function `u -> Real` whose sign change
  indicates a crossing of the section;
- `p::NamedTuple` — parameters shared by all trajectories (per-trajectory
  parameters are not supported).

# Keyword arguments
- `solver_kwargs` — overrides merged on top of
  [`DIFF_EQ_DEFAULT_SOLVER_KWARGS`](@ref);
- `return_time::Bool` — forwarded to `calc_cauchy_ode`;
- `t_max::Float64` — maximum integration time, defaults to
  [`POINCARE_DEFAULT_T_MAX`](@ref);
- `log_flag::Bool` — whether to print progress every 20 crossings. Defaults
  to `true` for a single trajectory and `false` for a batch (to avoid
  interleaved output from parallel tasks).

# Returns
Same shape as `calc_cauchy_ode`: a stacked state matrix (or `(sol.t, data)`
when `return_time = true`) for a single trajectory, or a `Vector` of such
results for a batch. If no crossings are recorded, the returned matrix has
zero columns.
"""
function calc_poincare_map(
    f::Function,
    ic::Union{Vector{Float64},Vector{Vector{Float64}}},
    npoints::Int,
    hyperplane::Function,
    p::NamedTuple;
    solver_kwargs=DIFF_EQ_DEFAULT_SOLVER_KWARGS,
    return_time::Bool=false,
    t_max::Float64=POINCARE_DEFAULT_T_MAX,
    log_flag::Bool=ic isa Vector{Float64},
)
    callback = _poincare_map_callback(hyperplane, npoints; log_flag=log_flag)
    poincare_kwargs = merge(
        solver_kwargs,
        (
            reltol=0,
            abstol=1e-12,
            save_everystep=false,
            save_start=false,
            save_end=false,
            callback=callback,
            maxiters=typemax(Int),
        ),
    )
    return calc_cauchy_ode(
        f, ic, (0.0, t_max), p;
        solver_kwargs=poincare_kwargs,
        return_time=return_time,
    )
end

end