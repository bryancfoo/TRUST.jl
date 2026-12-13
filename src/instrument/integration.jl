# TimeBinIntegration: the model averaged over each fitted time window at N midpoint sub-nodes
# (Phase 4.P, OQ-73; docs/derivations/time_bin_integration.md). The windows, the nodes, and the interpolation plan of
# the trace's rows, computed once when the type is built.

"""
    TimeBinIntegration(; t_ns | t_s, starts_ns | starts_s, ends_ns | ends_s, substeps = 40, method = :midpoint)

The windows of the fitted time axis and the sub-nodes the ideal streak is averaged over in each
([OQ-73](../../dev/open_questions.md#oq-73)). `t` is the fitted axis, `starts` and `ends` the windows'
edges (all s, one per bin); `substeps` the number `N` of nodes a window; `method` is `:midpoint`.

Node `m` of window `k` is `starts[k] + (m - 1/2)(ends[k] - starts[k])/N`, weight `1/N`. At a node every
row of the trace's values is interpolated linearly in time between the two bins whose axis values
bracket it: `(1 - fraction[m,k]) * v[r, left[m,k]] + fraction[m,k] * v[r, left[m,k]+1]`, held at the end
bins' values beyond the axis, and held at the window's own bin on the side of a gap (`starts[k+1] >
ends[k]`). `held[k]` is true when every node of window `k` takes bin `k`'s values with no
interpolation, so that the window needs one evaluation.

`N = 1` is not "off": its node is the window's geometric midpoint, not the axis value `t[k]`.

Given to `Experiment` as `integration`, whose trace's axis must be `t`. The edges must satisfy `starts[k] <= t[k] <=
ends[k]`, and the windows must be in order and not overlap. `docs/derivations/time_bin_integration.md`.
"""
struct TimeBinIntegration
    method::Symbol
    substeps::Int
    t::Vector{Float64}
    starts::Vector{Float64}
    ends::Vector{Float64}
    left::Matrix{Int}
    fraction::Matrix{Float64}
    held::Vector{Bool}
end

function TimeBinIntegration(; substeps::Integer=40, method::Symbol=:midpoint, kwargs...)
    t = Float64.(_si_axis(:t, kwargs))
    starts = Float64.(_si_axis(:starts, kwargs))
    ends = Float64.(_si_axis(:ends, kwargs))
    _reject_extra_kwargs(kwargs, (:t_ns, :t_s, :starts_ns, :starts_s, :ends_ns, :ends_s))
    method === :midpoint || throw(ArgumentError(
        "TimeBinIntegration: method must be :midpoint; got :$method"))
    substeps >= 1 || throw(ArgumentError("TimeBinIntegration: substeps must be >= 1; got $substeps"))
    Nt = length(t)
    (length(starts) == Nt && length(ends) == Nt) || throw(ArgumentError(
        "TimeBinIntegration: t, starts and ends must have one length; got $Nt, $(length(starts)), $(length(ends))"))
    Nt >= 1 || throw(ArgumentError("TimeBinIntegration: at least one window is required"))
    for k in 1:Nt
        (isfinite(starts[k]) && isfinite(ends[k]) && starts[k] < ends[k]) || throw(ArgumentError(
            "TimeBinIntegration: window $k must have finite edges with start < end; got [$(starts[k]), $(ends[k])] s"))
        starts[k] <= t[k] <= ends[k] || throw(ArgumentError(
            "TimeBinIntegration: t[$k] = $(t[k]) s is outside its window [$(starts[k]), $(ends[k])] s"))
        k == 1 && continue
        starts[k] >= ends[k-1] || throw(ArgumentError(
            "TimeBinIntegration: window $k starts at $(starts[k]) s, before window $(k-1) ends at $(ends[k-1]) s"))
        t[k] > t[k-1] || throw(ArgumentError("TimeBinIntegration: t must be strictly increasing; bin $k is not"))
    end

    N = Int(substeps)
    left = Matrix{Int}(undef, N, Nt)
    fraction = Matrix{Float64}(undef, N, Nt)
    held = Vector{Bool}(undef, Nt)
    for k in 1:Nt
        for m in 1:N
            q = starts[k] + (m - 0.5) * (ends[k] - starts[k]) / N
            j, f = k, 0.0
            if q < t[k] && k > 1 && starts[k] == ends[k-1]
                j = k - 1
                f = (q - t[k-1]) / (t[k] - t[k-1])
            elseif q > t[k] && k < Nt && starts[k+1] == ends[k]
                f = (q - t[k]) / (t[k+1] - t[k])
            end
            left[m, k] = j
            fraction[m, k] = f
        end
        held[k] = all(m -> left[m, k] == k && fraction[m, k] == 0.0, 1:N)
    end
    return TimeBinIntegration(method, N, t, starts, ends, left, fraction, held)
end

function Base.show(io::IO, b::TimeBinIntegration)
    print(io, "TimeBinIntegration(:", b.method, ", substeps=", b.substeps, ", ", length(b.t), " windows)")
end

# The windows and the sub-nodes alone: everything else in the type follows from them and the axis.
_same_integration(a, b) = a === b
_same_integration(a::TimeBinIntegration, b::TimeBinIntegration) =
    a === b || (a.method === b.method && a.substeps == b.substeps && a.t == b.t && a.starts == b.starts && a.ends == b.ends)

_check_integration(::Nothing, trace, effects) = nothing
function _check_integration(b::TimeBinIntegration, trace, effects::Tuple)
    length(b.t) == length(trace.axis) || throw(ArgumentError(
        "Experiment: the integration has $(length(b.t)) windows, but the trace has $(length(trace.axis)) bins"))
    for j in eachindex(b.t)
        b.t[j] == trace.axis[j] || throw(ArgumentError(
            "Experiment: the integration's axis disagrees with the trace's at bin $j"))
    end
    any(e -> _chain_class(e) === :TemporalIRF, effects) && throw(ArgumentError(
        "Experiment: a time-bin integration cannot stand beside a TemporalIRF: the detector's time response " *
        "would have to act on the fine model before the average, which is not built"))
    return nothing
end

# A trace of one bin with `trace`'s template and row plan and its own values: one node's plasma is
# plasma(node, 1), built as a bin's is, after _node_values! has filled the column. One per task.
function _node_trace(trace::PlasmaTrace{FT,P,A,M,E,I}) where {FT,P,A,M,E,I}
    return PlasmaTrace{FT,P,Vector{FT},Matrix{FT},E,I}(trace.template, trace.axis_name, FT[trace.axis[1]],
        trace.paths, Matrix{FT}(undef, size(trace.values, 1), 1), trace.n_e_row, trace.electron_rows, trace.ion_rows)
end

# Column 1 of `out`: the trace's rows at node m of window k.
function _node_values!(out::AbstractMatrix, values::AbstractMatrix, b::TimeBinIntegration, m::Integer, k::Integer)
    j = b.left[m, k]
    f = b.fraction[m, k]
    if f == 0.0
        @inbounds for r in axes(values, 1)
            out[r, 1] = values[r, j]
        end
    else
        @inbounds for r in axes(values, 1)
            out[r, 1] = (1 - f) * values[r, j] + f * values[r, j+1]
        end
    end
    return out
end
