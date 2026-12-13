# VolumeGradient: the model averaged over sample points of one coordinate across the scattering volume (Phase 4.Q,
# OQ-74). The spreads themselves are rows of the trace; this type holds the sample count and which rows to read. The
# average itself is _accumulate_volume! in measure.jl.

"""
    VolumeGradient(trace::PlasmaTrace; samples::Integer = 9)

A spread of plasma values across the scattering volume ([OQ-74](../../dev/open_questions.md#oq-74)): the ideal
spectrum averaged over `n = samples` points of one coordinate `s` that every spread leaf shares,

    s_q = -1 + (2q - 1)/n,   q = 1 … n
    x_q = x (1 + d s_q)      a relative spread d (dimensionless)
    x_q = x + d s_q          an absolute spread d (SI)
    P[:, j] = (1/n) Σ_q S(p_q)

`x` is the leaf's value in the plasma at bin `j`, `d` its spread at that bin, `p_q` that plasma with every spread
leaf at its `x_q`, and `S(p)` the per-bin kernel's spectrum of one plasma, every in-kernel effect, the prefactor and
the gain included. The instrument chain acts once, on `P`. With a `TimeBinIntegration` the same average is taken at
each of its nodes, the leaf's row and the spread's row both interpolated to the node.

A spread's values are rows of the trace, at the path `volume_gradient.relative.<leaf>` or
`volume_gradient.absolute.<leaf>`; the constructor takes every such row, in row order. `samples` is the number of
equally weighted points across a linear gradient. Flipping the sign of every spread gives the same model.

A relative value must lie inside (-1, 1), and no leaf may have both a relative and an absolute row. An absolute
spread that carries a temperature or a density to zero or below is not refused here.

Given to `Experiment` as `volume_gradient`, with the trace it was built from.
"""
struct VolumeGradient{N}
    samples::Int
    refs::NTuple{N,LeafRef}      # the leaves that are spread
    rows::NTuple{N,Int}          # the row of the trace's values that holds each one's spread
    relative::NTuple{N,Bool}
end

# The segments of the leaf a spread's path spreads.
_spread_leaf(path::LeafPath) = LeafPath(path.segments[3:end])
_is_spread(path::LeafPath) = path.segments[1] == "volume_gradient"

# (refs, rows, relative) of every spread row of `trace`, in row order: each ref is the spread leaf's own.
function _spread_plan(trace::PlasmaTrace)
    rows = Tuple(i for i in eachindex(trace.paths) if _is_spread(trace.paths[i]))
    refs = map(i -> _resolve_leaf(trace.template, _spread_leaf(trace.paths[i])), rows)
    relative = map(i -> _is_relative_spread(trace.paths[i].segments), rows)
    return refs, rows, relative
end

function VolumeGradient(trace::PlasmaTrace; samples::Integer=9)
    samples >= 1 || throw(ArgumentError("VolumeGradient: samples must be >= 1; got $samples"))
    refs, rows, relative = _spread_plan(trace)
    isempty(rows) && throw(ArgumentError(
        "VolumeGradient: the trace holds no spread; add a row \"volume_gradient.relative.<leaf>\" or " *
        "\"volume_gradient.absolute.<leaf>\""))
    for i in eachindex(refs), k in (i+1):length(refs)
        refs[i] == refs[k] && throw(ArgumentError(
            "VolumeGradient: \"$(string(_spread_leaf(trace.paths[rows[i]])))\" has both a relative and an " *
            "absolute spread"))
    end
    for (row, rel) in zip(rows, relative), j in 1:nbins(trace)
        v = _primal_value(trace.values[row, j])
        isfinite(v) || throw(ArgumentError(
            "VolumeGradient: \"$(string(trace.paths[row]))\" is $v at bin $j; a spread must be finite"))
        (rel && abs(v) >= 1) && throw(ArgumentError(
            "VolumeGradient: \"$(string(trace.paths[row]))\" is $v at bin $j; a relative spread must be inside (-1, 1)"))
    end
    return VolumeGradient{length(rows)}(Int(samples), refs, rows, relative)
end

function Base.show(io::IO, g::VolumeGradient{N}) where {N}
    print(io, "VolumeGradient(samples=", g.samples, ", ", N, N == 1 ? " spread)" : " spreads)")
end

# Run by Experiment's constructor, so at every evaluation of every fit: the `nothing` case builds no string unless it
# throws.
function _check_volume_gradient(::Nothing, trace)
    i = findfirst(_is_spread, trace.paths)
    i === nothing || throw(ArgumentError(
        "Experiment: the trace holds the spread \"$(string(trace.paths[i]))\", but volume_gradient is nothing; " *
        "pass VolumeGradient(trace)"))
    return nothing
end
function _check_volume_gradient(g::VolumeGradient, trace)
    refs, rows, relative = _spread_plan(trace)
    (g.refs == refs && g.rows == rows && g.relative == relative) || throw(ArgumentError(
        "Experiment: the volume gradient was not built from this trace's spreads; pass VolumeGradient(trace)"))
    return nothing
end
