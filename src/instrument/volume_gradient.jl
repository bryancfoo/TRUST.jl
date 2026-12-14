# VolumeGradient: the model averaged over sample points of one coordinate across the scattering volume (Phase 4.Q,
# OQ-74; docs/derivations/volume_gradient.md). The spreads themselves are rows of the trace; this type holds the sample
# count and which rows to read. The average itself is _accumulate_volume! in measure.jl.

"""
    VolumeGradient(trace::PlasmaTrace; samples::Integer = 9, floor_T_eV::Real = 1.0, floor_n_e_cm3::Real = 1.0e16)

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

A relative value must lie inside (-1, 1), and no leaf may have both a relative and an absolute row. A
`FittedVariable` bound directly to a relative spread has its bounds checked where the binding is resolved
(`ParameterSpec`); a dependent bound to one does not.

**The floor.** An absolute spread of a temperature or of `n_e` has a floor `ε`, `floor_T_eV` (one for every
species) or `floor_n_e_cm3`, each finite and `>= 0`. Where `x - |d| >= ε` the samples are those above. Otherwise
they are respaced, not clipped one by one:

    lo = min(x, ε),   hi = x + |d|
    x_q = lo + (hi - lo)(1 + sgn(d) s_q)/2,    sgn(d) = -1 for d < 0, else +1

so they are equally spaced over `[lo, hi]`, and a zero spread stays equal to no spread for a leaf below the floor.
The two branches meet at `x - |d| = ε`, where the model is continuous and its derivative is not. With a
`TimeBinIntegration` the rule is applied at each node. A relative spread and a spread of a flow have no floor.

Given to `Experiment` as `volume_gradient`, with the trace it was built from. `floor_T` and `floor_n_e` keep the two
floors as given, in SI, whether or not a spread uses them. `docs/derivations/volume_gradient.md`.
"""
struct VolumeGradient{N}
    samples::Int
    refs::NTuple{N,LeafRef}      # the leaves that are spread
    rows::NTuple{N,Int}          # the row of the trace's values that holds each one's spread
    relative::NTuple{N,Bool}
    floors::NTuple{N,Float64}    # SI; -Inf where the spread has no floor
    floor_T::Float64             # the floor_T_eV given, J
    floor_n_e::Float64           # the floor_n_e_cm3 given, m^-3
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

# The floor of one spread, in SI: the temperature's or the density's under an absolute spread of it, else -Inf.
function _spread_floor(ref::LeafRef, relative::Bool, floor_T::Float64, floor_n_e::Float64)
    relative && return -Inf
    ref.set === :n_e && return floor_n_e
    return ref.field === :T ? floor_T : -Inf
end

function VolumeGradient(trace::PlasmaTrace; samples::Integer=9, floor_T_eV::Real=1.0, floor_n_e_cm3::Real=1.0e16)
    samples >= 1 || throw(ArgumentError("VolumeGradient: samples must be >= 1; got $samples"))
    (isfinite(floor_T_eV) && floor_T_eV >= 0) || throw(ArgumentError(
        "VolumeGradient: floor_T_eV must be finite and >= 0; got $floor_T_eV"))
    (isfinite(floor_n_e_cm3) && floor_n_e_cm3 >= 0) || throw(ArgumentError(
        "VolumeGradient: floor_n_e_cm3 must be finite and >= 0; got $floor_n_e_cm3"))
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
    floor_T = Float64(floor_T_eV) * ACCEPTED_UNITS.T.T_eV
    floor_n_e = Float64(floor_n_e_cm3) * ACCEPTED_UNITS.n_e.n_e_cm3
    floors = map((ref, rel) -> _spread_floor(ref, rel, floor_T, floor_n_e), refs, relative)
    return VolumeGradient{length(rows)}(Int(samples), refs, rows, relative, floors, floor_T, floor_n_e)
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
