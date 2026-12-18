# Experiment: a PlasmaTrace, a ProbeBeam, a Collection, the detector axes, and the instrument
# chain in canonical order. conventions.md Section 4; spec D15, D40, D44.

using Printf: @printf

"""
    Experiment{FT<:Real, T<:PlasmaTrace{FT}, PB<:ProbeBeam, CO<:Collection, L<:AbstractVector,
               A<:AbstractVector, E<:Tuple, O<:Tuple, B<:Union{Nothing,TimeBinIntegration},
               V<:Union{Nothing,VolumeGradient}}

A `PlasmaTrace`, a `ProbeBeam`, a `Collection`, the detector axes (`lambda` in m, `t` in s, both
strictly increasing), and the instrument chain **already sorted into canonical order** —
kernel effects, `SpectralIRF`, `TemporalIRF`, `Sensitivity`, backgrounds
([OQ-13](../../dev/open_questions.md#oq-13)). `operators` is parallel to `effects`: the
value `_prepare` built for that effect, or `nothing`. `FT` is the trace's own element type;
the probe, the collection, the axes and the effects may carry a different (possibly dual) type of
their own — `_streak_eltype` is where all of that is finally reconciled (spec D16).

Built with `Experiment(; trace, probe, collection, lambda_nm | lambda_m = nothing,
t_ns | t_s = nothing, effects = (), prefactor::Symbol = :first_order, gain::Symbol = :none,
integration = nothing, volume_gradient = nothing)`.
The time axis is the trace's: if `t_ns`/`t_s` is omitted, `expt.t` is `trace.axis`; if given, it
must agree with `trace.axis` to `rtol = 1e-12` (else an error naming the first bin that
disagrees), and the *stored* axis is still `trace.axis` — two sources of truth for one axis is the
trap this closes (Pitfall 23). **The wavelength axis works the same way against `collection`'s
dispersion**: if `lambda_nm`/`lambda_m` is omitted and `collection` carries a dispersion,
`expt.lambda` is `detector_axis(collection)`; if both are given, they must agree to
`rtol = 1e-12` (spec D44).

`prefactor` and `gain` are the two `spectrum` options the forward model carries (`conventions.md`
1.8): `gain` is `:none` (the default, the model before Phase 4.H bitwise), `:convective` or `:weak`,
Turnbull's convective gain, which needs the probe's intensity and diameter. Every evaluation the
package makes of this experiment's spectrum, in `measure`, the Jacobian and the resonance-width
check, takes it ([OQ-57](../../dev/open_questions.md#oq-57), Phase 4.H spec D5, D6).

`integration` is `nothing` (the default: the model at each bin's one time) or a `TimeBinIntegration`, the model averaged over
each bin's window ([OQ-73](../../dev/open_questions.md#oq-73)); it is refused beside a `TemporalIRF`.

`volume_gradient` is `nothing` (the default: one plasma a bin) or a `VolumeGradient`, the model averaged over a spread of
plasma values across the scattering volume ([OQ-74](../../dev/open_questions.md#oq-74)). It must have been built from
this trace, and a trace that holds a spread row needs it. It may stand beside a `TemporalIRF` and beside a
`TimeBinIntegration`.

Spec D15, D40, D44.
"""
struct Experiment{FT<:Real,T<:PlasmaTrace{FT},PB<:ProbeBeam,CO<:Collection,L<:AbstractVector,
    A<:AbstractVector,E<:Tuple,O<:Tuple,B<:Union{Nothing,TimeBinIntegration},V<:Union{Nothing,VolumeGradient}}
    trace::T
    probe::PB
    collection::CO
    lambda::L
    t::A
    effects::E
    operators::O
    prefactor::Symbol
    gain::Symbol
    integration::B
    volume_gradient::V
end

"""
    _check_gain(gain::Symbol) -> Symbol

`Experiment`'s `gain`, validated once in its constructor (Phase 4.H spec D5): `:none`, `:convective`
or `:weak`, the three values `spectrum`'s own `gain` takes (`conventions.md` 1.8); anything else
throws, naming the three. Returns `gain` itself: `_convective_gain` dispatches on the `Symbol`, so,
unlike `_prefactor_flag`, there is nothing to convert it to.
"""
function _check_gain(gain::Symbol)
    gain in (:none, :convective, :weak) || throw(ArgumentError(
        "Experiment: gain must be :none, :convective or :weak; got :$gain"))
    return gain
end

"""
    _si_axis(quantity::Symbol, kwargs) -> AbstractVector

Like `_si_value`, but for a vector-valued keyword: returns the given array **unchanged**
(`===`) when its unit keyword's factor is exactly `1` (the canonical SI keyword given
directly — `lambda_m`, `t_s`), and a freshly broadcast array otherwise. `_si_value` always
multiplies, which for a `Vector` allocates a new array even when the factor is `1.0` and so
never preserves identity; `Experiment`'s `expt.lambda` is required to be `===` the array the
user gave when it was already SI (EF12, Pitfall 11).
"""
function _si_axis(quantity::Symbol, kwargs)
    row = getfield(ACCEPTED_UNITS, quantity)
    present = Tuple(k for k in keys(row) if haskey(kwargs, k))
    if length(present) == 0
        throw(ArgumentError("no unit keyword given for $quantity; expected exactly one of $(keys(row))"))
    elseif length(present) > 1
        throw(ArgumentError("more than one unit keyword given for $quantity: $present; expected exactly one"))
    end
    key = present[1]
    factor = getfield(row, key)
    raw = kwargs[key]
    return isone(factor) ? raw : raw .* factor
end

function _check_lambda_axis(lambda::AbstractVector)
    isempty(lambda) && throw(ArgumentError("wavelength axis must be strictly increasing"))
    for l in 2:length(lambda)
        lambda[l] > lambda[l-1] || throw(ArgumentError("wavelength axis must be strictly increasing"))
    end
    return nothing
end

function _stable_sort_effects(effects::Tuple)
    v = collect(effects)
    sort!(v; by=e -> (_chain_order(e), _kernel_rank(e)), alg=Base.Sort.MergeSort)
    return Tuple(v)
end

"""
    _check_unique_chain_classes(effects::Tuple)

At most one effect of each `_chain_class` other than `:none` (spec D8): `SpectralIRF`,
`TemporalIRF`, `Sensitivity`, and, since Step 4.A.1a, `WavelengthCalibration` — chain order 1
holds several different types (`KSmearing`, `TabulatedKSmearing`, `WavelengthCalibration`,
`PixelIntegration`), which is why this counts by `_chain_class` rather than by `_chain_order` as it did through Phase 3.

Spec D8.
"""
function _check_unique_chain_classes(effects::Tuple)
    counts = Dict{Symbol,Int}()
    for e in effects
        c = _chain_class(e)
        c === :none && continue
        counts[c] = get(counts, c, 0) + 1
    end
    for (c, n) in counts
        n > 1 && throw(ArgumentError("Experiment: only one $(c) is allowed"))
    end
    return nothing
end

"""
    _check_per_bin_scale(effects::Tuple, nt::Int)

A per-bin `Sensitivity` scale (Phase 4.I spec D15, [OQ-59](../../dev/open_questions.md#oq-59)
item 1): its length must be the trace's bin count, and it may not stand beside a `TemporalIRF`,
since the amplitude is applied after the temporal IRF, one column each, while a probe-power factor
acting before the smearing is a different model, not built. Nothing is checked for a chain whose
every `_scale_bins` is zero (every chain before Phase 4.I).
"""
function _check_per_bin_scale(effects::Tuple, nt::Int)
    n = maximum(_scale_bins, effects; init=0)
    n == 0 && return nothing
    n == nt || throw(ArgumentError(
        "Experiment: Sensitivity's per-bin scale has $n values, but the trace has $nt bins"))
    any(e -> _chain_class(e) === :TemporalIRF, effects) && throw(ArgumentError(
        "Experiment: a per-bin Sensitivity scale cannot stand beside a TemporalIRF: the per-bin " *
        "amplitude is defined after the temporal IRF, one column each, and a probe-power factor " *
        "before the smearing is a different model, which is not built"))
    return nothing
end

"""
    _resolve_lambda_axis(collection::Collection, kwargs) -> AbstractVector

The wavelength axis: the given `lambda_nm`/`lambda_m` when present, `detector_axis(collection)`
when omitted and `collection` carries a dispersion, else the natural "no unit keyword given"
error of `_si_axis`. When both are present they must agree to `rtol = 1e-12`, else an error
naming the first disagreeing bin (spec D44, mirroring `t`'s fallback against `trace.axis`).
"""
function _resolve_lambda_axis(collection::Collection, kwargs)
    row = getfield(ACCEPTED_UNITS, :lambda)
    lambda_given = any(k -> haskey(kwargs, k), keys(row))
    has_dispersion = !iszero(collection.dispersion)

    if lambda_given
        lambda = _si_axis(:lambda, kwargs)
        if has_dispersion
            axis2 = detector_axis(collection)
            length(axis2) == length(lambda) || throw(ArgumentError(
                "Experiment: the given lambda has $(length(lambda)) bins but the collection's " *
                "dispersion implies $(length(axis2))"))
            for l in eachindex(lambda)
                isapprox(lambda[l], axis2[l]; rtol=1e-12) || throw(ArgumentError(
                    "Experiment: the given lambda disagrees with the collection's dispersion at bin $l"))
            end
        end
        return lambda
    elseif has_dispersion
        return detector_axis(collection)
    else
        return _si_axis(:lambda, kwargs)   # throws: no unit keyword given for lambda
    end
end

function Experiment(; trace::PlasmaTrace, probe::ProbeBeam, collection::Collection, effects=(),
    prefactor::Symbol=:first_order, gain::Symbol=:none,
    integration::Union{Nothing,TimeBinIntegration}=nothing,
    volume_gradient::Union{Nothing,VolumeGradient}=nothing, kwargs...)
    return _experiment(nothing; trace=trace, probe=probe, collection=collection, effects=effects,
        prefactor=prefactor, gain=gain, integration=integration, volume_gradient=volume_gradient, kwargs...)
end

"""
    _experiment(template; trace, probe, collection, effects, prefactor, gain, integration, volume_gradient, kwargs...)

The body of the `Experiment` constructor (Phase O, Step O.3, part B), with one more argument, `template`: `nothing`, as the public
constructor passes, or an `Experiment`, as `unflatten` passes its own. An effect keeps the template's operator where all of this
holds: both experiments have the same number of effects; the effect is the same object (`===`) as the template's at that place;
and the wavelength axis and the time axis are the same objects as the template's. Otherwise `_prepare` is called, as for
every effect without a template. Under derivatives the trace is rebuilt, so the time axis is another object and everything is
prepared. Nothing writes into an operator after it is made, which is why sharing one is safe.
"""
function _experiment(template::Union{Nothing,Experiment}; trace::PlasmaTrace, probe::ProbeBeam, collection::Collection,
    effects, prefactor::Symbol, gain::Symbol, integration::Union{Nothing,TimeBinIntegration},
    volume_gradient::Union{Nothing,VolumeGradient}, kwargs...)
    t_row = getfield(ACCEPTED_UNITS, :t)
    t_given = any(k -> haskey(kwargs, k), keys(t_row))

    lambda = _resolve_lambda_axis(collection, kwargs)
    _reject_extra_kwargs(kwargs, (:lambda_nm, :lambda_m, :t_ns, :t_s))
    _prefactor_flag(prefactor)
    _check_gain(gain)

    _check_lambda_axis(lambda)

    if t_given
        t_raw = _si_axis(:t, kwargs)
        length(t_raw) == length(trace.axis) || throw(ArgumentError(
            "Experiment: the given t has $(length(t_raw)) bins but the trace's axis has $(length(trace.axis))"))
        for j in eachindex(t_raw)
            isapprox(t_raw[j], trace.axis[j]; rtol=1e-12) || throw(ArgumentError(
                "Experiment: the given t disagrees with the trace's axis at bin $j"))
        end
    end
    t = trace.axis

    effects_tuple = Tuple(effects)
    sorted_effects = _stable_sort_effects(effects_tuple)
    _check_unique_chain_classes(sorted_effects)
    _check_per_bin_scale(sorted_effects, length(trace.axis))

    _check_integration(integration, trace, sorted_effects)
    _check_volume_gradient(volume_gradient, trace)

    operators = _experiment_operators(sorted_effects, lambda, t, template)

    FT = eltype(trace)
    return Experiment{FT,typeof(trace),typeof(probe),typeof(collection),typeof(lambda),typeof(t),
        typeof(sorted_effects),typeof(operators),typeof(integration),typeof(volume_gradient)}(
        trace, probe, collection, lambda, t, sorted_effects, operators, prefactor, gain, integration,
        volume_gradient)
end

# The operators of `effects`: all prepared where there is no template (the public constructor); with one, the template's
# operator for every effect that is its own at its place, on the same two axes (see `_experiment`).
_experiment_operators(effects::Tuple, lambda, t, ::Nothing) = map(e -> _prepare(e, lambda, t), effects)
function _experiment_operators(effects::Tuple, lambda, t, template::Experiment)
    same = length(effects) == length(template.effects) && lambda === template.lambda && t === template.t
    return ntuple(i -> same && effects[i] === template.effects[i] ? template.operators[i] :
                       _prepare(effects[i], lambda, t), Val(length(effects)))
end

"""
    Base.axes(expt::Experiment) -> (lambda, t)

A plain two-tuple of the coordinate vectors of `measure(expt)`'s two dimensions, in order.
Not re-exported: this is a method on `Base.axes`.

Spec D15.
"""
Base.axes(expt::Experiment) = (expt.lambda, expt.t)

# --- show (spec D15, D29) ---

function Base.show(io::IO, expt::Experiment)
    print(io, "Experiment($(length(expt.lambda)) x $(length(expt.t)), $(length(expt.effects)) effects)")
end

function Base.show(io::IO, ::MIME"text/plain", expt::Experiment)
    println(io, "Experiment")
    @printf(io, "  lambda: %e to %e nm (%d bins)\n", lambda_from_si(expt.lambda[1], :lambda_nm),
        lambda_from_si(expt.lambda[end], :lambda_nm), length(expt.lambda))
    @printf(io, "  t:      %e to %e ns (%d bins)\n", t_from_si(expt.t[1], :t_ns),
        t_from_si(expt.t[end], :t_ns), length(expt.t))
    print(io, "  probe:      ")
    show(io, expt.probe)
    println(io)
    print(io, "  collection: ")
    show(io, expt.collection)
    println(io)
    expt.gain === :none || println(io, "  gain:       :", expt.gain)
    expt.integration === nothing || println(io, "  integration: ", expt.integration)
    expt.volume_gradient === nothing || println(io, "  volume gradient: ", expt.volume_gradient)
    println(io, "  chain:")
    for e in expt.effects
        print(io, "    ")
        show(io, e)
        println(io, "  (islinear=$(islinear(e)))")
    end
end
