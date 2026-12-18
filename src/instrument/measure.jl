# ideal_streak, measure and the per-bin kernel; foreach_bin! and BinCache, the loop over time
# bins, foreach_window!, the loop over slice_scatter's windows, and pin_blas_threads. This is the only
# file in the package that mentions threads (conventions.md Section 6). Spec D16, D17; Phase O D16.

using LinearAlgebra: mul!
using LinearAlgebra.BLAS: set_num_threads, get_num_threads
using OhMyThreads: @tasks, DynamicScheduler, tforeach

"""
    _effect_eltype(e::AbstractInstrumentEffect) -> Type

`promote_type` over `values(parameters(e))`, or `Bool` (the promotion identity) for an effect
with no parameters. A value that is itself a `Tuple` (`PolynomialBackground`'s `coefficients`)
is flattened one level first, so every entry is promoted individually rather than the tuple's
own (non-numeric) type being fed to `promote_type`; a `Vector` (a per-bin `Sensitivity.scale`,
Phase 4.I spec D16) contributes its element type.
"""
function _effect_eltype(e::AbstractInstrumentEffect)
    p = values(parameters(e))
    isempty(p) && return Bool
    types = Type[]
    for v in p
        if v isa Tuple
            for vi in v
                push!(types, typeof(vi))
            end
        elseif v isa AbstractVector
            push!(types, eltype(v))
        else
            push!(types, typeof(v))
        end
    end
    return promote_type(types...)
end

"""
    _streak_eltype(expt::Experiment) -> Type{<:Real}

The element type of `measure(expt)`/`ideal_streak(expt)`: `promote_type` of `eltype(expt.trace)`,
the geometry's own element type, `eltype(expt.lambda)`, `eltype(expt.t)`, `_effect_eltype(e)` for
every effect (plus `eltype(e.image)` for an `ImageBackground`). **This is the one place the
element type is decided; every cache and output buffer downstream is typed from it** (Pitfall
3).

Spec D16.
"""
function _streak_eltype(expt::Experiment)
    FT = promote_type(eltype(expt.trace), typeof(expt.probe.lambda), typeof(expt.collection.theta),
        eltype(expt.lambda), eltype(expt.t))
    for e in expt.effects
        FT = promote_type(FT, _effect_eltype(e))
        e isa ImageBackground && (FT = promote_type(FT, eltype(e.image)))
    end
    return FT
end

"""
    BinCache{FT<:Real}

The per-task scratch space for the per-bin kernel: a length-`N_λ` column buffer.
"""
mutable struct BinCache{FT<:Real}
    column::Vector{FT}
end
_make_cache(::Type{FT}, nlambda::Integer) where {FT} = BinCache{FT}(Vector{FT}(undef, nlambda))

"""
    foreach_bin!(kernel!, nbins::Integer, cache_factory; scheduler::Symbol = :auto)

Calls `kernel!(j, cache)` once for every `j` in `1:nbins`. `cache_factory()` is called once per
task and its result passed to every call that task makes. **This is one of the two functions in the
package that mention threads or chunking, the other being `foreach_window!`** (`conventions.md` 6.2); caches are per task, never
selected by the running task's own thread number (`conventions.md` 6.3, Pitfall 1: never index
a cache by the identifier `Threads` assigns the current thread). `scheduler` is `:auto` (the
default) or `:serial`.

`:serial`, or `:auto` with `Threads.nthreads() == 1`, runs a plain loop with one cache. `:auto`
with more than one thread runs OhMyThreads' `@tasks` with a `DynamicScheduler` and a per-task
`@local` cache — **verified bitwise identical to the serial loop** on this machine at `-t 4`
with OhMyThreads 0.8.6 (Level 2, 2026-09-09; TH1-TH3 repeat the check here). No reduction
crosses bins in this phase (every bin writes its own column of a preallocated array), so the
bitwise identity is a property of the design, not of the scheduler.

Spec D17.
"""
function foreach_bin!(kernel!, nbins::Integer, cache_factory; scheduler::Symbol=:auto)
    scheduler in (:auto, :serial) || throw(ArgumentError(
        "foreach_bin!: scheduler must be :auto or :serial; got :$scheduler"))
    if scheduler === :serial || Threads.nthreads() == 1
        cache = cache_factory()
        for j in 1:nbins
            kernel!(j, cache)
        end
    else
        @tasks for j in 1:nbins
            @set scheduler = DynamicScheduler()
            @local cache = cache_factory()
            kernel!(j, cache)
        end
    end
    return nothing
end

"""
    foreach_window!(kernel!, nwindows::Integer; scheduler::Symbol = :auto)

Calls `kernel!(j)` once for every `j` in `1:nwindows`, side by side where there are threads, and
returns `nothing`. The loop of `slice_scatter` (Step O.6): every window is a problem of its own,
and one bin gives `foreach_bin!` nothing to share out. **With `foreach_bin!`, one of the two
functions in the package that mention threads** (`conventions.md` 6.2); no cache is handed over, a
window builds its own problem.

`scheduler` is `:auto` (a plain loop where Julia has one thread, tasks otherwise), `:serial` (the
plain loop, in order) or `:tasks` (tasks, on one thread too: the fast suite runs on one thread and
reaches the parallel code this way). Another name throws an `ArgumentError`. With tasks there is
one task per window, taken up as threads get free (`DynamicScheduler(; chunking = false)`), since
windows take unequal times.

**Errors.** The loop stops at the first window that fails, as a plain loop does, and its exception
is the one thrown. With tasks every task catches what its window throws and stores it at the
window's index; a window above the lowest index that has failed so far is not started, one below
it still runs, and when every task is done the exception of the lowest failed window is thrown as
it is, not wrapped in a `TaskFailedException` or a `CompositeException`. The lowest failed index is
one `Threads.Atomic{Int}`, written with `atomic_min!`: it is no reduction, and no number depends on
it. An `InterruptException`, in a window or in the call that waits, starts no further window and is
passed on.
"""
function foreach_window!(kernel!, nwindows::Integer; scheduler::Symbol=:auto)
    scheduler in (:auto, :serial, :tasks) || throw(ArgumentError(
        "foreach_window!: scheduler must be :auto, :serial or :tasks; got :$scheduler"))
    if scheduler === :serial || (scheduler === :auto && Threads.nthreads() == 1)
        for j in 1:nwindows
            kernel!(j)
        end
        return nothing
    end
    failure = Vector{Any}(nothing, nwindows)       # the exception of window j, written by its own task only
    lowest = Threads.Atomic{Int}(typemax(Int))
    interrupted = Threads.Atomic{Bool}(false)
    try
        tforeach(1:nwindows; scheduler=DynamicScheduler(; chunking=false)) do j
            (interrupted[] || j > lowest[]) && return
            try
                kernel!(j)
            catch e
                failure[j] = e
                if e isa InterruptException
                    interrupted[] = true
                else
                    Threads.atomic_min!(lowest, j)
                end
            end
            return
        end
    catch e
        e isa InterruptException && (interrupted[] = true)
        rethrow()
    end
    for e in failure
        e isa InterruptException && throw(e)
    end
    for e in failure
        e === nothing || throw(e)
    end
    return nothing
end

"""
    pin_blas_threads(n::Integer = 1) -> Int

Sets BLAS to `n` threads and returns the count it had before. TRUST threads over time bins
itself (`foreach_bin!`); BLAS on many threads oversubscribes the machine against that, and
`conventions.md` 6.6 asks for BLAS on one thread "in the driver" — `measure` has no driver of
its own in this phase and never calls this implicitly, so call it yourself before a large
`measure` (TH3 calls it before comparing threaded and serial results, since a multithreaded
BLAS `mul!` may reassociate).
"""
function pin_blas_threads(n::Integer=1)
    previous = get_num_threads()
    set_num_threads(n)
    return previous
end

"""
    _kernel_effects(expt::Experiment) -> Tuple

The leading run of `expt.effects` with `_chain_order == 1` (a prefix, since the tuple is
sorted): the in-kernel effects, extracted once per streak, not per bin.
"""
function _kernel_effects(expt::Experiment)
    effects = expt.effects
    n = 0
    for e in effects
        _chain_order(e) == 1 || break
        n += 1
    end
    return effects[1:n]
end

"""
    _accumulate_volume!(col, p, values, j, g, probe, collection, lambda, effects, first_order, gain)

Adds to `col` the spectrum of the plasma `p`, averaged over the scattering volume: the one place the spatial sum is
made, outside every in-kernel effect's samples. `values[:, j]` holds the spreads at `p`'s bin or node. With
`g === nothing` it is one call of `_accumulate!` with weight one. With a `VolumeGradient` it is one call per sample,
each at `p` with every spread leaf offset, weighted `1/g.samples` (Phase 4.Q; `VolumeGradient` states the formulas).
"""
function _accumulate_volume!(col, p, values, j, ::Nothing, probe, collection, lambda, effects::Tuple, first_order,
                             gain::Symbol)
    return _accumulate!(col, p, probe, collection, lambda, effects, one(eltype(col)), first_order, gain)
end

function _accumulate_volume!(col, p, values, j, g::VolumeGradient, probe, collection, lambda, effects::Tuple,
                             first_order, gain::Symbol)
    w = one(eltype(col)) / g.samples
    for q in 1:g.samples
        s = -1 + (2q - 1) / g.samples
        pq = _spread_plasma(p, values, j, s, g.refs, g.rows, g.relative, g.floors)
        _accumulate!(col, pq, probe, collection, lambda, effects, w, first_order, gain)
    end
    return col
end

# `p` with every spread leaf at its value at the coordinate `s`. By recursion over the four tuples, as _accumulate!
# walks the effects, so that nothing allocates. `ref` is the leaf's own, never the spread row's.
_spread_plasma(p, values, j, s, ::Tuple{}, ::Tuple{}, ::Tuple{}, ::Tuple{}) = p
function _spread_plasma(p, values, j, s, refs::Tuple, rows::Tuple, relative::Tuple, floors::Tuple)
    ref = first(refs)
    x = _leaf_value(p, ref)
    d = values[first(rows), j]
    xq = first(relative) ? x * (1 + d * s) : _absolute_sample(x, d, s, first(floors))
    return _spread_plasma(_with_leaf(p, ref, xq), values, j, s, Base.tail(refs), Base.tail(rows),
        Base.tail(relative), Base.tail(floors))
end

# An absolute spread's sample at s: x + d s, or, where that range reaches below the floor ε (-Inf for no floor), the
# samples respaced over [min(x, ε), x + |d|] (`VolumeGradient` states the rule). The test is written so that a NaN
# takes the first branch.
function _absolute_sample(x, d, s, ε)
    x - abs(d) < ε || return x + d * s
    lo = x < ε ? x : oftype(x, ε)
    hi = x + abs(d)
    return lo + (hi - lo) * (1 + (d < 0 ? -s : s)) / 2
end

"""
    _bin_kernel!(P::AbstractMatrix, expt::Experiment, j::Integer, cache::BinCache)

The per-bin kernel: materializes `plasma(expt.trace, j)`, zeroes and accumulates into
`cache.column` over the volume's samples (`_accumulate_volume!`) and, at each, the in-kernel effects' samples, then
writes the column into `P[:, j]`.
Allocation-free in the value pass and the dual pass alike (XP13).

Spec D16.
"""
function _bin_kernel!(P::AbstractMatrix, expt::Experiment, j::Integer, cache::BinCache)
    p = plasma(expt.trace, j)
    col = cache.column
    fill!(col, zero(eltype(col)))
    _accumulate_volume!(col, p, expt.trace.values, j, expt.volume_gradient, expt.probe, expt.collection, expt.lambda,
        _kernel_effects(expt), _prefactor_flag(expt.prefactor), expt.gain)
    @inbounds for l in eachindex(col)
        P[l, j] = col[l]
    end
    return P
end

# Phase 4.H spec D6 (OQ-57): every method takes the experiment's gain and passes it on, to the next
# effect's fold and to every _spectrum_at call. Its default, :none, is there only so that a direct call
# written before Phase 4.H (PI3's) keeps today's model; no call in src/ leaves it out.
function _accumulate!(col, p, probe, collection, lambda, ::Tuple{}, w, first_order,
                      gain::Symbol=:none)
    c = _bin_constants(p, probe, collection)   # Phase O, Step O.2: of this sample's plasma, probe and collection
    @inbounds for l in eachindex(lambda)
        col[l] += w * _spectrum_at(c, p, probe, collection, lambda[l], first_order, gain)
    end
    return col
end

function _accumulate!(col, p, probe, collection, lambda, effects::Tuple, w, first_order,
                      gain::Symbol=:none)
    e = first(effects)
    rest = Base.tail(effects)
    for (wq, pq, probeq, collectionq, lambdaq) in samples(e, p, probe, collection, lambda)
        _accumulate!(col, pq, probeq, collectionq, lambdaq, rest, w * wq, first_order, gain)
    end
    return col
end

# Phase 4.F spec D11: PixelIntegration, always the last in-kernel effect (_kernel_rank), folded
# here directly rather than through samples' lazy axes, which the dual pass would allocate once the
# fold is four effects deep (14 400 B a bin with every kernel-stage effect bound; Level 2,
# 2026-09-30). N = 1 is today's fold exactly. The samples, their weight and their order are
# samples(::PixelIntegration)'s own.
function _accumulate!(col, p, probe, collection, lambda, effects::Tuple{PixelIntegration}, w,
                      first_order, gain::Symbol=:none)
    N = effects[1].subsamples
    N == 1 && return _accumulate!(col, p, probe, collection, lambda, (), w, first_order, gain)
    wq = w * (1.0 / N)
    bc = _bin_constants(p, probe, collection)   # Phase O, Step O.2: once, before the sub-sample loops
    @inbounds for i in 1:N
        c = (i - (N + 1) / 2) / N
        for l in eachindex(lambda)
            col[l] += wq * _spectrum_at(bc, p, probe, collection, _subsample_lambda(lambda, l, c), first_order,
                gain)
        end
    end
    return col
end

# Phase 4.P: one window's column, the mean of its nodes' spectra; a held window is one evaluation.
function _window_kernel!(P::AbstractMatrix, expt::Experiment, b::TimeBinIntegration, k::Integer, cache::BinCache, node)
    col = cache.column
    fill!(col, zero(eltype(col)))
    Nm = b.held[k] ? 1 : b.substeps
    for m in 1:Nm
        _node_values!(node.values, expt.trace.values, b, m, k)
        _accumulate_volume!(col, plasma(node, 1), node.values, 1, expt.volume_gradient, expt.probe, expt.collection,
            expt.lambda, _kernel_effects(expt), _prefactor_flag(expt.prefactor), expt.gain)
    end
    @inbounds for l in eachindex(col)
        P[l, k] = Nm == 1 ? col[l] : col[l] / Nm
    end
    return P
end

function _integrated_streak!(P::AbstractMatrix, expt::Experiment, b::TimeBinIntegration, scheduler::Symbol)
    FT = eltype(P)
    cache_factory = () -> (_make_cache(FT, length(expt.lambda)), _node_trace(expt.trace))
    foreach_bin!(nbins(expt.trace), cache_factory; scheduler=scheduler) do k, cache
        _window_kernel!(P, expt, b, k, cache[1], cache[2])
    end
    return P
end

"""
    ideal_streak!(P::AbstractMatrix, expt::Experiment; scheduler::Symbol = :auto) -> P

Fills `P` (`N_λ x N_t`, wavelength first so a column is a contiguous view, Pitfall 15) with the
ideal (pre-instrument) streak, one column per bin via `foreach_bin!`. With `expt.integration` set, column `k` is the mean
of the ideal spectra at window `k`'s sub-nodes (Phase 4.P).

Spec D16.
"""
function ideal_streak!(P::AbstractMatrix, expt::Experiment; scheduler::Symbol=:auto)
    nl, nt_ = length(expt.lambda), length(expt.t)
    size(P) == (nl, nt_) || throw(ArgumentError(
        "ideal_streak!: P is $(size(P)) but the experiment's axes are $nl x $nt_"))
    FT = eltype(P)
    expt.integration === nothing || return _integrated_streak!(P, expt, expt.integration, scheduler)
    cache_factory = () -> _make_cache(FT, nl)
    foreach_bin!(nbins(expt.trace), cache_factory; scheduler=scheduler) do j, cache
        _bin_kernel!(P, expt, j, cache)
    end
    return P
end

"""
    ideal_streak(expt::Experiment; scheduler::Symbol = :auto) -> Matrix

Allocates `Matrix{_streak_eltype(expt)}(undef, N_λ, N_t)` and calls `ideal_streak!`.

Spec D16.
"""
function ideal_streak(expt::Experiment; scheduler::Symbol=:auto)
    FT = _streak_eltype(expt)
    P = Matrix{FT}(undef, length(expt.lambda), length(expt.t))
    return ideal_streak!(P, expt; scheduler=scheduler)
end

_needs_destination(::AbstractInstrumentEffect) = false
_needs_destination(::SpectralIRF) = true
_needs_destination(::TemporalIRF) = true

apply!(dest, src, ::SpectralIRF, op) = mul!(dest, op, src)
apply!(dest, src, ::TemporalIRF, op) = mul!(dest, src, transpose(op))
function apply!(dest, src, e::Sensitivity{FT,Nothing,Nothing}, op) where {FT}
    dest === src || copyto!(dest, src)
    dest .*= e.scale
    return dest
end
function apply!(dest, src, e::Sensitivity, op)
    dest === src || copyto!(dest, src)
    dest .*= e.scale .* op
    return dest
end
# Phase 4.I spec D16: a per-bin scale multiplies column j by scale[j] (and by the response curve),
# each element the scalar method's product with scale[j] in place of the scalar.
function apply!(dest, src, e::Sensitivity{FT,Nothing,Nothing,Vector{FT}}, op) where {FT<:Real}
    dest === src || copyto!(dest, src)
    dest .*= transpose(e.scale)
    return dest
end
function apply!(dest, src, e::Sensitivity{FT,L,R,Vector{FT}}, op) where {FT<:Real,L,R}
    dest === src || copyto!(dest, src)
    dest .*= transpose(e.scale) .* op
    return dest
end
function apply!(dest, src, e::ConstantBackground, op)
    dest === src || copyto!(dest, src)
    dest .+= e.level
    return dest
end
function apply!(dest, src, e::PolynomialBackground, op)
    dest === src || copyto!(dest, src)
    dest .+= op
    return dest
end
function apply!(dest, src, e::RationalBackground, op)
    dest === src || copyto!(dest, src)
    dest .+= op
    return dest
end
function apply!(dest, src, e::ImageBackground, op)
    size(e.image) == size(src) || throw(ArgumentError(
        "ImageBackground: background image is $(size(e.image)) but the streak is $(size(src))"))
    dest === src || copyto!(dest, src)
    dest .+= e.scale .* e.image
    return dest
end

"""
    _measure_keep(expt, scheduler, keep_ideal, keep_smeared) -> (M, P, Q)

The loop of `measure`, which hands back with the measured streak `M` copies of two streaks it passes through (Phase O,
Step O.3): `P`, the ideal streak, when `keep_ideal`, and `Q = K_λ P K_tᵀ`, the streak just before the first effect of
chain order above 3 (the end of the loop where there is none), when `keep_smeared`: the array `_apply_irfs_value` computes,
by the same `apply!` calls in the same order. A copy not asked for is a `0 x 0` matrix of `M`'s own element type. `P` is
copied before the loop, since the loop uses it as its work array. `M` is what `measure` has always returned.
"""
function _measure_keep(expt::Experiment, scheduler::Symbol, keep_ideal::Bool, keep_smeared::Bool)
    P = ideal_streak(expt; scheduler=scheduler)
    FT = eltype(P)
    ideal = keep_ideal ? copy(P) : Matrix{FT}(undef, 0, 0)
    smeared = Matrix{FT}(undef, 0, 0)
    smeared_taken = !keep_smeared
    spare = similar(P)
    cur, buf = P, spare
    for i in eachindex(expt.effects)
        e = expt.effects[i]
        co = _chain_order(e)
        co == 1 && continue
        if !smeared_taken && co > 3
            smeared = copy(cur)
            smeared_taken = true
        end
        op = expt.operators[i]
        if _needs_destination(e)
            apply!(buf, cur, e, op)
            cur, buf = buf, cur
        else
            apply!(cur, cur, e, op)
        end
    end
    smeared_taken || (smeared = copy(cur))
    return cur, ideal, smeared
end

"""
    measure(expt::Experiment; scheduler::Symbol = :auto) -> Matrix

The measured streak: `ideal_streak(expt)` walked through the detector effects (`_chain_order >
1`) in canonical order via `apply!`, swapping between two buffers only where `SpectralIRF`/
`TemporalIRF` need a separate destination (`_needs_destination`). Does not touch BLAS (spec
D17's `pin_blas_threads` is the caller's job, from Step 2.3). It is `_measure_keep`'s loop keeping nothing.

Spec D16.
"""
function measure(expt::Experiment; scheduler::Symbol=:auto)
    return first(_measure_keep(expt, scheduler, false, false))
end
