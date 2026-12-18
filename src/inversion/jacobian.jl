# The block-structured Jacobian: FitJacobian's storage, the per-bin forward-mode dual pass, the
# chain globals' closed forms, jvp!/jtvp!/gradient!, and the rule that J is never formed densely
# outside a test. Step 3.2b, chunk 6 of Phase 3. Spec D17-D21.
#
# The chain, exactly as measure.jl's apply! implements it (D17): M = B + g .* (K_lambda * P *
# transpose(K_t)), P the ideal (pre-instrument) streak. A per-bin entry (variable v, bin j)
# therefore has dM[:,n]/dtheta_(v,j) = g .* (K_lambda * dP[:,j]/dtheta_(v,j)) * K_t[n,j]: the
# ideal streak's Jacobian is block-diagonal in the bins, but the temporal IRF spreads block j
# over every measured column n with K_t[n,j] non-negligible, so J^T J is block-BANDED, not
# block-diagonal (Pitfall 5).

import ForwardDiff
using LinearAlgebra: mul!, dot

"""
    JACOBIAN_CHUNK

The ForwardDiff chunk width used for every per-bin dual pass: `8` (under a `TimeBinIntegration`, the window pass
takes three times as many derivatives at once, `3 * JACOBIAN_CHUNK`; Phase O, Step O.7). One constant for the whole
problem (not per bin), because the dual type `Dual{Tag,FT,C}` is part of every cache's type and
of every method the per-bin kernel specializes on -- a per-bin `C` would force a fresh
specialization (and hence a recompile of the kernel) per distinct block width. Eight was chosen
against `SuperGaussian`'s per-chunk construction cost (Phase 1.SG); D43 item 1 measures the
Jacobian's cost at `C = 4, 8, 12` and reports whether 8 is the right constant.

Spec D18.
"""
const JACOBIAN_CHUNK = 8

struct _JacobianTag end

"""
    FitJacobian{FT<:Real}

The assembled Jacobian's storage, block by block (D17): never a dense `N_pixels x N_theta`
matrix outside a test.

- `blocks[j]` is `N_lambda x p_j`: `dP[:,j] / d(bin-j entries)`, `p_j = length(bin_entries[j])`.
- `kernel_globals` is `N_lambda x N_t x n_kernel_global`: `dP / d(kernel global)`, one whole
  `N_lambda x N_t` slice per scalar fitted variable that affects `P` (bound to a plasma leaf, or
  to an in-kernel effect's parameter -- `KSmearing`, `WavelengthCalibration`;
  the scalar may reach that target directly or through one or more dependents).
- `chain_globals[c]` is one `N_lambda x N_t` matrix per scalar fitted variable bound to a
  chain-stage effect parameter (`SpectralIRF`/`TemporalIRF`'s `sigma`, `Sensitivity`'s `scale`,
  or a background coefficient): `dM / d(chain global)`, already the closed form times the
  logit's `dx/dy` (D3), so every entry of `chain_globals` is already in theta-space.
- `kernel_global_idx[k]` / `chain_global_idx[c]` are the theta index each column of
  `kernel_globals`/`chain_globals` belongs to -- not in D17's own struct sketch (which, like
  D15's `FitProblem` box before it, omitted a field `jvp!`/`jtvp!` need); added here for the same
  reason D15's `pixel_index` was, and flagged in the chunk 6 report.
- `chain_blocks[j]` is `N_lambda x q_j` (Phase 4.I spec D19): `dM[:, j] / d(bin-j entries of a
  per-bin chain variable)`, a fitted time-varying variable bound to `Sensitivity`'s scale, already
  in theta-space; `chain_block_idx[j]` its theta indices. A per-bin amplitude `a_j` moves column `j`
  alone, so its block is `curve0 .* Q[:, j] .* dx/dy .* factor`, zero elsewhere. **Both are empty
  vectors (length 0) when no such variable is bound in this channel**, every Jacobian before Phase
  4.I, so the products' loops over them do nothing.
- `response` is `g = scale .* response_curve` (or `scale` alone with no curve; `1` with no
  `Sensitivity` at all), length `N_lambda`; with a per-bin `Sensitivity.scale` (Phase 4.I spec D19)
  it is the `N_lambda x N_t` matrix `response_curve .* transpose(scale)`, one column per bin, and
  every product applies it by the same broadcast.
- `Klambda`/`Kt` are the value-only convolution matrices `K_lambda`/`K_t` (`nothing` when that
  IRF is absent, checked once per product rather than once per element, D17).

A variable may be both a kernel global and a chain global (D11); its column is then the sum the
two lists separately contribute in `jvp!`/`jtvp!` (JT8) -- no special-casing is written for it,
which is deliberate (Pitfall 7).

`reg_rows`/`reg_cols`/`reg_coeffs` are the regularizer's own closed-form Jacobian entries (Step
3.3, D25), as parallel sparse-triple vectors: `∂rho_row/∂theta_col = coeff`, `row` already in the
combined `npixels + reg.nrows` numbering (`row` is `problem.npixels` less than the row's own
index into `r_full`, i.e. `jvp!`/`jtvp!` add `problem.npixels` when indexing `out`/`w`). Empty
when `problem.regularizer === nothing`. Not part of D17's original sketch (written before the
regularizer existed); added here the same way `kernel_global_idx`/`chain_global_idx` were,
flagged in the chunk 7 report.

`previous_blocks[k]` and `next_blocks[k]` (Phase 4.P) are `dP[:, k]/d(bin k-1's entries)` and `dP[:, k]/d(bin k+1's entries)`
under a `TimeBinIntegration`, whose window `k` interpolates between its neighbours' values; `N_lambda x 0` where that bin does
not reach the window (the ends, a gap). **Both are empty vectors without an integration**, and the thirteen-argument
constructor is that form. `blocks[k]` is then window `k`'s derivative with respect to its own bin's entries.

Spec D17, D25.
"""
struct FitJacobian{FT<:Real}
    blocks::Vector{Matrix{FT}}
    kernel_globals::Array{FT,3}
    chain_globals::Vector{Matrix{FT}}
    kernel_global_idx::Vector{Int}
    chain_global_idx::Vector{Int}
    chain_blocks::Vector{Matrix{FT}}
    chain_block_idx::Vector{Vector{Int}}
    response::Union{Vector{FT},Matrix{FT}}
    Klambda::Union{Nothing,Matrix{FT}}
    Kt::Union{Nothing,Matrix{FT}}
    reg_rows::Vector{Int}
    reg_cols::Vector{Int}
    reg_coeffs::Vector{FT}
    previous_blocks::Vector{Matrix{FT}}
    next_blocks::Vector{Matrix{FT}}
end

# The form without a TimeBinIntegration: no neighbour blocks (Phase 4.P).
FitJacobian{FT}(blocks, kernel_globals, chain_globals, kernel_global_idx, chain_global_idx, chain_blocks,
    chain_block_idx, response, Klambda, Kt, reg_rows, reg_cols, reg_coeffs) where {FT<:Real} =
    FitJacobian{FT}(blocks, kernel_globals, chain_globals, kernel_global_idx, chain_global_idx, chain_blocks,
        chain_block_idx, response, Klambda, Kt, reg_rows, reg_cols, reg_coeffs, Matrix{FT}[], Matrix{FT}[])

# ------------------------------------------------------------------------------------------
# D18: the per-bin dual pass -- seeding, chunking, splitting
# ------------------------------------------------------------------------------------------

"""
    _seed_dual(::Type{Dual{Tg,FTv,C}}, value, pos::Int, lo::Int) -> Dual{Tg,FTv,C}

`value` as a dual of the given type: a one-hot partial at local chunk position `pos - lo` when
`pos` falls in this sweep's window `(lo, lo+C]`, all-zero partials otherwise. `pos` is the
entry's position in the bin's combined seed order (bin-local entries first, D18); `lo = sweep *
C`. Building a fresh `Partials` tuple every call (rather than mutating one) is what avoids a
stale partial surviving from a previous sweep or a previous bin (Pitfall 6).
"""
@inline function _seed_dual(::Type{ForwardDiff.Dual{Tg,FTv,C}}, value, pos::Int, lo::Int) where {Tg,FTv,C}
    v = FTv(value)
    if lo < pos <= lo + C
        k = pos - lo
        return ForwardDiff.Dual{Tg}(v, ForwardDiff.Partials(ntuple(m -> FTv(m == k), Val(C))))
    else
        return ForwardDiff.Dual{Tg}(v, ForwardDiff.Partials(ntuple(_ -> zero(FTv), Val(C))))
    end
end

# Allocation-free rebuild of the in-kernel effects' bound scalar parameters (D18's "do not seed
# chain globals here": only KSmearing/WavelengthCalibration ever appear here,
# since a chain-stage effect's parameter never enters P). Written by hand, not via parameters.jl's
# `_rebuild_effect`, which allocates a temporary Vector per field (fine in `unflatten`, not fine
# here: JT11 and JT16 require this per-bin pass to allocate zero bytes once warmed).
#
# Each kernel-stage effect carries a Tuple of its own Bindings (D11(b), Step 4.A.1b), built once
# per `jacobian` call by `_collect_kernel_bindings` -- empty for an unbound effect, one entry per
# bound scalar parameter, more than one when an effect has more than one fittable parameter
# (WavelengthCalibration is the first: `offset` and `dispersion_scale` may each be bound to a
# different variable, which is why a single `Union{Nothing,Binding}` slot, Phase 3's form, is not
# enough -- it can hold only one). `_bound_value` walks that tuple by recursion, returning the
# bound value for `field` or `fallback` if no binding in `bs` names it; BOTH arms `convert`
# (`conventions.md` 5.14): `fallback` is a plain `Float64` off the value-pass effect while `vals`
# is the dual vector, and an unconverted branch infers `Union{Float64,Dual}` and boxes on every
# call even though, with every field bound, that arm is never taken at runtime (JT16's discovery).
_bound_value(::Tuple{}, field::Symbol, fallback, vals::AbstractVector{T}) where {T} =
    convert(T, fallback)
function _bound_value(bs::Tuple, field::Symbol, fallback, vals::AbstractVector{T}) where {T}
    b = first(bs)
    return b.field === field ? convert(T, vals[b.slot] * b.factor) :
           _bound_value(Base.tail(bs), field, fallback, vals)
end

# The two-method split on the second argument (`::Tuple{}` vs `bs::Tuple`), with an untyped first
# argument, is deliberate: a `_rebuild_kernel_effect(e::KSmearing, ::Tuple{}, vals)` method would
# be ambiguous against the generic `Tuple` one below. The old `::Nothing` and `::Binding` methods
# (Phase 3's one-binding-per-effect form) are deleted.
_rebuild_kernel_effect(e, ::Tuple{}, vals) = e
_rebuild_kernel_effect(e, bs::Tuple, vals) = _rebuild_bound_effect(e, bs, vals)

_rebuild_bound_effect(e::KSmearing, bs::Tuple, vals) =
    reconstruct(e, (half_angle=_bound_value(bs, :half_angle, e.half_angle, vals),))
_rebuild_bound_effect(e::WavelengthCalibration, bs::Tuple, vals) =
    reconstruct(e, (offset=_bound_value(bs, :offset, e.offset, vals),
                    dispersion_scale=_bound_value(bs, :dispersion_scale, e.dispersion_scale, vals)))

"""
    _collect_kernel_bindings(pspec, expt, nkernel_eff; channel = 1) -> Tuple

One inner `Tuple` of `Binding`s per kernel-stage effect (`expt.effects[1:nkernel_eff]`, the same
front block `_kernel_effects` returns), empty for an unbound effect, bindings in `pspec.bindings`
order (D11(b), amended 2026-09-23). Factored out of `jacobian` so that JT16 exercises the exact
code `jacobian` itself calls, not a copy of it.

**`channel` (Step 4.A.3a, D33, Pitfall 24) keeps only `:effect` bindings of this channel**: a
variable bound only into another channel is not collected here, so it never seeds a dual and
never appears in this channel's Jacobian.
"""
function _collect_kernel_bindings(pspec::ParameterSpec, expt::Experiment, nkernel_eff::Int; channel::Int=1)
    per_effect = [Binding[] for _ in 1:nkernel_eff]
    for b in pspec.bindings
        if b.kind === :effect && b.channel == channel && 1 <= b.effect <= nkernel_eff && _chain_order(expt.effects[b.effect]) == 1
            push!(per_effect[b.effect], b)
        end
    end
    return Tuple(Tuple(bs) for bs in per_effect)
end

_rebuild_kernel_tuple(::Tuple{}, ::Tuple{}, vals) = ()
function _rebuild_kernel_tuple(effects::Tuple, bindings::Tuple, vals)
    e = first(effects)
    b = first(bindings)
    return (_rebuild_kernel_effect(e, b, vals),
        _rebuild_kernel_tuple(Base.tail(effects), Base.tail(bindings), vals)...)
end

# Bin j's slot values as duals, seeded on the bin's own entries (positions 1:p_j) and the kernel globals
# (p_j .+ 1:G) for the sweep starting at lo, with the dependents evaluated. Shared by _jacobian_bin! and, under
# a TimeBinIntegration, _row_jacobian (Phase 4.P).
function _seed_bin_values!(vals::Vector{T}, j::Int, lo::Int, pspec::ParameterSpec, nvar::Int,
    kernel_global_of_var::Vector{Int}, theta::AbstractVector) where {T<:ForwardDiff.Dual}
    bj = pspec.bin_entries[j]
    bs = pspec.bin_slots[j]
    p_j = length(bj)
    @inbounds for i in 1:nvar
        v = pspec.variables[i]
        if !v.vary
            vals[i] = convert(T, _frozen_value(v, j, pspec.intervals))
        elseif !v.time_varying
            gk = kernel_global_of_var[i]
            if gk == 0
                vals[i] = _from_unconstrained(convert(T, theta[pspec.offsets[i]]), v.lower, v.upper)
            else
                y = _seed_dual(T, theta[pspec.offsets[i]], p_j + gk, lo)
                vals[i] = _from_unconstrained(y, v.lower, v.upper)
            end
        else
            vals[i] = T(NaN)
        end
    end
    @inbounds for k in 1:p_j
        idx = bj[k]
        slot = bs[k]
        v = pspec.variables[slot]
        y = _seed_dual(T, theta[idx], k, lo)
        vals[slot] = _from_unconstrained(y, v.lower, v.upper)
    end
    tj = convert(T, pspec.axis_boundary[j])
    _eval_dependents!(vals, pspec.dependents, tj, nvar + 1)
    return vals
end

"""
    _jacobian_bin!(block, kernel_globals, j, work_trace, vals, col_cache, pspec, nvar, G,
                   kernel_global_idx, kernel_global_of_var, kernel_effects0, kernel_bindings,
                   probe0, collection0, lambda0, prefactor_flag, theta, gain = :none,
                   volume_gradient = nothing)

One bin's dual pass (D18): for each sweep, seed the bin's own entries and every kernel global
into `vals` (through the logit, so the dual arithmetic carries `dx/dy` for free -- D3's
`_dx_dy` is needed only for the chain globals, computed separately), evaluate the dependents,
write the leaf rows for bin `j` into `work_trace`, rebuild the in-kernel effects that are bound,
run the kernel, and split the result's partials into `block` and `kernel_globals[:, j, :]`.

`volume_gradient` is the experiment's (Phase 4.Q), passed on to `_accumulate_volume!` with
`work_trace`'s column `j`: a spread bound to a variable is a leaf row, seeded as any other.

Written as its own named function (not a closure inside `foreach_bin!`'s do-block) so that the
`@allocated` measurement of JT11 is behind a genuine function barrier consuming only what the
loop needs, per `conventions.md` 5.2 and D43's "the function barrier cuts both ways" box.

`gain` is the experiment's (Phase 4.H spec D6), passed by `jacobian` beside `prefactor_flag` and on
to `_accumulate!`; it is last, with the default `:none`, so that the harnesses written before Phase
4.H (JT11, JT16, the joint fit's, PI6's, TK9's) still call this unchanged with today's model.

Spec D18.
"""
function _jacobian_bin!(block::AbstractMatrix{FT}, kernel_globals::AbstractArray{FT,3}, j::Int,
    work_trace, vals::Vector{DFT}, col_cache, pspec::ParameterSpec, nvar::Int, G::Int,
    kernel_global_idx::Vector{Int}, kernel_global_of_var::Vector{Int}, kernel_effects0::Tuple,
    kernel_bindings::Tuple, probe0, collection0, lambda0, prefactor_flag::Bool,
    theta::AbstractVector{FT}, gain::Symbol=:none, volume_gradient=nothing) where {FT,DFT<:ForwardDiff.Dual}
    C = ForwardDiff.npartials(DFT)
    bj = pspec.bin_entries[j]
    bs = pspec.bin_slots[j]
    p_j = length(bj)
    n_j = p_j + G
    nsweeps = n_j == 0 ? 0 : cld(n_j, C)
    T = DFT

    for s in 0:(nsweeps-1)
        lo = s * C
        _seed_bin_values!(vals, j, lo, pspec, nvar, kernel_global_of_var, theta)
        for b in pspec.bindings
            b.kind === :leaf || continue
            _slot_defined_at(b.slot, j, pspec.variables, nvar, pspec.intervals) || continue
            work_trace.values[b.row, j] = vals[b.slot] * b.factor
        end

        dual_kernel_effects = _rebuild_kernel_tuple(kernel_effects0, kernel_bindings, vals)

        p = plasma(work_trace, j)
        col = col_cache.column
        fill!(col, zero(eltype(col)))
        _accumulate_volume!(col, p, work_trace.values, j, volume_gradient, probe0, collection0, lambda0,
            dual_kernel_effects, prefactor_flag, gain)

        @inbounds for k in 1:p_j
            pos = k
            (lo < pos <= lo + C) || continue
            kk = pos - lo
            for l in eachindex(col)
                block[l, k] = ForwardDiff.partials(col[l])[kk]
            end
        end
        @inbounds for gk in 1:G
            pos = p_j + gk
            (lo < pos <= lo + C) || continue
            kk = pos - lo
            for l in eachindex(col)
                kernel_globals[l, j, gk] = ForwardDiff.partials(col[l])[kk]
            end
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------------------
# Phase 4.P: the blocks under a TimeBinIntegration, by composition
# ------------------------------------------------------------------------------------------

# R_j = d(bound rows, bound in-kernel slots)/d(bin j's entries, kernel globals), through the transform and the
# dependents, no spectrum; and the slots' values, which no bin changes.
function _row_jacobian(j::Int, leaves::Vector{Binding}, slots::Vector{Int}, vals::Vector{DFT}, pspec::ParameterSpec,
    nvar::Int, G::Int, kernel_global_of_var::Vector{Int}, theta::AbstractVector{FT}) where {FT,DFT<:ForwardDiff.Dual}
    C = ForwardDiff.npartials(DFT)
    n_j = length(pspec.bin_entries[j]) + G
    Nr = length(leaves)
    R = zeros(FT, Nr + length(slots), n_j)
    slot_values = zeros(FT, length(slots))
    for s in 0:(max(1, cld(n_j, C))-1)
        lo = s * C
        _seed_bin_values!(vals, j, lo, pspec, nvar, kernel_global_of_var, theta)
        for c in (lo+1):min(lo + C, n_j)
            for (i, b) in enumerate(leaves)
                _slot_defined_at(b.slot, j, pspec.variables, nvar, pspec.intervals) || continue
                R[i, c] = ForwardDiff.partials(vals[b.slot])[c-lo] * b.factor
            end
            for (i, slot) in enumerate(slots)
                R[Nr+i, c] = ForwardDiff.partials(vals[slot])[c-lo]
            end
        end
        for (i, slot) in enumerate(slots)
            slot_values[i] = ForwardDiff.value(vals[slot])
        end
    end
    return R, slot_values
end

# Window k's A = (1/N) sum_m w_m dS_m/d(rows, slots), one N_lambda x Ns matrix per neighbour (previous, own, next);
# the slots' share, whose weight is 1 at every node, is in the own one.
function _window_jacobian!(A::Array{FT,3}, k::Int, node, vals::Vector{DFT}, col_cache, values::AbstractMatrix{FT},
    b::TimeBinIntegration, leaves::Vector{Binding}, slots::Vector{Int}, slot_values::Vector{FT}, kernel_effects0::Tuple,
    kernel_bindings::Tuple, probe, collection, lambda, prefactor_flag::Bool, gain::Symbol,
    volume_gradient) where {FT,DFT<:ForwardDiff.Dual}
    C = ForwardDiff.npartials(DFT)
    Nr = length(leaves)
    Ns = Nr + length(slots)
    fill!(A, zero(FT))
    Nm = b.held[k] ? 1 : b.substeps
    col = col_cache.column
    for s in 0:(cld(Ns, C)-1)
        lo = s * C
        @inbounds for (i, slot) in enumerate(slots)
            vals[slot] = _seed_dual(DFT, slot_values[i], Nr + i, lo)
        end
        effects = _rebuild_kernel_tuple(kernel_effects0, kernel_bindings, vals)
        for m in 1:Nm
            _node_values!(node.values, values, b, m, k)
            @inbounds for (i, lb) in enumerate(leaves)
                node.values[lb.row, 1] = _seed_dual(DFT, ForwardDiff.value(node.values[lb.row, 1]), i, lo)
            end
            fill!(col, zero(DFT))
            _accumulate_volume!(col, plasma(node, 1), node.values, 1, volume_gradient, probe, collection, lambda, effects,
                prefactor_flag, gain)
            side = b.left[m, k] - k + 2
            f = b.fraction[m, k]
            @inbounds for i in (lo+1):min(lo + C, Ns)
                if i > Nr
                    for l in eachindex(col)
                        A[l, i, 2] += ForwardDiff.partials(col[l])[i-lo]
                    end
                else
                    for l in eachindex(col)
                        A[l, i, side] += (1 - f) * ForwardDiff.partials(col[l])[i-lo]
                    end
                    f == 0.0 && continue
                    for l in eachindex(col)
                        A[l, i, side+1] += f * ForwardDiff.partials(col[l])[i-lo]
                    end
                end
            end
        end
    end
    Nm == 1 || (A ./= Nm)
    return A
end

# dest[:, c] += sum_i A[:, i, side] * R[i, c0 + c], a plain loop: no BLAS inside a task.
function _add_product!(dest::AbstractMatrix, A::Array{FT,3}, side::Int, R::Matrix{FT}, rows, c0::Int) where {FT}
    @inbounds for c in axes(dest, 2), i in rows
        x = R[i, c0+c]
        iszero(x) && continue
        for l in axes(dest, 1)
            dest[l, c] += A[l, i, side] * x
        end
    end
    return dest
end

"""
    _window_leaves(pspec::ParameterSpec) -> Vector{Binding}

The rows of the trace the window pass of a `TimeBinIntegration` differentiates (Phase O, Step O.7): the `:leaf`
bindings, one per row (the first, as `unique!` by row leaves it), **without the rows that nothing fitted can move**.
A row stays where

- its slot is a variable's and the variable is fitted (`vary`), or its slot is a dependent's (slot
  `length(pspec.variables) + k` is dependent `k`) and the dependent reads at least one fitted variable
  (`_dependent_variables`); **or**
- its leaf is a parameter of a shape (a super-Gaussian's exponent) or the charge of an ion, fitted or not.

The rule reads what the deck binds; it never looks at θ or at a value of a derivative, since one that is zero here may
not be zero at the next θ. **Why a held exponent or charge keeps its row**: in two places the package chooses between two
formulas by whether all derivatives of a number are zero (the super-Gaussian looks at its exponent that way, and the
division by an ion's charge at the charge). The two formulas agree to rounding, not to the bit, and without the row the
other rows would change formula. In-kernel parameters (`slots`) are never dropped.
"""
function _window_leaves(pspec::ParameterSpec)
    leaves = Binding[lb for lb in pspec.bindings if lb.kind === :leaf]
    unique!(lb -> lb.row, leaves)
    nvar = length(pspec.variables)
    dep_vars = _dependent_variables(pspec)
    fitted(slot::Int) = slot <= nvar ? pspec.variables[slot].vary :
                        any(i -> pspec.variables[i].vary, dep_vars[slot-nvar])
    filter!(leaves) do lb
        fitted(lb.slot) && return true
        ref = _resolve_leaf(pspec.trace.template, pspec.trace.paths[lb.row])
        return ref.shape || ref.field === :charge
    end
    return leaves
end

function _integrated_blocks!(blocks, kernel_globals::Array{FT,3}, expt::Experiment, b::TimeBinIntegration,
    pspec::ParameterSpec, theta::AbstractVector{FT}, kernel_effects0::Tuple, kernel_bindings::Tuple,
    kernel_global_of_var::Vector{Int}, G::Int, ::Type{RFT}, chunk::Int, scheduler::Symbol) where {FT<:Real,RFT}
    Nt = nbins(expt.trace)
    Nl = length(expt.lambda)
    nvar = length(pspec.variables)
    leaves = _window_leaves(pspec)
    slots = unique!(Int[eb.slot for ebs in kernel_bindings for eb in ebs])
    Nr = length(leaves)
    Ns = Nr + length(slots)

    rvals = Vector{RFT}(undef, pspec.nslots)
    R = Vector{Matrix{FT}}(undef, Nt)
    slot_values = zeros(FT, length(slots))
    for j in 1:Nt
        R[j], slot_values = _row_jacobian(j, leaves, slots, rvals, pspec, nvar, G, kernel_global_of_var, theta)
    end

    width(k, j) = any(m -> b.left[m, k] == j || (b.left[m, k] + 1 == j && b.fraction[m, k] != 0.0), 1:b.substeps) ?
                  length(pspec.bin_entries[j]) : 0
    previous_blocks = [zeros(FT, Nl, k == 1 ? 0 : width(k, k - 1)) for k in 1:Nt]
    next_blocks = [zeros(FT, Nl, k == Nt ? 0 : width(k, k + 1)) for k in 1:Nt]
    foreach(B -> fill!(B, zero(FT)), blocks)
    fill!(kernel_globals, zero(FT))
    Ns == 0 && return previous_blocks, next_blocks

    # three times as wide as a sweep of the plain pass: the window pass's work is dominated by the spectrum, evaluated
    # once for every sweep (Step O.7, D17); the row pass above keeps `RFT`'s width
    DFT = ForwardDiff.Dual{_JacobianTag,FT,min(Ns, 3 * chunk)}
    _run_windows!(blocks, previous_blocks, next_blocks, kernel_globals, expt, b, pspec, kernel_effects0,
        kernel_bindings, leaves, slots, slot_values, R, DFT, scheduler)
    return previous_blocks, next_blocks
end

function _run_windows!(blocks, previous_blocks, next_blocks, kernel_globals::Array{FT,3}, expt, b, pspec,
    kernel_effects0, kernel_bindings, leaves, slots, slot_values, R, ::Type{DFT}, scheduler) where {FT,DFT}
    Nl, Nt, G = size(kernel_globals)
    Nr = length(leaves)
    Ns = Nr + length(slots)
    flag = _prefactor_flag(expt.prefactor)
    cache_factory = () -> (_node_trace(_widen_trace(pspec.trace, DFT)), Vector{DFT}(undef, pspec.nslots),
        _make_cache(DFT, Nl), Array{FT,3}(undef, Nl, Ns, 3))
    foreach_bin!(Nt, cache_factory; scheduler=scheduler) do k, cache
        node, vals, col_cache, A = cache
        _window_jacobian!(A, k, node, vals, col_cache, expt.trace.values, b, leaves, slots, slot_values,
            kernel_effects0, kernel_bindings, expt.probe, expt.collection, expt.lambda, flag, expt.gain,
            expt.volume_gradient)
        _add_product!(blocks[k], A, 2, R[k], 1:Nr, 0)
        size(previous_blocks[k], 2) == 0 || _add_product!(previous_blocks[k], A, 1, R[k-1], 1:Nr, 0)
        size(next_blocks[k], 2) == 0 || _add_product!(next_blocks[k], A, 3, R[k+1], 1:Nr, 0)
        Kg = view(kernel_globals, :, k, :)
        for (side, j) in ((1, k - 1), (2, k), (3, k + 1))
            1 <= j <= Nt || continue
            _add_product!(Kg, A, side, R[j], 1:Nr, length(pspec.bin_entries[j]))
        end
        _add_product!(Kg, A, 2, R[k], (Nr+1):Ns, length(pspec.bin_entries[k]))
    end
    return nothing
end

# ------------------------------------------------------------------------------------------
# D19: the chain globals' closed forms
# ------------------------------------------------------------------------------------------

"""
    _scaled_wavelength(lambda) -> Vector

`s = (lambda .- lam0) ./ dlam`, `lam0 = (first+last)/2`, `dlam = (last-first)/2`: the scaled
wavelength `PolynomialBackground`/`RationalBackground`'s own `_prepare` computes
(`src/instrument/background.jl`), reproduced here rather than exposed there, since only the
final background vector is (D19: "written against the code").
"""
function _scaled_wavelength(lambda::AbstractVector)
    lam0 = (first(lambda) + last(lambda)) / 2
    dlam = (last(lambda) - first(lambda)) / 2
    return (lambda .- lam0) ./ dlam
end

function _rational_denom(e::RationalBackground{P0,Q0}, s::AbstractVector) where {P0,Q0}
    FT = promote_type(eltype(e.denominator), eltype(s))
    denom = Vector{FT}(undef, length(s))
    @inbounds for l in eachindex(s)
        acc = one(FT)
        spow = s[l]
        for k in 1:Q0
            acc += e.denominator[k] * spow
            spow *= s[l]
        end
        denom[l] = acc
    end
    return denom
end

function _rational_numer(e::RationalBackground{P0}, s::AbstractVector) where {P0}
    FT = promote_type(eltype(e.numerator), eltype(s))
    numer = Vector{FT}(undef, length(s))
    @inbounds for l in eachindex(s)
        acc = zero(FT)
        spow = one(FT)
        for k in 1:P0
            acc += e.numerator[k] * spow
            spow *= s[l]
        end
        numer[l] = acc
    end
    return numer
end

# Phase O, Step O.3: the sizes come from the axes (`lambda`, and `nt` the number of time bins) and the number type from theta
# (`FT`), so that a column that reads no streak is built with none held (`Q` is `0 x 0` then). Only `Sensitivity` reads `Q`.
_chain_global_column(::Sensitivity, b::Binding, lambda, nt, ::Type{FT}, Q, curve0) where {FT} = curve0 .* Q

function _chain_global_column(::ConstantBackground, b::Binding, lambda, nt, ::Type{FT}, Q, curve0) where {FT}
    return ones(FT, length(lambda), nt)
end

function _chain_global_column(::PolynomialBackground, b::Binding, lambda, nt, ::Type{FT}, Q, curve0) where {FT}
    s = _scaled_wavelength(lambda)
    colvec = s .^ (b.element - 1)
    return repeat(colvec, outer=(1, nt))
end

function _chain_global_column(e::RationalBackground, b::Binding, lambda, nt, ::Type{FT}, Q, curve0) where {FT}
    s = _scaled_wavelength(lambda)
    denom = _rational_denom(e, s)
    colvec = if b.field === :numerator
        (s .^ (b.element - 1)) ./ denom
    else
        numer = _rational_numer(e, s)
        -(numer .* (s .^ b.element)) ./ (denom .^ 2)
    end
    return repeat(colvec, outer=(1, nt))
end

_chain_global_column(e::ImageBackground, b::Binding, lambda, nt, ::Type{FT}, Q, curve0) where {FT} = e.image

"""
    _chain_global_spectral_sigma(e, lambda, P, Kt, response) -> Matrix

`dM/dsigma_lambda = response .* ((dK_lambda/dsigma) * P * transpose(K_t))` (D19), `dK_lambda /
dsigma` from `ForwardDiff.partials.(_convolution_matrix(GaussianKernel(Dual(sigma,1)), lambda),
1)` -- never hand-derived (`_convolution_matrix` is generic in its element type, XP12).
"""
function _chain_global_spectral_sigma(e::SpectralIRF{<:GaussianKernel}, lambda::AbstractVector,
    P::AbstractMatrix, Kt::Union{Nothing,AbstractMatrix}, response::AbstractVecOrMat)
    sigma0 = e.kernel.sigma
    dsig = ForwardDiff.Dual(sigma0, one(sigma0))
    Kd = _convolution_matrix(GaussianKernel(dsig), lambda)
    dK = ForwardDiff.partials.(Kd, 1)
    inner = dK * P
    KtT = Kt === nothing ? inner : inner * transpose(Kt)
    return response .* KtT
end

"""
    _chain_global_temporal_sigma(e, t, P, Klambda, response) -> Matrix

`dM/dsigma_t = response .* (K_lambda * P * transpose(dK_t/dsigma))` (D19), the temporal
counterpart of `_chain_global_spectral_sigma`.
"""
function _chain_global_temporal_sigma(e::TemporalIRF{<:GaussianKernel}, t::AbstractVector,
    P::AbstractMatrix, Klambda::Union{Nothing,AbstractMatrix}, response::AbstractVecOrMat)
    sigma0 = e.kernel.sigma
    dsig = ForwardDiff.Dual(sigma0, one(sigma0))
    Kd = _convolution_matrix(GaussianKernel(dsig), t)
    dKt = ForwardDiff.partials.(Kd, 1)
    KP = Klambda === nothing ? P : Klambda * P
    return response .* (KP * transpose(dKt))
end

"""
    _jacobian_shared(expt) -> (response, curve0, Klambda, Kt)

The value-only quantities every chain global and `jvp!`/`jtvp!` share, built once per theta from
`expt`'s already-unflattened, already-`_prepare`d effects (never re-derived): `response = g =
scale .* curve` (`curve` the interpolated calibration response, or all-ones with no curve or no
`Sensitivity` at all); `curve0`, the same curve **without** `scale` (Sensitivity's own chain
global needs this, since `M`'s dependence on `scale` is exactly `curve0 .* (K_lambda P K_t^T)`);
`Klambda`/`Kt`, the value convolution matrices or `nothing`. Effects are told apart by
`_chain_order`, never by `isa` on a concrete effect type (`conventions.md` Section 4).
"""
function _jacobian_shared(expt::Experiment, nlambda::Int, ::Type{FT}) where {FT<:Real}
    Klambda = nothing
    Kt = nothing
    curve0 = ones(FT, nlambda)
    scale = one(FT)
    for (i, e) in enumerate(expt.effects)
        co = _chain_order(e)
        if co == 2
            Klambda = expt.operators[i]
        elseif co == 3
            Kt = expt.operators[i]
        elseif co == 4
            scale = _shared_scale(e.scale, FT)
            op = expt.operators[i]
            op === nothing || (curve0 = FT.(op))
        end
    end
    response = _response(scale, curve0)
    return response, curve0, Klambda, Kt
end

# Phase 4.I spec D19: a scalar scale gives today's response vector, bitwise; a per-bin scale the
# N_lambda x N_t matrix whose column j is scale[j] .* curve0, the product apply! forms per element.
_shared_scale(s::Real, ::Type{FT}) where {FT} = FT(s)
_shared_scale(s::AbstractVector, ::Type{FT}) where {FT} = FT.(s)
_response(scale::Real, curve0::AbstractVector) = scale .* curve0
_response(scale::AbstractVector, curve0::AbstractVector) = transpose(scale) .* curve0

"""
    _build_chain_globals(problem, expt, theta, P, Q, response, curve0, ::Type{FT}) -> (chain_globals, chain_global_idx)

One `N_lambda x N_t` matrix per binding of a scalar fitted variable to a chain-stage (2 to 5)
effect parameter (D19), each already multiplied by the logit's `dx/dy` (D3) so it is in
theta-space, matching `blocks`/`kernel_globals`. Only a **directly fitted** variable is
supported (`b.slot <= nvar`): a dependent bound to a chain-stage parameter would need the chain
rule through the dependent's own expression, which is not exercised by any test problem of this
phase (D46) and is refused here rather than silently mishandled -- see the chunk 6 report.

**A frozen variable has no column** (Phase 4.I spec D11): it has no theta entry
(`pspec.offsets` is `0` for it), and through `c43e7d4` a `vary = false` variable bound to a
chain-stage parameter made this function read `theta[0]` and throw a `BoundsError`; it is skipped,
as `jacobian` skips it among the kernel globals. A held variable is a frozen one.
"""
function _build_chain_globals(problem::FitProblem, expt::Experiment, theta::AbstractVector{FT},
    P::AbstractMatrix, Q::AbstractMatrix, response::AbstractVecOrMat, curve0::AbstractVector,
    Klambda, Kt) where {FT<:Real}
    pspec = problem.pspec
    nvar = length(pspec.variables)
    lambda = expt.lambda
    t = expt.t

    chain_globals = Matrix{FT}[]
    chain_global_idx = Int[]

    for b in pspec.bindings
        b.kind === :effect || continue
        b.channel == problem.channel || continue
        e = expt.effects[b.effect]
        co = _chain_order(e)
        co in 2:5 || continue

        b.slot <= nvar || throw(ArgumentError(
            "jacobian: \"$(b.name)\" binds a dependent to a chain-stage instrument parameter " *
            "(effect $(b.effect), field :$(b.field)); this phase's Jacobian supports only a " *
            "directly fitted variable bound to a chain-stage parameter"))

        v = pspec.variables[b.slot]
        v.vary || continue
        v.time_varying && continue      # a per-bin Sensitivity scale: _build_chain_blocks' (Phase 4.I spec D19)
        x = _from_unconstrained(theta[pspec.offsets[b.slot]], v.lower, v.upper)
        chainfactor = _dx_dy(x, v.lower, v.upper)

        col = if co == 2
            _chain_global_spectral_sigma(e, lambda, P, Kt, response)
        elseif co == 3
            _chain_global_temporal_sigma(e, t, P, Klambda, response)
        else
            _chain_global_column(e, b, lambda, length(t), FT, Q, curve0)
        end
        push!(chain_globals, FT.(col .* (chainfactor * b.factor)))
        push!(chain_global_idx, pspec.offsets[b.slot])
    end

    return chain_globals, chain_global_idx
end

"""
    _build_chain_blocks(problem, expt, theta, Q, curve0) -> (chain_blocks, chain_block_idx)

The per-bin chain blocks (Phase 4.I spec D19, [OQ-59](../../dev/open_questions.md#oq-59) item 1):
for every fitted time-varying variable bound in this channel to a per-bin target
(`_per_bin_target`, `Sensitivity`'s scale alone), its entry at bin `j` moves column `j` of the
model alone, by

    dM[:, j]/dy_j = curve0 .* Q[:, j] .* dx/dy(a_j) .* factor,

`Q = K_λ P K_tᵀ` the streak before the sensitivity (the same `Q` the scalar scale's chain global is
built from), `curve0` the response curve without the scale. One `N_lambda x q` matrix per bin,
`q` the number of such bindings, with their theta indices (the variable is on the whole axis, so its
entry at bin `j` is `offsets + j - 1`); two empty vectors when there is none, which is every problem
before Phase 4.I. A held (`vary = false`) per-bin scale has no theta entry and no block.
"""
function _build_chain_blocks(problem::FitProblem, expt::Experiment, theta::AbstractVector{FT},
    Q::AbstractMatrix, curve0::AbstractVector) where {FT<:Real}
    pspec = problem.pspec
    nvar = length(pspec.variables)
    bs = Binding[]
    for b in pspec.bindings
        (b.kind === :effect && b.channel == problem.channel && b.slot <= nvar) || continue
        v = pspec.variables[b.slot]
        (v.vary && v.time_varying && _per_bin_target(expt.effects[b.effect], b.field)) || continue
        push!(bs, b)
    end
    isempty(bs) && return Matrix{FT}[], Vector{Int}[]

    nlambda, nt = length(expt.lambda), length(expt.t)   # Q may be held back (Phase O, Step O.3); the axes say the size
    chain_blocks = Vector{Matrix{FT}}(undef, nt)
    chain_block_idx = Vector{Vector{Int}}(undef, nt)
    for j in 1:nt
        block = Matrix{FT}(undef, nlambda, length(bs))
        idx = Vector{Int}(undef, length(bs))
        for (q, b) in enumerate(bs)
            v = pspec.variables[b.slot]
            k = pspec.offsets[b.slot] + (j - 1)
            x = _from_unconstrained(theta[k], v.lower, v.upper)
            chainfactor = _dx_dy(x, v.lower, v.upper)
            for l in 1:nlambda
                block[l, q] = FT((curve0[l] * Q[l, j]) * (chainfactor * b.factor))
            end
            idx[q] = k
        end
        chain_blocks[j] = block
        chain_block_idx[j] = idx
    end
    return chain_blocks, chain_block_idx
end

"""
    _apply_irfs_value(P, expt) -> Matrix

`K_lambda * P * transpose(K_t)` (whichever of the two IRFs are present), reusing `measure.jl`'s
own `apply!` methods so this is never a second, independently-written implementation of the
convolution step (D19: "the code wins"). Value-only (`expt` is the plain, already-unflattened
experiment); Sensitivity and the backgrounds are deliberately not applied here, since this is
exactly the "pre-sensitivity" streak `Sensitivity.scale`'s own chain global needs. Used by a
`_jacobian` that is handed no model; where the residuals' own `measure` loop has run
at the same θ, `_measure_keep` keeps this same array (Phase O, Step O.3).
"""
function _apply_irfs_value(P::AbstractMatrix, expt::Experiment)
    cur = copy(P)
    buf = similar(P)
    for (i, e) in enumerate(expt.effects)
        _chain_order(e) in (2, 3) || continue
        op = expt.operators[i]
        apply!(buf, cur, e, op)
        cur, buf = buf, cur
    end
    return cur
end

"""
    _chain_reads(problem::FitProblem) -> (reads_ideal::Bool, reads_smeared::Bool)

Which of the forward model's two streaks `jacobian` reads for this channel (Phase O, Step O.3, part A), from the problem's
bindings and the types of its effects, with the conditions `_build_chain_globals` and `_build_chain_blocks` apply: an `:effect`
binding of this channel, whose slot is a variable's (not a dependent's), the variable fitted (`vary`).

| a fitted variable of this channel | reads |
|---|---|
| a scalar on an effect of chain order 2 or 3 (the width of one of the two blurs) | `P`, the ideal streak |
| a scalar on an effect of chain order 4 (the sensitivity) | `Q = K_λ P K_tᵀ`, the streak before the sensitivity |
| a time-varying one on a per-bin target (`_per_bin_target`: the per-bin scale) | `Q` |
| a scalar on an effect of chain order 5 (a background) | neither |
| anything on a plasma leaf or an in-kernel effect | neither |

`reads_ideal` is true for the first row and `reads_smeared` for the second and third. (`Q` is computed from `P`, so a `Jacobian`
that must compute its own model evaluates `ideal_streak` where either is true.)
"""
function _chain_reads(problem::FitProblem)
    pspec = problem.pspec
    expt = problem.experiment
    nvar = length(pspec.variables)
    reads_ideal = false
    reads_smeared = false
    for b in pspec.bindings
        (b.kind === :effect && b.channel == problem.channel && b.slot <= nvar) || continue
        v = pspec.variables[b.slot]
        v.vary || continue
        e = expt.effects[b.effect]
        if v.time_varying
            _per_bin_target(e, b.field) && (reads_smeared = true)
        else
            co = _chain_order(e)
            (co == 2 || co == 3) && (reads_ideal = true)
            co == 4 && (reads_smeared = true)
        end
    end
    return reads_ideal, reads_smeared
end

# The model a `jacobian` with none handed over evaluates for itself: only what `_chain_reads` names, by today's calls
# (`ideal_streak`, then `_apply_irfs_value`); a streak not read is `0 x 0`. Nothing is evaluated where neither is read.
function _computed_model(expt::Experiment, reads_ideal::Bool, reads_smeared::Bool)
    FT = _streak_eltype(expt)
    (reads_ideal || reads_smeared) || return Matrix{FT}(undef, 0, 0), Matrix{FT}(undef, 0, 0)
    P = ideal_streak(expt)
    Q = reads_smeared ? _apply_irfs_value(P, expt) : Matrix{FT}(undef, 0, 0)
    return P, Q
end

# ------------------------------------------------------------------------------------------
# D17/D18/D19 assembled: jacobian
# ------------------------------------------------------------------------------------------

"""
    jacobian(problem::FitProblem, theta::AbstractVector) -> FitJacobian

Assembles the block-structured Jacobian at `theta` (D17-D19): one forward-mode dual pass of the
per-bin kernel per bin per sweep for the per-bin entries and the kernel globals (D18), plus the
chain globals' closed forms (D19). `J` itself is never formed; `jvp!`/`jtvp!` consume
`FitJacobian`'s fields directly.

`chunk` overrides `JACOBIAN_CHUNK` (default); not part of D17-D21's own signature, added so
JT12 can assert the assembled Jacobian agrees with itself across `C = 4, 8, 12` without
redefining the `const` -- Level 3's addition, flagged under rule 11 zero in the chunk 6 report.
Under a `TimeBinIntegration` a sweep of the window pass is **three times as wide** (`3 * chunk`, 24 by default;
Phase O, Step O.7), and leaves out the rows of the trace that nothing fitted can move (`_window_leaves`).

**The forward model** (Phase O, Step O.3): the Jacobian reads it in two forms only, the ideal streak `P` and the streak
before the sensitivity `Q`, and only for some fitted variables (`_chain_reads`); it evaluates what it reads itself, and
nothing where neither is read. The solvers, which have just evaluated the model for the residuals at the same θ, call
`_jacobian` with it (`_full_residuals_model`), and nobody else does.

Spec D17, D18, D19.
"""
function jacobian(problem::FitProblem, theta::AbstractVector{FT};
    chunk::Integer=JACOBIAN_CHUNK) where {FT<:Real}
    return _jacobian(problem, theta, Int(chunk), _NO_MODEL)
end

"""
    _jacobian(problem::FitProblem, theta, chunk::Int, held::_HeldModel) -> FitJacobian

`jacobian`'s body (Phase O, Step O.3), which `jacobian` calls with `_NO_MODEL`. The Jacobian reads the forward model in two
forms only, `P` and `Q` (`_chain_reads` says which, for which fitted variable). With a model given (`held.given`),
**the first thing checked is `isequal(held.theta, theta)`**, and a model evaluated at another θ throws an `ArgumentError`:
a Jacobian built from the model of another point gives no error and a fit that still goes down, only more slowly and to a
slightly wrong place. With none given, only what `_chain_reads` names is evaluated, by today's calls, and where neither streak
is read nothing is. The residuals of the same θ hand their model over (`_full_residuals_model`), so that it is evaluated once.
"""
function _jacobian(problem::FitProblem, theta::AbstractVector{FT}, chunk::Int, held::_HeldModel) where {FT<:Real}
    held.given && !isequal(held.theta, theta) && throw(ArgumentError(
        "jacobian: the forward model handed over was evaluated at another theta"))
    pspec = problem.pspec
    nvar = length(pspec.variables)
    nt = nbins(pspec.trace)
    nlambda = length(problem.experiment.lambda)

    expt = unflatten(problem.experiment, pspec, theta; channel=problem.channel)

    kernel_effects0 = _kernel_effects(expt)
    nkernel_eff = length(kernel_effects0)

    kernel_bindings = _collect_kernel_bindings(pspec, expt, nkernel_eff; channel=problem.channel)

    dep_vars = _dependent_variables(pspec)
    kernel_global_var = Int[]
    for i in 1:nvar
        v = pspec.variables[i]
        (v.vary && !v.time_varying) || continue
        affects_P = false
        for b in pspec.bindings
            # the binding concerns variable i directly, or through the dependent it is bound to
            (b.slot == i || (b.slot > nvar && i in dep_vars[b.slot-nvar])) || continue
            if b.kind === :leaf
                affects_P = true
            elseif b.kind === :effect && b.channel == problem.channel && 1 <= b.effect <= nkernel_eff && _chain_order(expt.effects[b.effect]) == 1
                affects_P = true
            end
        end
        affects_P && push!(kernel_global_var, i)
    end
    G = length(kernel_global_var)
    kernel_global_idx = [pspec.offsets[i] for i in kernel_global_var]
    kernel_global_of_var = zeros(Int, nvar)
    for (gk, i) in enumerate(kernel_global_var)
        kernel_global_of_var[i] = gk
    end

    max_p = nt == 0 ? 0 : maximum(j -> length(pspec.bin_entries[j]), 1:nt)
    C = max(1, min(max_p + G, Int(chunk)))
    DFT = ForwardDiff.Dual{_JacobianTag,FT,C}

    blocks = Vector{Matrix{FT}}(undef, nt)
    for j in 1:nt
        blocks[j] = Matrix{FT}(undef, nlambda, length(pspec.bin_entries[j]))
    end
    kernel_globals = Array{FT,3}(undef, nlambda, nt, G)

    probe0, collection0, lambda0 = expt.probe, expt.collection, expt.lambda
    prefactor_flag = _prefactor_flag(expt.prefactor)
    gain = expt.gain
    volume_gradient = expt.volume_gradient

    previous_blocks, next_blocks = Matrix{FT}[], Matrix{FT}[]
    if expt.integration === nothing
        cache_factory = () -> (_widen_trace(pspec.trace, DFT), Vector{DFT}(undef, pspec.nslots),
            _make_cache(DFT, nlambda))

        foreach_bin!(nt, cache_factory; scheduler=problem.scheduler) do j, cache
            work_trace, vals, col_cache = cache
            _jacobian_bin!(blocks[j], kernel_globals, j, work_trace, vals, col_cache, pspec, nvar, G,
                kernel_global_idx, kernel_global_of_var, kernel_effects0, kernel_bindings,
                probe0, collection0, lambda0, prefactor_flag, theta, gain, volume_gradient)
        end
    else
        previous_blocks, next_blocks = _integrated_blocks!(blocks, kernel_globals, expt, expt.integration, pspec,
            theta, kernel_effects0, kernel_bindings, kernel_global_of_var, G, DFT, Int(chunk), problem.scheduler)
    end

    response, curve0, Klambda, Kt = _jacobian_shared(expt, nlambda, FT)
    P, Q = held.given ? (held.ideal, held.smeared) : _computed_model(expt, _chain_reads(problem)...)
    chain_globals, chain_global_idx = _build_chain_globals(problem, expt, theta, P, Q, response,
        curve0, Klambda, Kt)
    chain_blocks, chain_block_idx = _build_chain_blocks(problem, expt, theta, Q, curve0)

    if problem.regularizer === nothing
        reg_rows, reg_cols, reg_coeffs = Int[], Int[], FT[]
    else
        _, reg_rows, reg_cols, reg_coeffs_f64 = _regularizer_closed_form(problem.regularizer, pspec, theta)
        reg_coeffs = FT.(reg_coeffs_f64)
    end

    return FitJacobian{FT}(blocks, kernel_globals, chain_globals, kernel_global_idx,
        chain_global_idx, chain_blocks, chain_block_idx, response, Klambda, Kt, reg_rows, reg_cols,
        reg_coeffs, previous_blocks, next_blocks)
end

# ------------------------------------------------------------------------------------------
# JointFitJacobian and the joint products (Step 4.A.3a, chunk 6 of Phase 4.A, D34)
# ------------------------------------------------------------------------------------------

"""
    JointFitJacobian{FT<:Real,CH<:Tuple}

`jacobian(jp::JointFitProblem, theta)`'s result (D34): `channels`, one `FitJacobian` per channel
(`jacobian(jp.channels[c], theta; chunk)`, **a masked channel included**, since a `FitJacobian`
does not depend on the mask -- only `jvp!`/`jtvp!`/`_gauss_newton_diagonal` read `pixel_index`),
and the joint problem's own regularizer triples `reg_rows`/`reg_cols`/`reg_coeffs` from
`_regularizer_closed_form(jp.regularizer, jp.pspec, theta)`, exactly as `jacobian(::FitProblem)`
fills them, empty with no regularizer. Each channel's own `FitJacobian` carries empty regularizer
arrays, since a `JointFitProblem`'s constructor requires every channel's own `regularizer ===
nothing` (D31).

Unexported (D34's own wording).

Spec D34.
"""
struct JointFitJacobian{FT<:Real,CH<:Tuple}
    channels::CH
    reg_rows::Vector{Int}
    reg_cols::Vector{Int}
    reg_coeffs::Vector{FT}
end

"""
    jacobian(jp::JointFitProblem, theta::AbstractVector; chunk = JACOBIAN_CHUNK) -> JointFitJacobian

Spec D34.
"""
function jacobian(jp::JointFitProblem, theta::AbstractVector{FT};
    chunk::Integer=JACOBIAN_CHUNK) where {FT<:Real}
    return _jacobian(jp, theta, Int(chunk), _HeldModel[_NO_MODEL for _ in jp.channels])
end

"""
    _jacobian(jp::JointFitProblem, theta, chunk::Int, helds::Vector{_HeldModel}) -> JointFitJacobian

`jacobian(jp, theta)`'s body (Phase O, Step O.3): each channel's `_jacobian` with the model of its own (`_full_residuals_model`
gives one per channel, `_NO_MODEL` for a channel without pixels, which computes its own).
"""
function _jacobian(jp::JointFitProblem, theta::AbstractVector{FT}, chunk::Int,
    helds::Vector{_HeldModel}) where {FT<:Real}
    channel_jacs = ntuple(length(jp.channels)) do c
        _jacobian(jp.channels[c], theta, chunk, helds[c])
    end
    if jp.regularizer === nothing
        reg_rows, reg_cols, reg_coeffs = Int[], Int[], FT[]
    else
        _, reg_rows, reg_cols, reg_coeffs_f64 = _regularizer_closed_form(jp.regularizer, jp.pspec, theta)
        reg_coeffs = FT.(reg_coeffs_f64)
    end
    return JointFitJacobian{FT,typeof(channel_jacs)}(channel_jacs, reg_rows, reg_cols, reg_coeffs)
end

"""
    jvp!(out, jp::JointFitProblem, J::JointFitJacobian, v::AbstractVector) -> out

`out = J_full * v` (D34): for each channel with `n_c > 0`, `jvp!` into `out`'s own
`jp.row_ranges[c]` by **exactly** `FitProblem`'s own method, scaled by `sqrt(w_c)` unless `w_c ==
1.0`; then the regularizer rows at `jp.npixels .+ rows`, `FitProblem`'s own loop over `J`'s
triples.

Spec D34.
"""
function jvp!(out::AbstractVector, jp::JointFitProblem, J::JointFitJacobian{FT}, v::AbstractVector) where {FT}
    for (c, ch) in enumerate(jp.channels)
        ch.npixels == 0 && continue
        oc = view(out, jp.row_ranges[c])
        jvp!(oc, ch, J.channels[c], v)
        w = jp.weights[c]
        w == 1.0 || (oc .*= sqrt(w))
    end
    if jp.regularizer !== nothing
        nrows = jp.regularizer.nrows
        fill!(view(out, (jp.npixels+1):(jp.npixels+nrows)), zero(FT))
        @inbounds for m in eachindex(J.reg_rows)
            out[jp.npixels+J.reg_rows[m]] += J.reg_coeffs[m] * v[J.reg_cols[m]]
        end
    end
    return out
end

"""
    jtvp!(out, jp::JointFitProblem, J::JointFitJacobian, w::AbstractVector) -> out

`out = transpose(J_full) * w` (D34): with `w_c` the (possibly `sqrt(w_c)`-scaled, D34 rule 3)
view of `w` over channel `c`'s own rows, the **first contributing channel** (`n_c > 0`) writes its
`jtvp!` directly into `out`; later contributing channels accumulate through a temporary (D34 rule
2 -- economy, not correctness: with no contributing channel `out` is `fill!`ed with zero). Then
the regularizer contribution, `FitProblem`'s own loop over `J`'s triples.

Spec D34.
"""
function jtvp!(out::AbstractVector, jp::JointFitProblem, J::JointFitJacobian{FT}, w::AbstractVector) where {FT}
    first_done = false
    tmp = similar(out)
    for (c, ch) in enumerate(jp.channels)
        ch.npixels == 0 && continue
        wc = view(w, jp.row_ranges[c])
        wcv = jp.weights[c] == 1.0 ? wc : sqrt(jp.weights[c]) .* wc
        if !first_done
            jtvp!(out, ch, J.channels[c], wcv)
            first_done = true
        else
            jtvp!(tmp, ch, J.channels[c], wcv)
            out .+= tmp
        end
    end
    first_done || fill!(out, zero(FT))

    if jp.regularizer !== nothing
        @inbounds for m in eachindex(J.reg_rows)
            out[J.reg_cols[m]] += J.reg_coeffs[m] * w[jp.npixels+J.reg_rows[m]]
        end
    end
    return out
end

"""
    _gauss_newton_diagonal(jp::JointFitProblem, J::JointFitJacobian) -> Vector{Float64}

`d = diag(J_fullᵀ J_full)` in `y` (D34): the **first contributing channel**'s
`_gauss_newton_diagonal(ch, J.channels[c])` (`FitProblem`'s own method), times `w_c` unless `w_c ==
1.0` (rows scale by `sqrt(w)`, their squares by `w`, Pitfall 25), writes `d` directly; later
contributing channels accumulate. Then `J`'s own regularizer triples, through
`_add_regularizer_diagonal!` as in `FitProblem`'s method: a row's triples on one column summed, then
squared (Phase G.4 spec D6).

Spec D34.
"""
function _gauss_newton_diagonal(jp::JointFitProblem, J::JointFitJacobian)
    d = zeros(Float64, jp.pspec.ntheta)
    first_done = false
    for (c, ch) in enumerate(jp.channels)
        ch.npixels == 0 && continue
        dc = _gauss_newton_diagonal(ch, J.channels[c])
        w = jp.weights[c]
        wdc = w == 1.0 ? dc : w .* dc
        if !first_done
            d .= wdc
            first_done = true
        else
            d .+= wdc
        end
    end

    _add_regularizer_diagonal!(d, J.reg_rows, J.reg_cols, J.reg_coeffs)

    return d
end

# ------------------------------------------------------------------------------------------
# D20: jvp!, jtvp!, gradient!
# ------------------------------------------------------------------------------------------

"""
    jvp!(out, problem::FitProblem, Jac::FitJacobian, v::AbstractVector) -> out

`out = J_full * v`, `out` of length `problem.npixels` when `problem.regularizer === nothing`,
`problem.npixels + problem.regularizer.nrows` when it is not (Step 3.3, D25: the regularizer's
rows are extra rows appended after the data rows, `out[npixels+row] = sum over the row's nonzero
columns of Jac.reg_coeffs[.] * v[Jac.reg_cols[.]]`, `Jac`'s own closed-form entries). Takes
`problem` as well as `Jac` (not given an explicit signature by D20's abbreviated header;
`bin_entries`, `pixel_index` and `sigma` all live on `problem`/`problem.pspec`, not on
`FitJacobian` -- Level 3's choice, flagged under rule 11 zero in the chunk 6 report, the same gap
D15's `FitProblem` box had for `pixel_index`).

Spec D20, D25.
"""
function jvp!(out::AbstractVector, problem::FitProblem, Jac::FitJacobian{FT}, v::AbstractVector) where {FT}
    pspec = problem.pspec
    nlambda, nt, G = size(Jac.kernel_globals)
    Q = zeros(FT, nlambda, nt)
    for j in 1:nt
        bj = pspec.bin_entries[j]
        isempty(bj) && continue
        @views mul!(Q[:, j], Jac.blocks[j], v[bj], true, true)
    end
    for k in eachindex(Jac.previous_blocks)     # Phase 4.P: empty without a TimeBinIntegration
        size(Jac.previous_blocks[k], 2) == 0 ||
            @views mul!(Q[:, k], Jac.previous_blocks[k], v[pspec.bin_entries[k-1]], true, true)
        size(Jac.next_blocks[k], 2) == 0 ||
            @views mul!(Q[:, k], Jac.next_blocks[k], v[pspec.bin_entries[k+1]], true, true)
    end
    for (k, idx) in enumerate(Jac.kernel_global_idx)
        vk = v[idx]
        iszero(vk) && continue
        @views Q .+= vk .* Jac.kernel_globals[:, :, k]
    end
    Wl = Jac.Klambda === nothing ? Q : Jac.Klambda * Q
    W = Jac.Kt === nothing ? Wl : Wl * transpose(Jac.Kt)
    W .*= Jac.response
    for (c, idx) in enumerate(Jac.chain_global_idx)
        vc = v[idx]
        iszero(vc) && continue
        W .+= vc .* Jac.chain_globals[c]
    end
    # Phase 4.I spec D19: the per-bin chain blocks, after the response, each into its own column.
    for (j, bidx) in enumerate(Jac.chain_block_idx)
        @views mul!(W[:, j], Jac.chain_blocks[j], v[bidx], true, true)
    end
    idx = problem.pixel_index
    sig = problem.sigma
    @inbounds for k in eachindex(idx)
        i = idx[k]
        out[k] = W[i] / sig[i]
    end

    if problem.regularizer !== nothing
        nrows = problem.regularizer.nrows
        fill!(view(out, (problem.npixels+1):(problem.npixels+nrows)), zero(FT))
        @inbounds for m in eachindex(Jac.reg_rows)
            out[problem.npixels+Jac.reg_rows[m]] += Jac.reg_coeffs[m] * v[Jac.reg_cols[m]]
        end
    end
    return out
end

"""
    jtvp!(out, problem::FitProblem, Jac::FitJacobian, w::AbstractVector) -> out

`out = transpose(J_full) * w`, `out` of length `problem.pspec.ntheta` (D20). `w` is
`problem.npixels` long with no regularizer, `problem.npixels + problem.regularizer.nrows` long
with one -- the data half reads only `w[1:npixels]` (via `problem.pixel_index`, unaffected by the
extra length) and the regularizer half (Step 3.3, D25) adds
`out[col] += Jac.reg_coeffs[.] * w[npixels + Jac.reg_rows[.]]` over `Jac`'s closed-form entries.
Step 4 is `transpose(K_lambda)`
on the **left**, `K_t` **not** transposed on the right -- both change side relative to the
forward direction (`jvp!`'s step 4), and getting one wrong produces a `Jtw` that is plausible and
fails only where the kernels are asymmetric (Pitfall 5, JT3).

Spec D20, D25.
"""
function jtvp!(out::AbstractVector, problem::FitProblem, Jac::FitJacobian{FT}, w::AbstractVector) where {FT}
    pspec = problem.pspec
    nlambda, nt, G = size(Jac.kernel_globals)
    Z = zeros(FT, nlambda, nt)
    idx = problem.pixel_index
    sig = problem.sigma
    @inbounds for k in eachindex(idx)
        i = idx[k]
        Z[i] = w[k] / sig[i]
    end

    fill!(out, zero(FT))
    for (c, tidx) in enumerate(Jac.chain_global_idx)
        out[tidx] += dot(Jac.chain_globals[c], Z)
    end
    # Phase 4.I spec D19: the per-bin chain blocks' transposes, each against its own column of Z.
    for (j, bidx) in enumerate(Jac.chain_block_idx)
        @views out[bidx] .+= transpose(Jac.chain_blocks[j]) * Z[:, j]
    end

    Y = Z .* Jac.response
    U1 = Jac.Klambda === nothing ? Y : transpose(Jac.Klambda) * Y
    U = Jac.Kt === nothing ? U1 : U1 * Jac.Kt

    for (k, tidx) in enumerate(Jac.kernel_global_idx)
        out[tidx] += dot(view(Jac.kernel_globals, :, :, k), U)
    end
    for j in 1:nt
        bj = pspec.bin_entries[j]
        isempty(bj) && continue
        @views out[bj] .+= transpose(Jac.blocks[j]) * U[:, j]
    end
    for k in eachindex(Jac.previous_blocks)     # Phase 4.P
        size(Jac.previous_blocks[k], 2) == 0 ||
            @views out[pspec.bin_entries[k-1]] .+= transpose(Jac.previous_blocks[k]) * U[:, k]
        size(Jac.next_blocks[k], 2) == 0 ||
            @views out[pspec.bin_entries[k+1]] .+= transpose(Jac.next_blocks[k]) * U[:, k]
    end

    if problem.regularizer !== nothing
        @inbounds for m in eachindex(Jac.reg_rows)
            out[Jac.reg_cols[m]] += Jac.reg_coeffs[m] * w[problem.npixels+Jac.reg_rows[m]]
        end
    end
    return out
end

"""
    gradient!(g, problem::FitProblem, theta::AbstractVector) -> g

`grad_theta O = 2 * transpose(J_full) * r_full` (D26): `r_full` is `_full_residuals(problem,
theta)` (`residuals.jl`), the data residuals with the regularizer's rows appended when
`problem.regularizer !== nothing` (Step 3.3, D25) or `residuals(problem, theta)` unchanged when
it is `nothing`; `Jac`'s extended `jtvp!` (above) then contracts both halves in one call. Never
forms `J` densely to do it (JT10).

Spec D20, D25, D26. The forward model the residuals evaluate goes to the Jacobian beside them (Phase O, Step O.3).
"""
function gradient!(g::AbstractVector, problem::AbstractFitProblem, theta::AbstractVector)
    r, held = _full_residuals_model(problem, theta)
    Jac = _jacobian(problem, theta, JACOBIAN_CHUNK, held)
    return _gradient!(g, problem, Jac, r)
end

"""
    _gradient!(g, problem, Jac, r) -> g

`g = 2 Jᵀ r` for a Jacobian and residuals already evaluated (Phase O, Step O.3): `jtvp!(g, problem, Jac, r)`, then `g .*= 2`,
the two lines `gradient!`, `_objective_and_gradient!`, `_eval_all!` and the checks after a fit each wrote out. Levenberg-Marquardt
keeps its own `jtvp!`, since what it needs is half the gradient.
"""
function _gradient!(g::AbstractVector, problem::AbstractFitProblem, Jac, r::AbstractVector)
    jtvp!(g, problem, Jac, r)
    g .*= 2
    return g
end

# ------------------------------------------------------------------------------------------
# Step 3.C.1, D16: the Gauss-Newton diagonal diag(J_full^T J_full) in y, one pass
# ------------------------------------------------------------------------------------------

"""
    _weighted_sumabs2(w, u) -> Real

`sum(w[r] * u[r]^2 for r in eachindex(w, u))`, allocation-light (no temporary array for `u.^2`):
`_gauss_newton_diagonal`'s innermost reduction, called once per per-bin theta entry and once per
kernel global.
"""
function _weighted_sumabs2(w::AbstractVector, u::AbstractVector)
    s = zero(promote_type(eltype(w), eltype(u)))
    @inbounds for r in eachindex(w, u)
        s += w[r] * u[r]^2
    end
    return s
end

"""
    _add_regularizer_diagonal!(d, rows, cols, coeffs) -> d

The regularizer's share of `diag(J_fullᵀ J_full)` (Phase G.4 spec D6): the diagonal is `Σ_rows (∂ρ_row/∂θ_col)²`,
and a row's entry on a column is the **sum** of its triples `(rows[m], cols[m], coeffs[m])` there, as `jvp!` and
`jtvp!` add them; so within each row the coefficients on one column are summed first and the square of each sum is
added to `d` at its column. A term emits two or more triples on one row and column when one θ index enters several
bins of the row: a `:D2` or `:D1` row on a scalar fitted variable, or on a dependent whose expression reads one.

The triples of one row are contiguous and the rows increase, as `_regularizer_closed_form` emits them (terms in order,
rows within a term in order, a row's entries together); a row that comes back after a later row is refused. Within a
row the sums are kept in the order their columns first appear and added to `d` in that order, so that where no row
repeats a column `d` is bitwise what adding each triple's square in turn gives.
"""
function _add_regularizer_diagonal!(d::Vector{Float64}, rows::AbstractVector{Int}, cols::AbstractVector{Int},
                                    coeffs::AbstractVector)
    n = length(rows)
    n == 0 && return d
    seen = zeros(Int, length(d))    # seen[c]: the row whose sum on column c is held, 0 for none
    pos = zeros(Int, length(d))     # pos[c]: where in rowcols and sums that sum is
    rowcols = Int[]
    sums = Float64[]
    m = 1
    prev = 0
    while m <= n
        r = rows[m]
        r > prev || throw(ArgumentError("_add_regularizer_diagonal!: the regularizer's triples are not grouped by " *
                                        "row in increasing order (row $r after row $prev)"))
        prev = r
        empty!(rowcols)
        empty!(sums)
        while m <= n && rows[m] == r
            c = cols[m]
            x = Float64(coeffs[m])
            if seen[c] == r
                sums[pos[c]] += x
            else
                seen[c] = r
                push!(rowcols, c)
                push!(sums, x)
                pos[c] = length(sums)
            end
            m += 1
        end
        for k in eachindex(rowcols)
            d[rowcols[k]] += sums[k]^2
        end
    end
    return d
end

"""
    _gauss_newton_diagonal(problem::FitProblem, Jac::FitJacobian) -> Vector{Float64}

`d_i = sum_rows (d r_full / d y_i)^2` (D16), the diagonal of `J_full^T J_full` in the unconstrained
`y` -- the diagonal preconditioner Step 3.C.3 would use, computed in one pass over `Jac`'s blocks
and the two kinds of global columns, **never from a dense `J`** (807 MB on the full problem against
a few MB of blocks). Follows `jvp!`'s own propagation exactly (D16 pitfall: "a diagonal that
disagrees with them is the diagonal of a different matrix"): a per-bin or kernel-global column of
`J_full` is `response .* ((Klambda-or-I) * Q * (Kt-or-I)^T) ./ sigma` before the mask, restricted to
`problem.pixel_index`, and `Q`'s only nonzero column(s) are the ones `e_i` touches -- so `blocks[j]`
and `kernel_globals[:,:,gk]` cannot be squared directly (as D16's own compressed English sketch
reads if taken literally): the temporal IRF `Kt` spreads a single bin's column over every other
bin's pixels (Pitfall 5, `JT6`), and `response`/`sigma` are not uniformly 1 on any deck this phase
measures (P1's own `Sensitivity(scale = 1e-6)` alone is a 1e-12 factor). This function instead:

- builds `invsig2[r,c] = 1/sigma[r,c]^2` at mask-true pixels and `0` elsewhere (`problem.sigma` and
  `problem.pixel_index`, the one definition of the pixel order, D16), and `respsig2 = response.^2
  .* invsig2`;
- for each bin `j`: `U = Klambda === nothing ? blocks[j] : Klambda * blocks[j]` (one matmul, D17's
  chain), then, for each of its entries `k` (`e_i`'s only nonzero `Q` column is `j`, so the entry's
  residual-space column is `U[:,k]` alone, spread over every `c` by `Kt[c,j]` when `Kt` is present):
  `Kt === nothing` gives `d_i = dot(respsig2[:,j], U[:,k].^2)`; `Kt` present gives
  `d_i = dot(U[:,k].^2, respsig2 * Kt[:,j].^2)` (the `Kt`-spread column, precomputed once per bin
  since it does not depend on `k`);
  a per-bin-then-per-column loop, `_weighted_sumabs2` the reduction;
- for each kernel global `gk` (`Q = kernel_globals[:,:,gk]`, already nonzero over every bin, D18):
  `W = (Kt-or-I)^T` applied to `(Klambda-or-I) * Q`, exactly `jvp!`'s own two matmuls, then
  `d += sum(respsig2 .* W.^2)`;
- for each chain global `c` (`chain_globals[c]`, already the full `dM/dtheta_c` including its own
  `Klambda`/`Kt`/`response` where the chain rule needs them, D19): `d += sum(invsig2 .*
  chain_globals[c].^2)` -- no further propagation, since `jvp!` adds it to `W` directly;
- the regularizer's rows (`Jac.reg_rows`/`reg_cols`/`reg_coeffs`, D25, already in theta-space,
  independent of the pixel/sigma weighting), through `_add_regularizer_diagonal!`: within each row the
  coefficients of the triples on one column are summed, and the square of the sum is added at that
  column (Phase G.4 spec D6). Until Phase G.4 each triple's square was added by itself, which reads
  `c₁² + c₂²` for `(c₁ + c₂)²` where a row has two triples on one column: a `:D2` or `:D1` row on a
  scalar fitted variable or on a dependent that reads one.

A theta index reachable from more than one of these (a variable that is both a kernel global and a
chain global, D11; a column a regularizer term also touches) accumulates (`+=`), never overwrites.

A folded Jacobian (`_folded`, Phase O, Step O.5: no `K_λ`, the blocks and kernel globals already multiplied by it) is taken as it is,
and gives the same diagonal bit for bit, since the products it would form here are the ones `_folded` formed.

Nothing at Step 3.C.1 passes this to an optimizer; it is measured and printed (D16). Whether it
becomes a preconditioner is Step 3.C.3's question. Not part of D16's own signature (given as a
one-line summary, not a full algorithm); Level 3's implementation, verified against CV2's dense
oracle (`jvp!` on unit vectors) and flagged under rule 11 zero.

Spec D16.
"""
function _gauss_newton_diagonal(problem::FitProblem, Jac::FitJacobian)
    pspec = problem.pspec
    nlambda, nt, G = size(Jac.kernel_globals)
    d = zeros(Float64, pspec.ntheta)

    idx = problem.pixel_index
    sig = problem.sigma
    invsig2 = zeros(Float64, nlambda, nt)
    @inbounds for k in eachindex(idx)
        i = idx[k]
        invsig2[i] = 1.0 / Float64(sig[i])^2
    end
    response2 = Float64.(Jac.response) .^ 2
    respsig2 = response2 .* invsig2

    # --- per-bin blocks ---
    for j in 1:nt
        bj = pspec.bin_entries[j]
        isempty(bj) && continue
        U = Jac.Klambda === nothing ? Jac.blocks[j] : Jac.Klambda * Jac.blocks[j]
        if Jac.Kt === nothing
            wcol = view(respsig2, :, j)
            for (k, theta_idx) in enumerate(bj)
                d[theta_idx] += _weighted_sumabs2(wcol, view(U, :, k))
            end
        else
            colvec = respsig2 * abs2.(view(Jac.Kt, :, j))
            for (k, theta_idx) in enumerate(bj)
                d[theta_idx] += _weighted_sumabs2(colvec, view(U, :, k))
            end
        end
    end

    # --- the neighbours' blocks (Phase 4.P; no Kt stands beside an integration). Window k's rows are its own
    # column's, and a bin's entry reaches one window through one block only, so each square stands alone. ---
    for k in eachindex(Jac.previous_blocks), (B, j) in ((Jac.previous_blocks[k], k - 1), (Jac.next_blocks[k], k + 1))
        size(B, 2) == 0 && continue
        U = Jac.Klambda === nothing ? B : Jac.Klambda * B
        wcol = view(respsig2, :, k)
        for (i, theta_idx) in enumerate(pspec.bin_entries[j])
            d[theta_idx] += _weighted_sumabs2(wcol, view(U, :, i))
        end
    end

    # --- kernel globals ---
    for gk in 1:G
        Q = Jac.kernel_globals[:, :, gk]
        Wl = Jac.Klambda === nothing ? Q : Jac.Klambda * Q
        W = Jac.Kt === nothing ? Wl : Wl * transpose(Jac.Kt)
        d[Jac.kernel_global_idx[gk]] += sum(respsig2 .* abs2.(W))
    end

    # --- chain globals ---
    for (c, theta_idx) in enumerate(Jac.chain_global_idx)
        d[theta_idx] += sum(invsig2 .* abs2.(Jac.chain_globals[c]))
    end

    # --- per-bin chain blocks (Phase 4.I spec D19): column j alone, already dM/dy ---
    for (j, bidx) in enumerate(Jac.chain_block_idx)
        wcol = view(invsig2, :, j)
        for (q, theta_idx) in enumerate(bidx)
            d[theta_idx] += _weighted_sumabs2(wcol, view(Jac.chain_blocks[j], :, q))
        end
    end

    # --- regularizer rows: a row's triples on one column summed, then squared (Phase G.4 spec D6) ---
    _add_regularizer_diagonal!(d, Jac.reg_rows, Jac.reg_cols, Jac.reg_coeffs)

    return d
end

# ------------------------------------------------------------------------------------------
# Step 3.C.3, D37: the floored diagonal -- the preconditioner's guard
# ------------------------------------------------------------------------------------------

"""
    PRECOND_FLOOR_REL

The relative floor `_gauss_newton_floor` applies to `_gauss_newton_diagonal`'s output before it is
used as a preconditioner (D37): `1e-8`, so the preconditioner's dynamic range is capped at
`1/PRECOND_FLOOR_REL = 1e8`. On the same footing as `BOUND_PROXIMITY_TOL`/`SATURATION_FRACTION`
(`parameters.jl`), not exported.

Spec D37.
"""
const PRECOND_FLOOR_REL = 1e-8

"""
    _gauss_newton_floor(d::AbstractVector{<:Real}) -> Union{Nothing,Vector{Float64}}

`max.(d, PRECOND_FLOOR_REL * maximum(d))` (D37), floored **relative** to `d`'s own maximum, never
absolute -- `d` carries the problem's own χ² scale, and a fixed absolute floor would mean a
different thing on every problem. `EPW`'s Gauss-Newton diagonal has **82 exactly-zero entries** at
its saturated point (chunk 5's report) and `1/(2*0)` is `Inf`; an `Inf` in a preconditioner's `P⁻¹`
is an infinite step, so this must run before anything divides by `d`.

Returns `nothing` when `maximum(d)` is zero or non-finite (every entry zero, or a `NaN`/`Inf`
entry present, since `Base.max` propagates both through `maximum`'s pairwise reduction) -- a
degenerate diagonal that cannot be floored relative to itself. The caller's own fallback (D37):
at the very first build this means running unpreconditioned; at a later refresh it means keeping
the previous preconditioner.

Spec D37.
"""
function _gauss_newton_floor(d::AbstractVector{<:Real})
    dmax = maximum(d)
    (isfinite(dmax) && dmax > 0) || return nothing
    floor_val = PRECOND_FLOOR_REL * dmax
    return max.(Float64.(d), floor_val)
end

# ------------------------------------------------------------------------------------------
# Phase O, Step O.5, Part 1: the folded Jacobian
# ------------------------------------------------------------------------------------------

"""
    _folded(Jac::FitJacobian) -> FitJacobian
    _folded(J::JointFitJacobian) -> JointFitJacobian

`Jac` with `K_λ` multiplied into the blocks once (Phase O, Step O.5, Part 1; D12). `jvp!` and `jtvp!` apply `K_λ` at every call and
the inner solver of Levenberg–Marquardt calls both at every pass; `K_λ` acts along the wavelength, from the left, before `K_t`, so
`K_λ (B v) = (K_λ B) v` and the product can be formed once.

A `FitJacobian` whose `Klambda` is `nothing` is returned as it is. Otherwise the result is a `FitJacobian` with `Klambda = nothing`,
`K_λ * B` in place of every `B` of `blocks`, `previous_blocks` and `next_blocks` (a block without columns stays the object it is),
`K_λ * kernel_globals[:, :, k]` in slice `k` of a new `kernel_globals`, and **every other field the same object**: the chain globals
and the chain blocks already contain `K_λ` and are not multiplied again. One matrix product per block, the one
`_gauss_newton_diagonal` forms, so the diagonal of a folded Jacobian is `===` the diagonal of the original. A joint Jacobian is the
same struct with each channel folded.

Only `solve(problem, ::LevenbergMarquardt)` folds; `jvp!` and `jtvp!` take a folded Jacobian as they are, since it is a Jacobian
without `K_λ`. L-BFGS, `gradient!`, noisy descent and the public products never see one.
"""
function _folded(Jac::FitJacobian{FT}) where {FT<:Real}
    K = Jac.Klambda
    K === nothing && return Jac
    fold(B::Matrix{FT}) = size(B, 2) == 0 ? B : K * B
    kernel_globals = similar(Jac.kernel_globals)
    for k in axes(Jac.kernel_globals, 3)
        kernel_globals[:, :, k] = K * Jac.kernel_globals[:, :, k]
    end
    return FitJacobian{FT}(map(fold, Jac.blocks), kernel_globals, Jac.chain_globals, Jac.kernel_global_idx,
        Jac.chain_global_idx, Jac.chain_blocks, Jac.chain_block_idx, Jac.response, nothing, Jac.Kt,
        Jac.reg_rows, Jac.reg_cols, Jac.reg_coeffs, map(fold, Jac.previous_blocks), map(fold, Jac.next_blocks))
end

function _folded(J::JointFitJacobian{FT}) where {FT<:Real}
    channels = map(_folded, J.channels)
    return JointFitJacobian{FT,typeof(channels)}(channels, J.reg_rows, J.reg_cols, J.reg_coeffs)
end

# ------------------------------------------------------------------------------------------
# Phase O, Step O.5, Part 2: JᵀJ assembled by bins
# ------------------------------------------------------------------------------------------

# Σ over the θ entries of a bin: `A[ea, eb] += w * S[a, b]` for every pair of columns, `ea`/`eb` the entries behind them.
function _add_pairs!(A::Matrix{Float64}, S::AbstractMatrix, entries::Vector{Int}, weight::Float64)
    @inbounds for b in eachindex(entries), a in eachindex(entries)
        A[entries[a], entries[b]] += weight * S[a, b]
    end
    return A
end

# `A[e, ents] += w Bᵀ u` and the same numbers into `A[ents, e]`: a dense entry against the entries behind a block's columns.
function _add_cross!(A::Matrix{Float64}, e::Int, B::AbstractMatrix, ents::Vector{Int}, u::AbstractVector, w::Float64)
    size(B, 2) == 0 && return A
    x = transpose(B) * u
    @inbounds for a in eachindex(ents)
        A[e, ents[a]] += w * x[a]
        A[ents[a], e] += w * x[a]
    end
    return A
end

"""
    _add_channel_normal!(A, Jac, bin_entries, pixel_index, sigma, weight, scheduler) -> A

One channel's share of `JᵀJ`, `A += weight · J_cᵀ J_c` over the channel's data rows (Phase O, Step O.5, Part 2; D15), formed from
the blocks by bins and never from a dense `J`. `A` is a `Matrix{Float64}`, `Jac` a `FitJacobian` (folded here; one already folded
passes through), `bin_entries` the problem's `Vector{Vector{Int}}`, `pixel_index` and `sigma` the channel's, `weight` the weight
itself (not its root; 1.0 for a plain problem), `scheduler` a `Symbol`. It takes plain arrays and never the problem, so that it is
compiled once in a session.

With `s[l, c] = 1/σ[l, c]` at the fitted pixels (taken from `pixel_index`, never from `1 ./ sigma` and a mask: σ may be zero or not a
number where no pixel is fitted) and 0 elsewhere, `h = s .* response`, `l` the wavelength and `c` the pixel column, which is the
time bin:

1. *Per-bin entries without `K_t`.* Pixel column `c` is reached by the columns, side by side, of
   `M_c = [h[:,c] .* B⁻_c   h[:,c] .* B_c   h[:,c] .* B⁺_c   s[:,c] .* C_c]` (the folded block of bin `c`, its neighbours' under the
   time-bin integration, and its chain block). `M_cᵀ M_c` is added at the θ entries behind each pair of columns.
2. *Per-bin entries with `K_t`.* Entry `a` of bin `i` has `h[l,c] K_t[c,i] B_i[l,a]` at pixel `(l,c)`, so for `i ≤ j`
   `A[entries of i, entries of j] += w B_iᵀ (v_ij .* B_j)`, `v_ij[l] = Σ_c h[l,c]² K_t[c,i] K_t[c,j]`. One task a bin `i`
   (`foreach_bin!`), writing only the entries `(i, j ≥ i)`; the other triangle is copied once every task is done. `K_t` beside
   neighbours' blocks or chain blocks is refused (`Experiment` refuses both).
3. *The dense entries* (the scalar kernel globals and chain globals, in `kernel_global_idx` and `chain_global_idx`): with
   `D_e = Σ_k h .* (G_k K_tᵀ) + Σ_m s .* H_m` the whole column of an entry `e`, `A[e, f] += w Σ D_e .* D_f` for every pair, and
   `A[e, entries of B_c] += w B_cᵀ U[:, c]` with `U = (D_e .* h) K_t`, `A[e, entries of C_c] += w C_cᵀ (D_e .* s)[:, c]`, the same
   numbers mirrored.

`A` is not symmetrized here.
"""
function _add_channel_normal!(A::Matrix{Float64}, Jac::FitJacobian, bin_entries::Vector{Vector{Int}},
    pixel_index::Vector{Int}, sigma::AbstractMatrix, weight::Float64, scheduler::Symbol)
    F = _folded(Jac)
    nl, nt, G = size(F.kernel_globals)
    if F.Kt !== nothing
        (isempty(F.previous_blocks) && isempty(F.next_blocks) && isempty(F.chain_block_idx)) || throw(ArgumentError(
            "_add_channel_normal!: K_t beside the neighbours' blocks or the chain blocks is not a form `Experiment` allows"))
    end

    s = zeros(Float64, nl, nt)
    @inbounds for i in pixel_index
        s[i] = 1.0 / Float64(sigma[i])
    end
    h = s .* Float64.(F.response)
    w = weight

    # --- 1 and 2: the per-bin entries ---
    if F.Kt === nothing
        has_neighbours = !isempty(F.previous_blocks)
        for c in 1:nt
            cols = Matrix{Float64}[]
            ents = Int[]
            hc = view(h, :, c)
            if has_neighbours
                if size(F.previous_blocks[c], 2) > 0
                    push!(cols, hc .* F.previous_blocks[c])
                    append!(ents, bin_entries[c-1])
                end
            end
            if size(F.blocks[c], 2) > 0
                push!(cols, hc .* F.blocks[c])
                append!(ents, bin_entries[c])
            end
            if has_neighbours
                if size(F.next_blocks[c], 2) > 0
                    push!(cols, hc .* F.next_blocks[c])
                    append!(ents, bin_entries[c+1])
                end
            end
            if !isempty(F.chain_block_idx) && !isempty(F.chain_block_idx[c])
                push!(cols, view(s, :, c) .* F.chain_blocks[c])
                append!(ents, F.chain_block_idx[c])
            end
            isempty(ents) && continue
            M = length(cols) == 1 ? cols[1] : reduce(hcat, cols)
            _add_pairs!(A, transpose(M) * M, ents, w)
        end
    else
        h2 = h .^ 2
        Kt = F.Kt
        foreach_bin!(nt, () -> nothing; scheduler=scheduler) do i, _
            ei = bin_entries[i]
            isempty(ei) && return
            Bi = F.blocks[i]
            KK = view(Kt, :, i) .* view(Kt, :, i:nt)
            V = h2 * KK
            for j in i:nt
                ej = bin_entries[j]
                isempty(ej) && continue
                S = transpose(Bi) * (view(V, :, j - i + 1) .* F.blocks[j])
                @inbounds for b in eachindex(ej), a in eachindex(ei)
                    A[ei[a], ej[b]] += w * S[a, b]
                end
            end
        end
        for i in 1:nt, j in (i+1):nt
            ei = bin_entries[i]
            ej = bin_entries[j]
            (isempty(ei) || isempty(ej)) && continue
            @inbounds for b in eachindex(ej), a in eachindex(ei)
                A[ej[b], ei[a]] = A[ei[a], ej[b]]
            end
        end
    end

    # --- 3: the dense entries ---
    dense = Int[]
    for e in F.kernel_global_idx
        e in dense || push!(dense, e)
    end
    for e in F.chain_global_idx
        e in dense || push!(dense, e)
    end
    isempty(dense) && return A
    D = Matrix{Float64}[]
    for e in dense
        De = zeros(Float64, nl, nt)
        for (k, idx) in enumerate(F.kernel_global_idx)
            idx == e || continue
            Gk = F.kernel_globals[:, :, k]
            De .+= h .* (F.Kt === nothing ? Gk : Gk * transpose(F.Kt))
        end
        for (m, idx) in enumerate(F.chain_global_idx)
            idx == e || continue
            De .+= s .* F.chain_globals[m]
        end
        push!(D, De)
    end
    for p in eachindex(dense), q in p:length(dense)
        x = w * dot(D[p], D[q])
        A[dense[p], dense[q]] += x
        p == q || (A[dense[q], dense[p]] += x)
    end
    for (p, e) in enumerate(dense)
        U = F.Kt === nothing ? D[p] .* h : (D[p] .* h) * F.Kt
        Z = D[p] .* s
        for c in 1:nt
            _add_cross!(A, e, F.blocks[c], bin_entries[c], view(U, :, c), w)
            if !isempty(F.previous_blocks)
                size(F.previous_blocks[c], 2) == 0 ||
                    _add_cross!(A, e, F.previous_blocks[c], bin_entries[c-1], view(U, :, c), w)
                size(F.next_blocks[c], 2) == 0 ||
                    _add_cross!(A, e, F.next_blocks[c], bin_entries[c+1], view(U, :, c), w)
            end
            isempty(F.chain_block_idx) || isempty(F.chain_block_idx[c]) ||
                _add_cross!(A, e, F.chain_blocks[c], F.chain_block_idx[c], view(Z, :, c), w)
        end
    end
    return A
end

"""
    _add_regularizer_normal!(A, rows, cols, coeffs) -> A

The regularizer's share of `JᵀJ` (Phase O, Step O.5, Part 2; D15): row by row, the coefficients of the triples on one column are
summed first, as `_add_regularizer_diagonal!` sums them (a `:D2` or `:D1` row on a scalar has three triples on one column), and the
product of two such sums is added at each pair of columns, `A[ca, cb] += sa * sb` for every ordered pair, so that `A` stays
symmetric. The triples of one row are contiguous and the rows increase, as `_regularizer_closed_form` emits them; a row that comes
back after a later row is refused, as there.
"""
function _add_regularizer_normal!(A::Matrix{Float64}, rows::AbstractVector{Int}, cols::AbstractVector{Int},
                                  coeffs::AbstractVector)
    n = length(rows)
    n == 0 && return A
    seen = zeros(Int, size(A, 1))
    pos = zeros(Int, size(A, 1))
    rowcols = Int[]
    sums = Float64[]
    m = 1
    prev = 0
    while m <= n
        r = rows[m]
        r > prev || throw(ArgumentError("_add_regularizer_normal!: the regularizer's triples are not grouped by " *
                                        "row in increasing order (row $r after row $prev)"))
        prev = r
        empty!(rowcols)
        empty!(sums)
        while m <= n && rows[m] == r
            c = cols[m]
            x = Float64(coeffs[m])
            if seen[c] == r
                sums[pos[c]] += x
            else
                seen[c] = r
                push!(rowcols, c)
                push!(sums, x)
                pos[c] = length(sums)
            end
            m += 1
        end
        for b in eachindex(rowcols), a in eachindex(rowcols)
            A[rowcols[a], rowcols[b]] += sums[a] * sums[b]
        end
    end
    return A
end
