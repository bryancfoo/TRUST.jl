# The JLD2 file layouts

> **Front matter (Step 2.4, 2026-09-11).** Windows 11, Julia 1.12.7; JLD2 0.6.6. Written
> alongside `src/data/streak.jl` and `src/data/io.jl`.

This document is the normative description of the two JLD2 layouts `write_streak`/`read_streak`
and `write_trace`/`read_trace` implement ([OQ-15](../../dev/open_questions.md#oq-15); spec D19,
D20). JLD2 is used only as a container for **plain numeric arrays and strings** — no Julia type
information — so that the subset an HDF5 reader such as h5py understands is exactly what is
written. There is no Python on this machine, so h5py-readability is a property of the layout,
checked by IO3 (every value in the file `isa Union{AbstractArray{<:Real}, AbstractString,
Real}`), not by an actual h5py read.

## 1. The streak layout, `trust-streak-1`

| Dataset | Type | Shape | Required |
|---|---|---|---|
| `layout_version` | `String` | scalar, `"trust-streak-1"` | yes |
| `lambda_nm` | `Float64` | `(N_λ)` | yes |
| `t_ns` | `Float64` | `(N_t)` | yes |
| `image` | `Float64` | `(N_λ, N_t)` | yes |
| `sigma` | `Float64` | `(N_λ, N_t)` | no |
| `mask` | `UInt8` | `(N_λ, N_t)`, `1` = use the pixel | no |
| `meta/source` | `String` | free text, `"-"` when empty (Phase 4.N) | yes |
| `meta/created_unix` | `Float64` | seconds since the Unix epoch | yes |
| `meta/trust_version` | `String` | `string(pkgversion(TRUST))` | yes |
| `meta/lambda_probe_nm` | `Float64` | | when a probe is given |
| `meta/theta_deg` | `Float64` | | when a collection is given |
| `meta/polarization_deg` | `Float64` | | when a probe is given |
| `meta/k_model` | `String` | `"exact"` or `"approximate"` | when a collection is given |
| `meta/regions_source_t` | `Float64` | `(N_t,source)` | when `average_regions` produced this streak |
| `meta/regions_t_shift` | `Float64` | scalar, s | when `average_regions` produced this streak |
| `meta/regions_min_usable_fraction` | `Float64` | scalar | when `average_regions` produced this streak |
| `meta/regions_starts` | `Float64` | `(N_regions,)`, s | when `average_regions` produced this streak |
| `meta/regions_ends` | `Float64` | `(N_regions,)`, s | when `average_regions` produced this streak |
| `meta/regions_nbins` | `Int` | `(N_regions,)` | when `average_regions` produced this streak |
| `meta/regions_intervals` | `String` | `(N_regions,)`, `""` for none | when `average_regions` produced this streak |
| `meta/regions_window_counts` | `Int` | `(N_t,)`, `\|W_k\|` | when `average_regions` produced this streak |
| `meta/regions_usable_counts` | `Int` | `(N_λ, N_t)`, `\|U_k,l\|` | when `average_regions` produced this streak |
| `meta/<user key>` | as given | | every entry of `sd.meta` |

**No scalar string is written empty, in this or any TRUST layout** (Phase 4.N, Step 4.N.2, spec D20;
`conventions.md` Section 4's rule): JLD2 writes `""` as a string type of size zero, which h5py 3.9 cannot
read (`H5Tget_size` fails), while an array holding `""` reads. So `write_streak` writes an empty
`meta/source`, or an empty string value of `sd.meta`, as **`"-"`**, and `read_streak` returns every
scalar `meta` string `"-"` as `""`: a caller sees `""` as before, a file written before Phase 4.N reads
the same, and a value deliberately set to `"-"` reads back as `""` (the user's choice of 2026-10-16).
Arrays of strings are written as they are. **A `Bool`** (or an array of them) in `sd.meta` is written as
JLD2 writes a `Bool` and reads back as one; h5py reads it as `uint8`, `1` or `0`. No layout bump.

**The nine `regions_*` keys (Step 4.A.2, 2026-09-23; spec D16, amended).** Written by
`average_regions` (`src/data/average.jl`) when it produces a streak by averaging a source streak
onto a user-given time axis ([OQ-34](../../dev/open_questions.md#oq-34)): `regions_source_t` is
the source axis in s, **before** the channel's fixed timing shift; `regions_t_shift` is that
shift, Δt, in s; the rest describe the regions and the per-window pixel counts the averaging used.
**These add no dataset the table above did not already have a place for and bump no layout
version**: all nine are `Real`s, `String`s or arrays of those, exactly the type `_check_meta_value`
already accepts and `write_streak`'s `meta/$k` loop already writes without a type map. **The
prefix is `regions_`, not `regions/`**, and this is load-bearing, not stylistic: `/` is a JLD2
group separator, and a meta key containing one produces a nested group `read_streak` cannot read
back as a scalar or an array (`StreakData`'s constructor refuses such a key outright, D26). A
source streak whose own `meta` already carries a key beginning `regions_` is a loud error at
`average_regions`, since these nine describe an operation that must not be silently reapplied.

**Orientation, in bold because it is the trap.** Arrays are written in Julia's **column-major
order with wavelength first** — `image[l, j]` is wavelength `l`, time `j`. An h5py reader,
which is row-major, sees the **transpose**, `(N_t, N_λ)`. `write_streak` and `read_streak` both
carry this statement in their docstrings; IO7 is the test that would catch a transposed write
(it uses a 64×16, not a square, streak precisely so a transpose cannot pass by accident).

**The mask convention.** `mask[l, j] == true` (stored as `UInt8` `1`) means the pixel **is
used**. This is the opposite of the more common "mask out bad pixels" convention, so it is
stated here, in `StreakData`'s own docstring, and IO4 checks it directly (`1` where the source
`Bool` mask is `true`). A Julia `Bool` array is not portable across languages the way `UInt8`
is, which is why the file stores the latter.

**`created_unix`, not a human-readable date.** [OQ-1](../../dev/open_questions.md#oq-1)'s Phase
2 dependency list admits `LinearAlgebra` and `Random` only; `Dates` is not on it, so the
timestamp is a Unix float rather than an ISO-8601 string. **[propagate]** — Level 2 has proposed
OQ-1's Phase 3 list gain `Dates` and the layout gain `meta/created` alongside
`meta/created_unix` then; recorded in `dev/phase2_overall_summary.md`, not repeated as new here.

**The probe/collection meta keys are optional and given as a pair**, `write_streak(path, sd;
source, probe, collection)`, reflecting the Step 2.3a split of the geometry type (spec D40); D19
was written against the single `ScatteringGeometry` this replaced, and the four meta keys keep
their original names (`lambda_probe_nm`, `theta_deg`, `polarization_deg`, `k_model`) split
across the two structs exactly as the structs themselves are split.

**`lambda`/`t` round-trip to full double precision, not always bitwise.** Converting SI to nm/ns
on write and back on read is one division and one multiplication by the same `Float64` constant
(`1e-9`); this is not always an exact inverse at the last bit for an arbitrary SI value (measured:
1 mismatch in a random 64-point wavelength grid, off by a single ULP). `image`, `sigma` and
`mask` carry no unit conversion and round-trip exactly; IO1 compares `lambda`/`t` at `rtol =
1e-15` and the arrays bitwise.

**A dual streak cannot be written.** `write_streak` requires `eltype(sd.lambda) <: AbstractFloat`
(any plain float — IO10 tests `Float32`) and throws naming the actual element type otherwise — a
dual streak is a computation, not data.

### An untested h5py snippet

No Python is available on this machine to run this; it documents the intended read, marked
untested.

```python
import h5py
with h5py.File("streak.jld2", "r") as f:
    image = f["image"][:]          # shape (N_t, N_λ): h5py sees the transpose
    lambda_nm = f["lambda_nm"][:]  # shape (N_λ,)
    t_ns = f["t_ns"][:]            # shape (N_t,)
    mask = f["mask"][:] if "mask" in f else None   # 1 = use the pixel
    source = f["meta/source"][()].decode()
```

## 2. The trace layout, `trust-trace-2`

**Bumped from `trust-trace-1` at Step 4.J.1** (2026-10-10; Phase 4.J spec D9,
[OQ-60](../../dev/open_questions.md#oq-60) item 6), one bump carrying one change:
`template/<set>/<name>/charge` is `Float64`, where `trust-trace-1` wrote `Int64`, since a species'
charge is a real number (an ion's at least 1, an electron's `-1.0`). `read_trace` refuses an
`trust-trace-1` file, naming both versions; there is no reader for the old layout, and no committed
file was written in it (the local `runs/*_trace.jld2` are the example scripts' outputs, regenerated
by them).

| Dataset | Type | Shape | Required |
|---|---|---|---|
| `layout_version` | `String` | scalar, `"trust-trace-2"` | yes |
| `axis_name` | `String` | scalar, e.g. `"t"` | yes |
| `axis` | `Float64` | `(N_t)`, **SI** | yes |
| `axis_unit` | `String` | scalar, `"s"` for `:t`, else `"SI"` | yes |
| `paths` | `String` | `(N_leaf)`, the SI leaf paths, row order | yes |
| `values` | `Float64` | `(N_leaf, N_t)`, SI | yes |
| `template/n_e_m3` | `Float64` | | yes |
| `template/electrons/names` | `String` | `(N_e)` | yes |
| `template/electrons/<name>/mass_kg` | `Float64` | | yes |
| `template/electrons/<name>/charge` | `Float64` | (`Int64` in `trust-trace-1`) | yes |
| `template/electrons/<name>/u_ms` | `Float64` | | yes |
| `template/electrons/<name>/T_J` | `Float64` | | yes |
| `template/electrons/<name>/fraction` | `Float64` | | yes |
| `template/electrons/<name>/shape` | `String` | e.g. `"SuperGaussian"` | yes |
| `template/electrons/<name>/shape_p/<p>` | `Float64` | one per `parameters(f)` entry | when non-empty |
| `template/ions/…` | | the same, for ion species | yes |
| `meta/source`, `meta/created_unix`, `meta/trust_version` | | as the streak layout (`meta/source` `"-"` when empty) | yes |

**The axis is SI here, not `t_ns` as the streak layout uses.** A `PlasmaTrace`'s axis need not
be time ([OQ-26](../../dev/open_questions.md#oq-26)) — `axis_name` need not be `:t` — so there
is no universal boundary unit to convert to, and `axis_unit` names whatever unit `axis` is
actually in (`"s"` when `axis_name === :t`, else `"SI"`, the generic statement that no
conversion was applied). This asymmetry against the streak layout's `t_ns` is deliberate.

**What `read_trace` does not reconstruct.** The file has everything needed to rebuild a
`PlasmaTrace` **except** the machinery that turns `template/electrons/<name>/shape = "SuperGaussian"`
and its `shape_p` back into an actual `AbstractVelocityDistribution` object — that lookup is the
component registry of `conventions.md` 7.2, built at Step 3.6. `read_trace` therefore returns
plain `Dict`/array data (spec D20's `NamedTuple`), and IO6's round-trip test compares `axis`,
`values` and `paths` bit for bit against what was written, not against a reconstructed trace.

**Only the ground-truth trace is written in Phase 2** (`examples/`, Step 2.5); Step 3.6 built the
result writer below (roadmap Step 2.4, amended; `dev/phase2_overall_summary.md` A7).

## 3. The result layout, `trust-result-3`

**Bumped from `trust-result-1` at Step 3.C.2 (D35)**, one bump carrying `fit/termination`,
`fit/near_bound_fraction` and (with a scan) `scan/status` together, and joined within the same
version by `scan/termination` at Step 3.C.3 (carried item 2) -- adding a dataset inside a version
introduced by this same phase, before the phase closes, is not the second bump D35 forbade.

**Bumped from `trust-result-2` to `trust-result-3` at Step 4.A.3b (D40, chunk 7)**, one bump adding
a `channels/` group: `channels/names`, a `Vector{String}` in channel order, and, per channel,
`channels/<name>/weight`, `chi2` (unweighted), `npixels`, `nparams`, `reduced_chi2`,
`reduced_chi2_simple`, `lambda`, `model` (`measure` of the fitted `experiments[c]`),
`effects/<k>/type` and `effects/<k>/<field>` (`parameters(effect)` of the fitted experiment's
`k`-th effect, in SI), and, only when `write_result` is given the problem, `residual`
(`(M_c - D_c)/sigma_c`, `NaN` where the mask is false) and `mask` (`UInt8`). `fit/chi2` and
`fit/npixels` at the top level are now the **weighted total** and the **sum over channels**
(`Sigma_c w_c chi2_c` and `Sigma_c n_c`) for a joint fit -- this is what `trust-result-2`'s own
comment below anticipated ("a later joint EPW/IAW fit ... turns this into a version bump"), with
the group named `channels/`, not `datasets/`. **Every `trust-result-3` file has `channels/`**,
since every `FitResult` carries at least one `ChannelSummary` (D36): a single-channel fit (the
shorthand deck, or a one-channel channel-form deck) writes `channels/main`.

**No scalar string is written empty** (Phase 4.N, Step 4.N.2, spec D20; Section 1's rule): `meta/source`,
`deck` (empty unless a deck text is given: `fit(deck)` always gives one) and `variables/<name>/unit` (empty
for a name bound through a key already in SI or to no leaf) are written as `"-"` when empty, and
`read_result` returns `""` for them, as it does for a file written before Phase 4.N. A value convention in
existing datasets, so no layout bump.

| Dataset | Type | Shape | Required |
|---|---|---|---|
| `layout_version` | `String` | scalar, `"trust-result-3"` | yes |
| `meta/source` | `String` | free text, `"-"` when empty (Phase 4.N) | yes |
| `meta/created` | `String` | ISO-8601 UTC, e.g. `"2026-09-15T12:00:00.000Z"` | yes |
| `meta/created_unix` | `Float64` | seconds since the Unix epoch | yes |
| `meta/trust_version` | `String` | `string(pkgversion(TRUST))` | yes |
| `deck` | `String` | the effective TOML deck (spec D33), `"-"` when none was given (Phase 4.N) | yes |
| `axis_name` | `String` | scalar, e.g. `"t"` | yes |
| `axis` | `Float64` | `(N_t)`, SI | yes |
| `axis_unit` | `String` | scalar, `"s"` for `:t`, else `"SI"` | yes |
| `axis_boundary_unit` | `String` | `"ns"` or `"s"`: the unit `t` and the regularizer's operators used | yes |
| `variables/<name>/values` | `Float64` | `(N_t)` or `(1)` for a scalar, in the variable's own unit | yes, one group per fitted variable |
| `variables/<name>/unit` | `String` | the boundary keyword it was bound through, `"-"` if none (`""` before Phase 4.N; `read_result` returns `""` for both) | yes |
| `variables/<name>/bounds` | `Float64` | `(2)` | yes |
| `variables/<name>/bins` | `Int64` | `(2)`: first and last bin of its interval | yes |
| `variables/<name>/time_varying` | `UInt8` | | yes |
| `variables/<name>/vary` | `UInt8` | | yes |
| `variables/<name>/near_bound` | `UInt8` | `(N_t)` or `(1)` | yes |
| `variables/<name>/held` | `UInt8` | scalar, `1` | only for a held variable (Phase 4.I spec D10), whose `values` is the held series and `vary` is `0` |
| `dependents/<name>/values` | `Float64` | `(N_t)` | yes, one group per dependent |
| `dependents/<name>/expression` | `String` | the deck text, verbatim | yes |
| `leaves/<si_path>/values` | `Float64` | `(N_t)`, SI | yes, one group per row of the fitted trace |
| `fit/theta` | `Float64` | `(ntheta)`, the minimizer in `y` | yes |
| `fit/chi2`, `fit/R`, `fit/objective`, `fit/weight` | `Float64` | scalar | yes |
| `fit/term_values` | `Float64` | `(n_terms)` | yes |
| `fit/npixels`, `fit/iterations`, `fit/f_calls`, `fit/g_calls` | `Int64` | scalar | yes |
| `fit/converged` | `UInt8` | scalar | yes |
| `fit/status` | `String` | scalar, the `FitResult`'s `status` without its colon: for `levenberg_marquardt` `"gradient_norm"`, `"x_tolerance"`, `"f_tolerance"`, `"iterations"` or, with `lm_rtol > 0`, `"lm_rtol"` (Phase 4.L spec D6); for `lbfgs` also `"saturated"`, `"converged_at_start"` and `"failed"`; `"steps"` for `noisy_descent`; a sequence's last member's | yes |
| `fit/optimizer` | `String` | scalar | yes |
| `fit/termination` | `String` | scalar, Optim's finer code (`:none` for the non-Optim optimizers) | yes |
| `fit/near_bound_fraction` | `Float64` | scalar, `_near_bound_fraction(result)` | yes |
| `fit/gn_decrease` | `Float64` | scalar, the Gauss–Newton predicted decrease at `fit/theta` over the free entries; `NaN` when `JᵀJ` there is not positive definite (Phase 4.B spec D5) | only when `write_result` is given it, which `fit(deck)` always does |
| `fit/start` | `Float64` | `(ntheta)`, the θ the final fit started from, in `y` (Phase 4.I spec D9) | only when `write_result` is given it, which `fit(deck)` always does |
| `fit/near_bound_entries/variable` | `String` | `(N_nb)`: the variable of each fitted entry within `BOUND_PROXIMITY_TOL` of a bound, in `pspec.variables` order, then ascending bin | only when there is at least one such entry (Phase 4.D spec D7) |
| `fit/near_bound_entries/bin` | `Int64` | `(N_nb)`: the entry's bin on the fitted axis; `0` for a scalar variable | with `variable` |
| `fit/near_bound_entries/bound` | `String` | `(N_nb)`: `"lower"` or `"upper"`, the bound the value is nearer | with `variable` |
| `fit/elapsed` | `Float64` | scalar, seconds | yes |
| `trajectory/iteration` | `Int64` | `(n_iter)` | yes |
| `trajectory/objective`, `trajectory/chi2`, `trajectory/R` | `Float64` | `(n_iter)` | yes |
| `channels/names` | `String` | `(N_channels)`, channel order | yes |
| `channels/<name>/weight`, `chi2`, `reduced_chi2`, `reduced_chi2_simple` | `Float64` | scalar | yes, one group per channel |
| `channels/<name>/npixels`, `nparams` | `Int64` | scalar | yes |
| `channels/<name>/lambda` | `Float64` | `(N_lambda,c)`, m | yes |
| `channels/<name>/model` | `Float64` | `(N_lambda,c, N_t)`, `measure(experiments[c])` | yes |
| `channels/<name>/effects/<k>/type` | `String` | scalar, the effect's type name | yes, one group per effect of that channel |
| `channels/<name>/effects/<k>/<field>` | `Float64` | scalar, or `(n)` for a vector field | one per `parameters(effect)` entry |
| `channels/<name>/residual` | `Float64` | `(N_lambda,c, N_t)`, `(M-D)/sigma`, `NaN` where masked | only when `write_result` is given the problem |
| `channels/<name>/mask` | `UInt8` | `(N_lambda,c, N_t)` | only when `write_result` is given the problem |
| `scan/status`, `scan/termination` | `String` | `(K)`, one entry per requested weight | with a scan |
| `scan/weights` | `Float64` | `(K)` | only when a scan was written |
| `scan/chi2`, `scan/R`, `scan/chi2_normalized`, `scan/R_normalized` | `Float64` | `(K)` | with a scan |
| `scan/chi2_unreg`, `scan/R_unreg` | `Float64` | scalar | with a scan |
| `scan/rss/<variable>`, `scan/rss_normalized/<variable>` | `Float64` | `(K)` | only with a known ground truth |
| `scan/rss_unreg/<variable>` | `Float64` | scalar | only with a known ground truth |

**The L-curve's corner is not stored** (Phase 4.C spec D7): it is a report recomputed from the
file's own `scan/weights`, `scan/chi2` and `scan/R` by `lcurve_corner(r.scan.weights, r.scan.chi2,
r.scan.R)` (`r = read_result(path)`), bitwise the estimate the script that wrote the file saw, the
member fits' convergence flags apart (the file carries each member's `scan/status`, not its
`converged`).

**`fit/near_bound_entries/*` is optional inside `trust-result-3`** (Phase 4.D spec D7): written, by
every caller of `write_result`, only when some fitted (`vary`) variable has an entry within
`BOUND_PROXIMITY_TOL` of a bound, one element per entry, the same entries `fit(deck)`'s saturation
warning names; a file without it reads back `fit.near_bound_entries === nothing`. It is the list
form of the `variables/<name>/near_bound` flags over the fitted variables (a frozen variable's
flags are written there and never listed here), so the two always agree (NB4).

**`fit/start` and `variables/<name>/held` are optional inside `trust-result-3`** (Phase 4.I, Step
4.I.1, spec D9, D10), no bump. `fit/start` is the θ the final fit started from: `build_problem`'s
start (from the deck's `[fit.start]` when it has one, Section 4), or, for a staged deck, the joint
start that `stages/start` also holds. `variables/<name>/held` is written only for a variable held
at a series (`[fit.hold]`, or a later stage holding an earlier one's fit), so that a reader can tell
a held series in `values` from a scalar frozen at its `init`; both have `vary = 0`. A file without
them reads back `fit.start === nothing` and each variable's `held == 0`.

**`fit/chi2` and `fit/npixels` are the weighted total and the channel sum** (Step 4.A.3b, D40):
`fit/chi2 = Sigma_c w_c chi2_c` (what the optimizer minimized) and `fit/npixels = Sigma_c n_c`,
`1` and `1` for a single-channel fit. This is the version bump the `trust-result-2` text above
anticipated ("a later joint EPW/IAW fit ... turns this into a version bump"); the group is named
`channels/`, not `datasets/`, and carries the per-channel `chi2`/`npixels` that text foresaw,
alongside the fitted model, the effect parameters and, when the problem is given, the residual and
mask.

**`laplace/` and `calibration_scan/` groups, inside the same `trust-result-3` (Step 4.A.4a, D47).**
Neither is a version bump: D17 forbids a *second* bump within the phase, not a dataset added
inside the one bump already made, and both groups are written only when `write_result` is given
the matching keyword, so an old `trust-result-3` file (chunk 7's, with neither group) still reads
back exactly as before -- `read_result`'s `laplace`/`calibration_scan` fields are `nothing` when
the file carries no such group. **`laplace` must satisfy `laplace.theta == result.theta` exactly**
(a loud error otherwise, naming the mismatch): `write_result` has no other way to know the
`LaplaceResult` it is given was computed at the θ `result` itself reports. The `p x p` covariances
are never written (13 MB at `p = 1280`); only the per-variable σ and the near-bound flag are.

| Dataset | Type | Shape | Required |
|---|---|---|---|
| `laplace/decrease` | `Float64` | scalar | only with `laplace` |
| `laplace/variables/<name>/sigma_post`, `sigma_samp` | `Float64` | `(N_t)` or `(1)`, `NaN` kept | yes, one group per fitted variable |
| `laplace/variables/<name>/near_bound` | `UInt8` | `(N_t)` or `(1)` | yes |
| `calibration_scan/shifts_nm` | `Float64` | `(N_shifts)` | only with `calibration_scan` |
| `calibration_scan/channel` | `Int64` | scalar | yes |
| `calibration_scan/base_offset_nm` | `Float64` | scalar | yes |
| `calibration_scan/chi2`, `objective`, `decrease` | `Float64` | `(N_shifts)` | yes |
| `calibration_scan/status` | `String` | `(N_shifts)` | yes |
| `calibration_scan/variables/<name>/delta` | `Float64` | `(N_t or 1, N_shifts)` | yes, one group per variable |
| `calibration_scan/variables/<name>/s_sys` | `Float64` | `(N_t)` or `(1)` | yes |

**`scatter/` group, inside the same `trust-result-3` (Step 4.A.4b, D52).** Not a version bump, the
same style as `laplace/` and `calibration_scan/` above: written only when `write_result` is given
the `scatter` keyword, and `scatter.theta == result.theta` is required exactly (a loud error
otherwise, `"scatter was computed at a different θ than result.theta"`) -- `write_result` has no
other way to know the `ScatterResult` it is given was computed at the θ `result` itself reports.
One entry per **free** (`vary && time_varying`) fitted variable only; a scalar or a frozen variable
has no `scatter/variables/<name>` group at all. The five fields Phase 4.M added to `ScatterResult`
(each window's `data`, `sigma`, `mask`, `model` and `chi2`) are not written here, and this group is
unchanged by them; the readable file carries them (Section 6).

| Dataset | Type | Shape | Required |
|---|---|---|---|
| `scatter/m` | `Int64` | `(N_regions)` | only with `scatter` |
| `scatter/t_fine` | `Float64` | `(N_fine)`, s | yes |
| `scatter/coarse_bin` | `Int64` | `(N_fine)` | yes |
| `scatter/counts` | `Int64` | `(N_fine, N_channels)` | yes |
| `scatter/status` | `String` | `(N_fine)` | yes |
| `scatter/decrease` | `Float64` | `(N_fine)` | yes |
| `scatter/variables/<name>/values` | `Float64` | `(N_fine)`, the variable's own unit | yes, one group per free variable |
| `scatter/variables/<name>/near_bound` | `UInt8` | `(N_fine)` | yes |
| `scatter/variables/<name>/s_stat` | `Float64` | `(N_coarse)`, **never divided by `sqrt(m)`** | yes |
| `scatter/variables/<name>/n_near_bound` | `Int64` | `(N_coarse)` | yes |

**`stages/` group, inside the same `trust-result-3` (Phase 4.F, Step 4.F.1, spec D7).** Not a version
bump, in the style of `scan/` and `scatter/` above: written only when `write_result` is given the
`stages` keyword, which `fit(deck)` passes for a deck with `procedure = "staged"` (Section 4), so an
older `trust-result-3` file reads back exactly as before and `read_result`'s `stages` field is
`nothing` for it. The stages' own records sit under `stages/channels/<name>/`, never directly under
`stages/`, since a channel may be called `names` or `start`. A stage record carries `axis`,
`variables` and `dependents` in the same form as the file's own, so a reader of the top level reads a
stage the same way.

| Dataset | Type | Shape | Required |
|---|---|---|---|
| `stages/names` | `String` | `(N_channels)`, channel order | only with `stages` |
| `stages/start` | `Float64` | `(ntheta)`, the joint fit's start in `y` | yes |
| `stages/polish_decreases` | `Float64` | `(n_polish)`, `polish`'s Gauss–Newton decreases | yes |
| `stages/sources/variable`, `stages/sources/channel` | `String` | `(N_fitted)`, each fitted variable of the joint fit and the stage its start came from | yes |
| `stages/sequence` | `String` | `(N_channels)`, the order the stages ran in (Phase 4.I spec D24) | only when the deck gives `sequence` |
| `stages/channels/<name>/axis` | `Float64` | `(N_t)`, s, the stage's own fitted axis | yes, one group per channel |
| `stages/channels/<name>/theta` | `Float64` | `(ntheta_stage)`, the stage's minimizer in `y` | yes |
| `stages/channels/<name>/frozen` | `String` | `(k)`, the variables this stage froze at their `init` (may be empty) | yes |
| `stages/channels/<name>/held` | `String` | `(k)`, the variables this stage held at a series (`[fit.hold]`'s, or an earlier stage's), their values in its `variables/<v>/values` (Phase 4.I spec D24) | only when the stage held any |
| `stages/channels/<name>/chi2`, `objective`, `elapsed`, `near_bound_fraction` | `Float64` | scalar | yes |
| `stages/channels/<name>/npixels`, `iterations` | `Int64` | scalar | yes |
| `stages/channels/<name>/converged` | `UInt8` | scalar | yes |
| `stages/channels/<name>/status`, `termination`, `optimizer` | `String` | scalar | yes |
| `stages/channels/<name>/variables/<v>/values` | `Float64` | `(N_t)` or `(1)` | yes, one group per variable |
| `stages/channels/<name>/variables/<v>/vary`, `near_bound` | `UInt8` | scalar; `(N_t)` or `(1)` | yes |
| `stages/channels/<name>/dependents/<d>/values` | `Float64` | `(N_t)` | yes, one group per dependent |

**`read_trace` gains an `as` keyword** (`:arrays`, unchanged and default, or `:trace`, spec D35),
once the component registry (`conventions.md` 7.2) exists to look shape names up in; the trace
layout itself, `TRACE_LAYOUT_VERSION` and `read_streak`/`write_streak`/`write_trace` are
untouched.

**The time-bin integration (Phase 4.P).** An optional group, present only when the model was averaged over its windows:
`time_bin_integration/method` (`"midpoint"`), `time_bin_integration/substeps` (Int64), `time_bin_integration/starts` and
`time_bin_integration/ends` (the windows' edges, s, one per bin). The layout string does not change: a file without the group
is what it was, and an older reader ignores it.

**The spread across the scattering volume (Phase 4.Q).** An optional group, present only when the model had one:
`volume_gradient/samples` (Int64), `volume_gradient/leaves` (the SI paths of the spread leaves, such as `electrons.e.T`, in
the trace's row order), `volume_gradient/relative` (UInt8, 1 where the spread is a fraction of its leaf),
`volume_gradient/floor_T_eV` and `volume_gradient/floor_n_e_cm3` (Float64). The spreads' values are among `leaves/`, under
`volume_gradient.relative.<leaf>` or `volume_gradient.absolute.<leaf>`, and, when fitted, among `variables/`. The layout
string does not change.

## 4. The deck's channel form, and the pooled axis (Step 4.A.3b, D40)

**`trust-deck-2`, no further bump.** `read_deck` accepts two mutually exclusive forms of a deck.
**The shorthand** has a bare `[data]`, `[geometry]` and optional `[instrument]`, exactly as every
deck before chunk 7 -- the single-channel path is bitwise unchanged. **The channel form** has a
root-level `channels = ["epw", "iaw"]` array (the channel order) and a `[channel.<name>]` table
per name, each holding an optional `weight` (default `1.0`) and its own `data`, `geometry` and
`instrument`. Mixing the two forms is a loud error, and so is a top-level key `read_deck` does not
know (D40 item 1, Pitfall 9) -- a `[channel.epw]` table in a deck `read_deck` did not check for
would otherwise be silently ignored and the fit would run single-channel.

**The regions move to one shared `[[fit.regions]]`.** Two cameras average onto one time axis
([OQ-34](../../dev/open_questions.md#oq-34), D39), so the averaging windows are declared once,
under `[fit]`, rather than once per channel; a `regions` key left inside a `[data]` or
`[channel.<name>.data]` table is refused, naming its new home. Per-camera keys (`file`,
`t_shift_ns`/`t_shift_s`, `min_usable_fraction`) stay in each channel's own `data` table. **A region's
`nbins` follows the feature's speed** (Phase E's finding on real data; Phase 4.N spec D23), not the time
axis alone: choose it so that the feature moves by less than about 0.3 of its own width per bin, or a
fast-moving feature is smeared across the bin it is averaged into.

**The pooled axis.** With one channel the fitted axis is that channel's own averaged `t̄`
(`docs/derivations/` -- the averaging rule itself is unchanged, D14), bitwise identical to a deck
without a channel form. With two or more channels, each output bin's time is the **pooled mean**
of every channel's window mean, weighted by that channel's own window pixel count:

```
t̄_k = ( Σ_c |W_c,k| · t̄_c,k ) / ( Σ_c |W_c,k| )
```

with `|W_c,k|` read from each channel's own `regions_window_counts` meta key (Section 1 above).
Every channel's averaged streak is then rebuilt on this one pooled axis before the `Experiment`s
and the shared `ParameterSpec` are built, so that `FitProblem`'s `rtol = 1e-12` axis check holds
for every channel against the one shared trace. The cost, accepted at the design stage: each
channel's data are labelled with a time a few picoseconds from their own mean, inside a window
usually a hundred picoseconds or more wide.

**The result file's `channels/<name>` groups (Section 3 above) are keyed by this same channel
order and these same names** -- the shorthand's one channel is always named `"main"`; a
one-channel channel-form deck can name it anything the deck's `channels` list says.

`write_result`/`read_result` (`src/data/result.jl`) are this layout's readers and writers, on the
same footing as `write_streak`/`read_streak` and `write_trace`/`read_trace` above.

**The staged procedure** (Phase 4.F, Step 4.F.1, spec D3 to D7; [OQ-54](../../dev/open_questions.md#oq-54),
the user's decision of 2026-09-30). A channel-form deck with two or more channels may say

```toml
[optimizer]
procedure = "staged"

[optimizer.staged]
stage_procedure = "lbfgs"                 # default "noisy_descent_lbfgs"
joint_procedure = "levenberg_marquardt"   # the default
polish_tol = 1.0e-6                       # the default
start_from = { T_D = "iaw" }              # default: no entry
```

and `fit(deck)` then fits each channel alone, in `channels` order, from a single-channel deck derived
from this one (that channel's `data`, `geometry` and `instrument`, weight 1, `procedure =
stage_procedure`, every variable that reaches no part of that channel's model frozen at its
`init`); starts the joint problem from the stages' fitted values, by variable name, each fitted
variable from the first channel whose model it reaches unless `start_from` names another; runs
`joint_procedure` on the joint problem; and polishes to `polish_tol`. Each stage's record is written
under `stages/` (Section 3); the warnings and the result are the final fit's. `stage_procedure` and
`joint_procedure` take any value `procedure` itself takes except `"staged"`, and the option tables
`[optimizer.lbfgs]`, `[optimizer.levenberg_marquardt]` and `[optimizer.noisy_descent]` apply to
whichever stage runs that optimizer. `"staged"` on a shorthand deck or a one-channel deck is
refused by `read_deck`, as is an `[optimizer.staged]` table under any other procedure. A new key
inside `[optimizer]` is not a deck-version bump: `trust-deck-2` stays.

**`sequence` and `hold`** (Phase 4.I, Step 4.I.3, spec D22 to D24; [OQ-59](../../dev/open_questions.md#oq-59)
item 4): two more keys of `[optimizer.staged]`,

```toml
sequence = ["epw", "iaw"]                   # the order the stages run in, every channel once
hold = { iaw = ["logn", "T_e", "m_e"] }     # per later stage, the variables it holds
```

With `sequence` the stages run in that order. A stage holds each variable `hold` names for it at the
series the latest earlier stage of the sequence fitted (that stage's own values, by bin index, as the
joint start takes them); every other variable it fits that an earlier stage fitted starts from that
stage's series; and the joint fit starts each variable from the last stage of the sequence that fitted
it, unless `start_from` names a stage, which must fit it. Without `sequence` the stages are the
independent ones above, exactly. Refused by `read_deck`: a `sequence` that is not every channel once;
`hold` without `sequence`; a `hold` stage not in `sequence`; a held name that is not a variable a
stage fits (a fitted variable, not one `[fit.hold]` holds). Refused by `fit` before any stage runs: a
held variable that does not reach its stage's channel or that no earlier stage fits, and a
`start_from` stage that holds its variable. The result file records `stages/sequence` and each stage's
`held` list (Section 3). Not a deck-version bump.

**What a stage fits, and what `hold` cannot do** (Phase E's finding on real data; Phase 4.N spec D23). A
stage fits every variable that reaches its channel. A variable its channel cannot constrain (ions in an
EPW stage) drifts freely there, and a later stage starts from that drift. `hold` cannot hold a variable
in the first stage, since a stage holds only what an earlier one fitted. Run the stage that constrains
the variable first, or hold it deck-wide with `[fit.hold]`.

**The iteration cap** (Phase 4.I, Step 4.I.3, spec D25): `fit(deck)` warns once for each stage, and once
for the final fit, that stopped at its optimizer's iteration cap (`status` `:iterations`); a report, the
fit and the file unchanged.

**`progress`** (Phase 4.K, Step 4.K.1, spec D4 to D10; [OQ-61](../../dev/open_questions.md#oq-61)): a key
of `[optimizer.levenberg_marquardt]`, `[optimizer.lbfgs]` and `[optimizer.noisy_descent]`, an integer
≥ 0, default 0, filled into the effective deck wherever the deck gives the table:

```toml
[optimizer.levenberg_marquardt]
progress = 10

[optimizer.lbfgs]
progress = 10
```

With `progress = n > 0` the optimizer prints to stdout a header, a line at every recorded row whose
index is a multiple of n (the start included: every accepted step for `levenberg_marquardt`, every
iteration for `lbfgs`, every step for `noisy_descent`) and a final line, each flushed as it is written,
so a log redirected to a file shows the fit as it runs. On the Phase 4.K test fixture at `progress = 3`:

```
progress levenberg_marquardt: start npixels=320 ntheta=20 cap=2000 every=3 g_abstol=1.00e-08
progress levenberg_marquardt: it=0 chi2=1.00327e+08 chi2/n=313521.4498 R=0 obj=1.00327e+08 dchi2=+0.000e+00 rate=+0.000e+00 gmax=3.73e+06 nb=0/20 t=0.0s acc=0 rej=0 mu=1.59e+02
progress levenberg_marquardt: it=7 chi2=142053 chi2/n=443.9160 R=972.8 obj=142054 dchi2=-1.002e+08 rate=-3.339e+07 gmax=1.49e+05 nb=0/20 t=0.0s s/it=0.00 acc=3 rej=4 mu=6.04e+03
progress levenberg_marquardt: done status=x_tolerance converged=true it=13 chi2=1.78132e-24 chi2/n=0.0000 obj=1.79354e-24 t=0.0s
```

`it` is the row's iteration (for `levenberg_marquardt` the trial step's number, which skips the rejected
ones); `chi2`, `chi2/n` (over the pixel count), `R` and `obj` the row's; `dchi2` the change in χ² since
the row 20 rows earlier (or the first row) and `rate` that change per row; `gmax` the largest gradient
entry, which the optimizer's gradient stop compares with the header's `g_abstol`; `nb` the fitted
entries within `BOUND_PROXIMITY_TOL` of a bound; `t` the seconds since the fit started and `s/it` the
seconds per iteration; then `acc`, `rej` and the damping `mu` for `levenberg_marquardt`, or the best
objective so far and the step's noise for `noisy_descent`. The final line gives the result's status, χ²
and objective. A staged deck (above) prints `progress: stage "<name>"` before each stage whose optimizer
prints, and `progress: joint` before the joint fit. A negative value is refused by `read_deck`. The lines
change nothing about the fit: every result is the same, bitwise, with them on or off. Nothing is added to
the result file, and the key is not a version bump.

**`lm_rtol` and `lm_rtol_window`** (Phase 4.L, Step 4.L.1, spec D4 to D6; [OQ-62](../../dev/open_questions.md#oq-62)):
two keys of `[optimizer.levenberg_marquardt]` alone, the stall test:

```toml
[optimizer.levenberg_marquardt]
lm_rtol = 1e-6
lm_rtol_window = 50
```

With `lm_rtol > 0` the fit ends, converged, with status `lm_rtol` (`fit/status = "lm_rtol"` in the result
file) once the objective has moved by at most `lm_rtol` of itself over the last `lm_rtol_window` accepted
steps, so a fit that has reached a plateau ends there instead of running on to its `iterations` cap. The
window counts accepted steps, the trajectory's rows: on a fit with rejected steps it spans more iterations
than its value. Every other stop of `levenberg_marquardt` fires first, where it fires without the keys. A
tolerance of `1e-6` is the change the progress lines show, since they print the objective to six
significant figures: the fit stops when its printed objective has not moved over the window. `fit`'s
checks all run as before, and the `gn_decrease` warning still says whether the stopped point is a minimum.
Up to the row where it stops, the fit is the fit without the keys, bitwise. The defaults are `lm_rtol =
0.0` (off) and `lm_rtol_window = 50`, filled into the effective deck wherever the deck gives the table;
`read_deck` refuses an `lm_rtol` that is negative, `nan` or `inf`, and an `lm_rtol_window` below 1.
`fit/termination` is `"none"` for this stop, as for every `levenberg_marquardt` stop. Not a version bump:
the keys are new in an existing table, and `fit/status` is an existing dataset.

**`pixel_integration`** (Phase 4.F, Step 4.F.2, spec D12): an `[instrument]` or
`[channel.<name>.instrument]` key, `pixel_integration = { subsamples = N }`, a positive integer,
builds `PixelIntegration(subsamples = N)` (`instrument.md` Section 7). Without the key no
`PixelIntegration` is built, which is today's model; `subsamples = 1` builds one that is the same
model exactly. Also not a version bump.

**`tabulated_k_smearing`** (Phase 4.G, Step 4.G.1, spec D7): an `[instrument]` or
`[channel.<name>.instrument]` key, `tabulated_k_smearing = { offsets_deg = [...], weights = [...] }`,
two lists of one length: each node's angle relative to the geometry's `theta_deg`, strictly
increasing, and its weight, non-negative, not all zero, divided by their sum unless it is already one
to round-off. Builds `TabulatedKSmearing` (`instrument.md` Section 8); no entry may be a variable
reference. The two lists are kept in the effective deck, and so in the result file's `deck`; the
effect's `channels/<name>/effects/<k>` record holds its `type` alone, since it has no parameters. Also
not a version bump. An instrument table may not give it beside `k_smearing`: the two compose, so the
spectrum would be smeared twice, and `read_deck` refuses the pair (Phase 4.H, Step 4.H.0).

**`gain`** (Phase 4.H, Step 4.H.1, spec D7): a `[geometry]` or `[channel.<name>.geometry]` key, `gain
= "none" | "convective" | "weak"`, the convective gain of `gain.md` (Section 8), converted to the
`Experiment`'s `gain` symbol. Default `"none"`, which `read_deck` fills in, so the effective deck and the
result file's `deck` always carry it. A value other than `"none"` needs the probe's
`intensity_wcm2 | intensity_wm2` and `diameter_um | diameter_m` in the same geometry, and `read_deck`
refuses it without them, naming the missing key; like `k_model` it is a string and never a variable
reference. Not a version bump, and the result file gains nothing: the gain is in the `deck` record.

**`[fit.start]` and `[fit.hold]`** (Phase 4.I, Step 4.I.1, spec D8; [OQ-59](../../dev/open_questions.md#oq-59)
items 2 and 3): two tables of one form under `[fit]`,

```toml
[fit.start]
file = "runs/start/epw_old.jld2"          # a trust-result-3 result, or a trust-start-1 file (Section 5)
variables = ["logn", "T_e", "m_e"]

[fit.hold]
file = "runs/start/epw_old.jld2"
variables = ["logn", "T_e", "m_e"]
```

`[fit.start]` starts the named fitted variables from the file's series, the rest from their `init`;
`[fit.hold]` holds the named variables at the file's series, so they are not fitted
(`FittedVariable.held`, `parameters.md` Section 6). `file` is opened as `data.file` is, relative to
the working directory, and told apart by its `layout_version`. A time-varying variable takes the
file's series interpolated linearly in time onto its own bins of the fitted axis (exactly the file's
value at a bin whose time is one of the file's), a one-value entry at every bin; a scalar variable
takes a one-value entry. **Refused** by `read_deck`: a table that is not `{ file, variables }`, a
name that is not a fitted variable (declared, `vary = true`) or that is named twice, a name in both
tables, and, on a staged deck, a held name in `start_from`. **Refused** by `build_problem`: a file of
another layout, a name the file does not hold, a unit (`variables/<name>/unit`) other than the
deck's binding keyword when both are given, a series for a scalar variable, a bin outside the file's
time range (a series is never extrapolated), and a value on or outside the variable's bounds (never
clamped). Both tables are kept in the effective deck; the stage decks of a staged fit inherit them;
`slice_scatter` ignores `[fit.start]` and refuses `[fit.hold]`. New keys in `[fit]`, so not a
deck-version bump.

**`[fit.volume_gradient]`** (Phase 4.Q; `volume_gradient.md`): the spread of plasma values across the scattering volume.

```toml
[fit.volume_gradient]
enabled = true            # default true when the table is present
samples = 9               # an integer >= 1, default 9
floor_T_eV = 1.0          # > 0, default 1.0
floor_n_e_cm3 = 1.0e16    # > 0, default 1.0e16

[fit.volume_gradient.spread]
n_e_cm3            = { value = "dn", relative = true }
"electrons.e.T_eV" = 0.1                                  # short for { value = 0.1, relative = true }
"ions.D.u_kms"     = { value = 30.0, relative = false }
```

The keys of `spread` are those `[plasma]` uses, whole and in quotes: `n_e_cm3`, `n_e_m3`, or `electrons.<name>.` or
`ions.<name>.` followed by `T_eV`, `T_keV`, `u_kms` or `u_ms`. `value` is a number or the name of a fitted variable or a
dependent; an inline table gives both `value` and `relative`. **Refused** by `read_deck`: a key that is not such a leaf, a
species `[plasma]` does not have, one leaf under two keys, a relative spread of a flow, a number that is not finite or, if
relative, not inside (-1, 1), and an enabled table with no spread. With `enabled = false` the table is validated and not
used. The table with its defaults filled in is in the effective deck. A variable on a relative spread needs bounds inside
(-1, 1). New keys in `[fit]`, so not a deck-version bump.

## 5. The start layout, `trust-start-1` (Phase 4.I, Step 4.I.1, spec D5)

A time axis and one series per variable name, the file a deck's `[fit.start]` or `[fit.hold]` may
name beside an `trust-result-3` result (Section 4). Written by `write_start(path; axis_s | axis_ns,
values, units = Dict{String,String}(), source = "")` and read by `read_start(path)`, so that a fit
made elsewhere reaches a deck through a script that calls the package, and the package reads no
foreign format.

| Dataset | Type | Shape | Required |
|---|---|---|---|
| `layout_version` | `String` | scalar, `"trust-start-1"` | yes |
| `meta/source` | `String` | free text | yes (`write_start` writes `"-"` when not given, `""` before Phase 4.N; `read_start` reads `"-"`, `""` or a missing one as `""`) |
| `axis` | `Float64` | `(N)`, **s**, strictly increasing | yes |
| `variables/<name>/values` | `Float64` | `(N)`, or `(1)` for a value that holds at every time | yes, one group per variable, at least one |
| `variables/<name>/unit` | `String` | scalar, the boundary keyword the values are in, e.g. `"T_eV"`; `"-"` for one given empty (Phase 4.N), read back as `""` | no |

**The values are in the deck variable's own unit**: a variable carries no unit and takes its
binding's (`conventions.md` 7.6), so `logn`, bound through `ne_cm3 = "10^logn"`, is log₁₀ of n_e in
cm⁻³ and `T_e`, bound through `T_eV`, is in eV. A `unit` is optional and checked: a deck binding the
variable through another keyword (`T_keV`) refuses the file. **The axis is in s**, as the result
layout's is, whichever of `axis_s` and `axis_ns` `write_start` was given; `read_start` returns `(;
layout_version, source, axis, values, units)`, `values` a `Dict{String,Vector{Float64}}` and `units`
holding only the names the file gives one. `write_start` refuses an axis that is empty, not finite or
not strictly increasing, a name that is not a valid variable name or given twice, a series of the
wrong length or with a non-finite value, and a unit for a name `values` does not give; `read_start`
refuses another `layout_version`, a missing `axis` or `variables`, and a series of the wrong length.
The round trip is bitwise.

### An untested h5py snippet

No Python is available on this machine to run this; it documents the intended read of a file
`write_start` wrote, marked untested, as Section 1's does. A file is written with `write_start`
from Julia: whether `read_start` reads a file h5py wrote is not established, so a conversion from
another code is a Julia script that reads the other format and calls `write_start`.

```python
import h5py
with h5py.File("start.jld2", "r") as f:
    assert f["layout_version"][()].decode() == "trust-start-1"
    axis_s = f["axis"][:]                          # shape (N,), s
    Te = f["variables/T_e/values"][:]              # shape (N,) or (1,)
    unit = f["variables/T_e/unit"][()].decode() if "unit" in f["variables/T_e"] else ""
```

## 6. The readable layout, `trust-readable-2` (Phase 4.M, Step 4.M.1, spec D5; Phase 4.N, Step 4.N.1, spec D7)

One fit, written to be read directly from Python or any HDF5 reader
([OQ-63](../../dev/open_questions.md#oq-63)): the time and wavelength axes in ns and nm, per channel
the data, σ, model and mask the fit was made against with the χ² of each bin, every fitted variable
and dependent in its deck unit, and, when given, the Laplace σ and the per-slice scatter's windows
with their per-bin quantiles. **`trust-readable-2` since Phase 4.N** ([OQ-64](../../dev/open_questions.md#oq-64)
item 4): `scatter/p16/<name>`, `scatter/median/<name>`, `scatter/p84/<name>` and `scatter/held/<name>`
joined the scatter group, and nothing else changed; `trust-readable-1` (Phase 4.M) is the same layout
without them.
**`fit(deck)` writes it as `<output.dir>/readable.h5`**, after `result.jld2` and
`effective_deck.toml`, with `source = "fit"`, the effective deck's text and `fit/gn_decrease`, unless
the deck switches it off (a new key in an existing table, so not a deck-version bump; the effective
deck carries it, `true` by default):

```toml
[output]
dir = "runs/my_fit"
readable = false   # default true: readable.h5 is written beside result.jld2
```

A script writes the same file with `write_readable(path, result, problem; deck = nothing, laplace =
nothing, scatter = nothing)`, `problem` the one `result` was fitted from or one rebuilt from the same
deck (its channel names, time axis, `ntheta` and image sizes must match `result`'s); **each call
rewrites the whole file**. After a deck fit, the call that adds the Laplace σ and the scatter is

```julia
deck = read_deck("my_fit.toml")
result = fit(deck)
problem, _, _ = TRUST.build_problem(deck)
pol = polish(problem, result)
lap = laplace(problem, pol.result.theta)
sc = slice_scatter(deck, pol.result)          # a deck with [[fit.regions]]; intervals and holds as they are
dir = deck.sections["output"]["dir"]
write_readable(joinpath(dir, "readable.h5"), pol.result, problem;
    deck = read(joinpath(dir, "effective_deck.toml"), String), laplace = lap, scatter = sc)
```

| Dataset | Type | Shape | Written |
|---|---|---|---|
| `layout_version` | `String` | scalar, `"trust-readable-2"` | always |
| `README` | `String` | scalar: what the file holds, its orientation and its units | always |
| `source` | `String` | `"fit"` or `"write_readable"` | always |
| `deck` | `String` | the effective deck's TOML text | when given and not empty (`fit(deck)` always gives it) |
| `t_ns` | `Float64` | `(N_t)`, the fitted bins' centres, ns | always |
| `bin_lo_ns`, `bin_hi_ns` | `Float64` | `(N_t)`, each bin's averaging window, ns; equal to `t_ns` when the data were not averaged | always |
| `channels/<name>/lambda_nm` | `Float64` | `(N_λ,c)`, nm | one group per channel, `main` for a shorthand deck |
| `channels/<name>/data`, `sigma`, `model` | `Float64` | `(N_λ,c, N_t)`, every pixel | yes |
| `channels/<name>/mask` | `UInt8` | `(N_λ,c, N_t)`, `1` where the pixel was fitted | yes |
| `channels/<name>/chi2` | `Float64` | `(N_t)`, per bin over the fitted pixels | yes |
| `channels/<name>/npixels` | `Int64` | `(N_t)`, the fitted pixels per bin | yes |
| `channels/<name>/chi2_total` | `Float64` | scalar, the sum of `chi2`: the channel's unweighted χ² | yes |
| `channels/<name>/weight` | `Float64` | scalar, the channel's weight | yes |
| `params/<name>` | `Float64` | `(N_t)`, or scalar for a scalar variable; the deck unit; `NaN` outside the variable's interval | one per variable and per dependent |
| `units/<name>` | `String` | scalar, never empty (`"-"` for no unit) | yes |
| `flags/<name>` | `String` | `(N_t)`, or scalar for a scalar variable | yes |
| `fit/chi2`, `chi2_per_n`, `R`, `objective` | `Float64` | scalar | always |
| `fit/status`, `termination` | `String` | scalar | always |
| `fit/converged` | `UInt8` | scalar | always |
| `fit/iterations`, `npixels`, `ntheta` | `Int64` | scalar | always |
| `fit/gn_decrease` | `Float64` | scalar | from `fit(deck)`, or from `write_readable` with `laplace` |
| `laplace/decrease` | `Float64` | scalar | only with `laplace` |
| `laplace/sigma/<name>`, `sigma_samp/<name>` | `Float64` | as `params/<name>`, raw, `NaN` where the entry was left out | one per fitted variable |
| `laplace/near_bound/<name>` | `UInt8` | as `params/<name>` | yes |
| `scatter/t_ns` | `Float64` | `(N_w)`, the fine windows' centres, ns | only with `scatter` |
| `scatter/bin` | `Int64` | `(N_w)`, the fitted bin each window lies in | yes |
| `scatter/status` | `String` | `(N_w)` | yes |
| `scatter/decrease`, `chi2` | `Float64` | `(N_w)`, each window's own | yes |
| `scatter/params/<name>` | `Float64` | `(N_w)`, the deck unit; `NaN` in a window whose bin the variable's interval leaves out | one per free time-varying variable |
| `scatter/near_bound/<name>` | `UInt8` | `(N_w)` | yes |
| `scatter/sigma_stat/<name>` | `Float64` | `(N_t)`, **never divided by `sqrt(m)`**; `NaN` for a bin the interval leaves out | yes |
| `scatter/p16/<name>`, `median/<name>`, `p84/<name>` | `Float64` | `(N_t)`, the 16th, 50th and 84th percentiles of the bin's windows' values (type 7), the deck unit; `NaN` for a bin the interval leaves out | yes (`trust-readable-2`) |
| `scatter/held/<name>` | `Float64` | `(N_w)`, the value each window held the variable at, the deck unit; `NaN` in a window whose bin the interval leaves out | one per `[fit.hold]` variable (`trust-readable-2`) |
| `scatter/channels/<name>/data`, `sigma`, `model` | `Float64` | `(N_λ,c, N_w)` | one group per channel |
| `scatter/channels/<name>/mask` | `UInt8` | `(N_λ,c, N_w)` | yes |

**The orientation** is Section 1's: arrays are written in Julia's column-major order, wavelength
first, so h5py reads `(N_t, N_λ)`, **one row per time bin**, and the file's own `README` says so.
One layout serves single-channel and joint fits: every channel's arrays sit under
`channels/<name>/` and nothing is repeated at the top level.

**The units.** The parameters are not converted: `params/<name>` is `FitResult.values[name]`, which
already holds each variable in the unit of the key it is bound through (Phase 3 spec D26), so a fit
of `logn` bound through `n_e_cm3 = "ne"`, `ne = "10^logn"` reads `logn` as written and `ne` in cm⁻³.
The axes are converted from SI by the package's converters (`t_from_si`, `lambda_from_si`). **`units/<name>`**
is the `unit_key` of the name's first binding, to a plasma leaf or an effect parameter alike
(`"T_eV"`, `"n_e_cm3"`, `"u_kms"`, `"fwhm_nm"`, `"lambda_offset_nm"`), and **`"-"`** for a
dimensionless target, a key already in SI (`u_ms`, `n_e_m3`, `mass_kg`: factor one) or a name bound
to nothing (a dependent only other dependents read). The result file's `variables/<name>/unit` names
leaf bindings only, so the two differ for a variable bound to an effect parameter.

**No scalar string in the file is empty** (the user's choice of 2026-10-14, Phase 4.M spec D4 U4):
h5py 3.9 cannot read an empty scalar string as JLD2 writes it (`H5Tget_size` fails on its zero-size
type), so a unit with no name is `"-"`, an empty `deck` text is not written, and the only empty strings
are elements of a `flags` array (a variable-length string array, which h5py reads). The result file's
own `variables/<name>/unit = ""` had the same defect; since Phase 4.N (Step 4.N.2) it is written `"-"`
too, as is every empty scalar string of every layout (Section 1).

**The χ² per bin** is computed once, over the problem's fitted pixels, `((model − data)/σ)²` summed
down each column; `chi2_total` is its sum, the channel's unweighted χ² (the result file's
`channels/<name>/chi2`, to rounding). `fit/chi2` is the weighted total over channels, as in the
result file, and `fit/chi2_per_n` is `fit/chi2 / fit/npixels`: **the scaled Laplace σ is
`laplace/sigma/<name> * sqrt(fit/chi2_per_n)`**; the file stores the raw σ and commits to no
reporting rule.

**The flags**: `"F"` fitted; `"H"` not fitted (held at a `[fit.hold]` series, or frozen at its `init`
with `vary = false`); `"B"` fitted and ended within `BOUND_PROXIMITY_TOL` of a bound, so a value on
its bound and not a measurement; `"D"` a dependent; `""` wherever `params` is `NaN` (outside the
variable's interval).

**The bin windows** come from the averaging that made the data (`average_regions`'s `regions_starts`,
`regions_ends` and `regions_nbins`, Section 1), computed as it computes them, when those windows
count exactly the fitted bins; otherwise (data never averaged, or a prepared averaged file cropped by
`t_range_ns`) both equal `t_ns`.

**The scatter's windows** are `slice_scatter`'s: each fine window's averaged data, σ and mask as its
one-bin fit saw them, and its model at that fit's polished solution, with no temporal IRF (a one-bin
window cannot carry one). `scatter/chi2` is each window's weighted χ². `ScatterResult` keeps them
since Phase 4.M; the result file's `scatter/` group does not write them and is unchanged. **Since
`trust-readable-2`** the group also holds, per fitted bin and free variable, the median and the 16th and
84th percentiles of the bin's windows' values (`p16`, `median`, `p84`; Hyndman and Fan's type 7,
`Statistics.quantile`'s and numpy's default, over every window whatever its `status`, so a reader who
filters by `scatter/status` recomputes them), and, per window and held variable, the value the window
held it at (`held`: the `[fit.hold]` series at the window's averaged time, or the bin's held value where
the window lies beyond the file's time range; `docs/derivations/uncertainty.md` Section 9.5). A variable
with an interval is fitted only in the windows of its interval's bins and frozen at its `init` in the
others, where its window values, quantiles and `sigma_stat` are `NaN`. The result file writes none of
them.

**What it is not.** Not a round trip: nothing in the package reads it, and `result.jld2` stays the
record of a fit; `leaves/`, `fit/theta`, the trajectory, `effects/*`, the stages, the calibration
scan and the covariance matrices are only there. Its own family: a change to it bumps
`trust-readable-<n>`, never `trust-result-3`. `[output] readable = false` writes nothing, and removes a
`readable.h5` an earlier run left in the directory (Phase 4.L spec D9, [OQ-62](../../dev/open_questions.md#oq-62)
item 8), so the directory never holds a companion older than its `result.jld2`.

### An h5py snippet

Checked on 2026-10-14 with h5py 3.9.0 against files the package wrote (Phase 4.M spec D23): every
dataset reads, each channel's `data` as `(N_t, N_λ)`, and χ² recomputed with numpy from `data`, `model`,
`sigma` and `mask` equals `chi2` to within 4e-16, relative.

```python
import h5py
with h5py.File("readable.h5", "r") as f:
    lam = f["channels/main/lambda_nm"][:]   # (N_λ,), nm
    spectrum = f["channels/main/data"][5]   # time bin 5's spectrum, against lam
    Te = f["params/T_e"][:]                 # (N_t,), in the unit f["units/T_e"][()].decode()
```

**The time-bin integration (Phase 4.P).** `time_bin_integration/method` and `/substeps`, and two more lines of `README`, only
when the model was averaged over its windows, which are the file's own `bin_lo_ns` and `bin_hi_ns`. The layout string does not
change.

**The spread across the scattering volume (Phase 4.Q).** `volume_gradient/samples`, `/leaves`, `/relative`, `/floor_T_eV` and
`/floor_n_e_cm3`, as in the result file (Section 3), and more lines of `README` after the integration's, only when the model
had a spread. The layout string does not change.

## 7. The rename of 2026-10-18 and the `otis-` alias

The package was named OTIS until 2026-10-18 (Level 1 rename decisions D1 to D4). Three things follow
for the layouts.

**The strings are renamed in every spelling (D2).** The six current layouts read `trust-streak-1`,
`trust-trace-2`, `trust-result-3`, `trust-deck-2`, `trust-start-1` and `trust-readable-2`; no number
changed, and the historical layouts mentioned in this note (`trust-trace-1`, `trust-result-2` and so
on) are spelled the same way, because the history is of the layouts and not of the name.

**Readers accept the old spelling for the same number (D3).** One helper, `_canonical_version(v)` in
`src/data/io.jl` (not exported), returns a string that begins `"otis-"` with that prefix replaced by
`"trust-"`, and anything else, `nothing` included, unchanged. It is applied as soon as the value is read,
before the comparison, the error message and any returned `layout_version`, at exactly six sites:
`read_streak`, `read_trace`, `read_result`, `read_start`, the `[fit.start]` file dispatch
(`_read_series_file`) and `read_deck` (for `deck_version`). So an `otis-streak-1` file reads, its
`layout_version` is reported as `trust-streak-1`, and an `otis-streak-0` file is refused naming
`trust-streak-0`. An old deck reads back with `deck_version == "trust-deck-2"`. No file stores a Julia
struct, so no old file names an `OTIS.` type and none needs more than the string.

**Writers emit only the new spelling (D4).** `write_streak`, `write_trace`, `write_result`,
`write_start`, `write_readable` and `effective_deck` never write `otis-`.

**The metadata key.** `meta/otis_version` in an old file is simply an unrecognized key (a streak file's
`meta/*` entries all read back as ordinary `StreakData.meta` entries, so it appears there as
`"otis_version"`): the files now write `meta/trust_version`, no reader looks for either, and
`_RESERVED_META_KEYS` only governs what a *writer* may not overwrite from a `StreakData.meta` entry.
