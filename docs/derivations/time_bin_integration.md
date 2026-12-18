# The model averaged over each time window

> **Front matter (Phase 4.P, 2026-12).** Linux, Julia 1.13.1; ForwardDiff 1.4.5. Written alongside
> `src/instrument/integration.jl`.

A deck with `[[fit.regions]]` averages the data's source columns over each time window and fits one spectrum per window.
Without this option the model is the spectrum at the window's one fitted time. Where the spectrum moves inside a window,
the averaged data are broader than any instantaneous spectrum, and the fit pays for the difference with the plasma
parameters. `TimeBinIntegration` averages the model over the window too.

## 1. The model

The fitted axis is `t̄_1 < … < t̄_n` (s). Window `k` is `[a_k, b_k]` with `a_k ≤ t̄_k ≤ b_k`, the edges `average_regions` used:
a region `[lo, hi]` of `n_r` bins has `h = (hi − lo)/n_r`, `a = lo + (k − 1)h`, `b = lo + kh`, and its last `b` is `hi`. The
edges are in the fitted axis's frame, so no channel's time shift is applied to them.

With `N` sub-nodes,

```
t_km = a_k + (m − ½)(b_k − a_k)/N,   m = 1 … N
P̄[:, k] = (1/N) Σ_m S(p(t_km))
M = B + g .* (K_λ P̄)
```

where `S(p)` is what the per-bin kernel computes for one plasma, every in-kernel effect, the prefactor and the gain included.
The spectral response, the sensitivity with a per-bin amplitude, and the backgrounds act once, on the average.

The plasma at a node comes from the trace's values `v[r, j]` (SI, after the transform, the holds and the dependents): for
`t̄_j ≤ t < t̄_{j+1}` and `f = (t − t̄_j)/(t̄_{j+1} − t̄_j)`,

```
v(t) = (1 − f) v[r, j] + f v[r, j+1]
```

held at `v[r, 1]` before `t̄_1` and at `v[r, n]` after `t̄_n`. Where a region ends before the next begins there is a gap, and the
values are not interpolated across it: each side keeps its own bin's. Two regions that meet exactly are interpolated across,
and so is the edge of a named interval. The density is interpolated linearly, not its logarithm, whatever form it is fitted in.

## 2. What to expect of it

**`N = 1` is not "off".** Its node is the window's geometric midpoint; the fitted axis is the mean time of the source columns.

**The quadrature.** The midpoint rule's error falls as `1/N²` once the nodes resolve the peak's travel. The interpolated history
has a kink at `t̄_k`, so an odd `N`, whose middle node falls near it, can be worse than the even `N` below it. Largest error over
all pixels against `N = 80`, in σ of an averaged pixel (600 wavelengths, 32 windows of 0.1 ns; the sweep is the peak's travel
inside its worst window in its own full widths at half maximum):

| N | EPW, 0.55 widths | EPW, 0.58 | EPW, 1.03 | EPW, 1.53 | IAW, 1.21 |
|---|---|---|---|---|---|
| off | 1.10 | 5.62 | 14.3 | 24.1 | 2.87 |
| 5 | 0.044 | 0.17 | 0.33 | 0.62 | 0.11 |
| 10 | 0.0029 | 0.040 | 0.084 | 0.11 | 0.024 |
| 16 | 0.0011 | 0.015 | 0.032 | 0.044 | 0.0092 |
| 40 | 0.00014 | 0.0019 | 0.0040 | 0.0055 | 0.0012 |

The default is 40. The cost of a forward model or a Jacobian is close to proportional to `N`.

**A moving line.** A line that crosses a window at constant speed, sweeping `D` in wavelength from edge to edge, keeps its
integral and its centroid and gains the variance `D²(1 − 1/N²)/12`.

**The end bins.** The first half of the first window and the last half of the last are held at one value, so a parameter with a
slope `s` there is fitted about `s h/8` off, `h` the window's width, to make up the average. On the example (a temperature rising
at 60 eV/ns) the two end bins read about 0.9 eV off with the integration and 0.02 eV without.

**The interpolation's own limit.** A history that bends inside one window is not linear between bins. The fitted density then
differs from the truth at `t̄_k` by a part of the second difference, with the integration or without.

## 3. The derivative

`P̄[:, k]` depends on the bins `k − 1`, `k`, `k + 1` alone, and on every scalar in the kernel. The interpolation is linear in the
rows, so the spectrum is differentiated once per node, with respect to the rows, and never with respect to θ:

1. Per bin, `R_j = ∂v[:, j]/∂θ_j`, through the transform and the dependents, no spectrum. Its columns are the bin's own entries
   and the kernel globals.
2. Per node, one dual pass, `D = ∂S/∂v`, seeded on the bound rows and on the bound in-kernel effect parameters.
3. Per window, `A_{k,−}, A_{k,0}, A_{k,+} = (1/N) Σ_m w_m D_m`, `w_m` the node's weight on the bin before, the window's own and the
   bin after (`1 − f` and `f`). An in-kernel parameter has weight one at every node.
4. `∂P̄[:, k]/∂θ_{k−1} = A_{k,−} R_{k−1}`, and likewise for `k` and `k + 1`; a kernel global's column is the sum of the three
   products and its in-kernel share.

**The width of one pass, and the rows left out** (Phase O, Step O.7). The dual pass of step 2 takes its rows and in-kernel
parameters `Ns` at a time, `min(Ns, 3·chunk)`, 24 by default: three times as wide as a sweep of the plain Jacobian, since the
work of the pass is the spectrum, evaluated once a sweep, and not the bookkeeping of the derivatives. `_window_leaves` gives it
the rows of the trace without those that nothing fitted can move: a row stays where its variable is fitted, or its dependent reads
a fitted variable; the in-kernel parameters are never dropped. The rule reads what the deck binds and never a value of a
derivative, since one that is zero at this θ may not be at the next. **A row of a shape's parameter (a super-Gaussian's exponent)
or of an ion's charge stays whether it is fitted or held**: in two places the package chooses between two formulas by whether
all the derivatives of a number are zero (the super-Gaussian looks at its exponent that way, the division by an ion's charge at
the charge); the two agree to rounding, not to the bit, so without the row the other rows would change formula. This is
the one case in which a Jacobian is not `===` to the one a narrower sweep gives: where the deck binds an exponent or a charge,
fitted or held, beside more than eight rows and parameters, the two agree to 1e-13 of the largest entry of their block (WJ13 reads
at most 2e-16).

Seeding each node on the entries of both neighbouring bins gives the same numbers. With six fitted rows it took 1.8 to 2.0 times
as long, with three 0.8 to 1.2 (600 wavelengths, 32 windows, `N` = 10).

In `jvp!` and `jtvp!` the neighbours' blocks stand beside the bin's own, before `K_λ`. The chain globals and the per-bin amplitude
keep their closed forms with `P̄` for `P`.

**The Gauss–Newton diagonal.** With no temporal response (the two cannot stand together) window `k`'s rows are column `k`'s alone. A
bin's entry reaches a window through one block only, so its contributions from its three windows are squares of different rows
and add. A kernel global's column over a window is summed over the three products before it is squared.

## 4. Why not beside a temporal response

The detector's time response acts on the light as it arrives, before the source columns are averaged: `K_t` would have to act on
the model at the nodes, not on the averaged columns. That is not built, so `Experiment` and the deck refuse the pair.
