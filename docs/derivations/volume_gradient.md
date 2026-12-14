# A spread of plasma values across the scattering volume

> **Front matter (Phase 4.Q, 2026-12).** Linux, Julia 1.13.1; ForwardDiff 1.4.5. Written alongside
> `src/instrument/volume_gradient.jl`.

The light collected for one spectrum comes from a volume, and the plasma need not be the same across it. The model
without this option is the spectrum of one plasma a time bin. Where the density, a temperature or the flow differs across
the volume, the data are the sum of the spectra of those plasmas, broader than any one of them, and a fit of one plasma
pays for the difference with its parameters. `VolumeGradient` averages the model over a spread of values.

## 1. The model

Let `n` be the sample count. One coordinate `s` runs across the scattering volume and every spread leaf shares it:

```
s_q = -1 + (2q - 1)/n,   q = 1 … n
x_q = x (1 + d s_q)      a relative spread d (dimensionless)
x_q = x + d s_q          an absolute spread d (SI)
P[:, j] = (1/n) Σ_q S(p_q)
```

`x` is the leaf's value in the plasma at bin `j`, `d` its spread at that bin, `p_q` that plasma with every spread leaf at
its `x_q`, and `S(p)` what the per-bin kernel computes for one plasma, every in-kernel effect, the prefactor and the gain
included. A species' density is recomputed from its fraction when `n_e` changes. The `n` points are equally weighted and
sit at the midpoints of `n` equal parts of the volume, so they sample a linear gradient across it.

The spatial average is the outermost loop, outside every in-kernel effect's own samples. The instrument chain (spectral
response, sensitivity, backgrounds) acts once, on `P`. `d` may be negative. A leaf need not be one the trace tabulates to
be spread: `x` is then the template's.

A spread's values are rows of the trace, at `volume_gradient.relative.<leaf>` or `volume_gradient.absolute.<leaf>`, so a
spread can be fixed, fitted as one number, or fitted per bin, like any other leaf. A relative spread must lie inside
(-1, 1). A flow can only have an absolute spread, since its value can be zero.

With a time-bin integration (`time_bin_integration.md`) the same average is taken at each of its nodes: the leaf's row
and the spread's row are both interpolated to the node, and then multiplied or added.

## 2. The floor

An absolute spread of a temperature or of `n_e` can carry a sample to zero or below. Each has a floor `ε`, by default
1 eV for every temperature and 1e16 cm⁻³ for the density. For a leaf of value `x` with spread `d` (all SI):

```
if x - |d| >= ε :   x_q = x + d s_q
otherwise       :   lo = min(x, ε),   hi = x + |d|
                    x_q = lo + (hi - lo)(1 + sgn(d) s_q)/2        sgn(d) = -1 for d < 0, else +1
```

The samples are then equally spaced over `[lo, hi]` in place of `[x - |d|, x + |d|]`. They are not clipped one by one,
which would pile several of them on the floor: three samples at `x = 50`, `d = 80`, `ε = 1` eV are 22.5, 65.5 and 108.5.
`min(x, ε)` keeps a zero spread equal to no spread for a leaf that is itself below the floor. The two branches meet at
`x - |d| = ε`, where the model is continuous and its derivative is not. With a time-bin integration the rule is applied
at each node. A relative spread and a spread of a flow have no floor.

**On the floor the spread and the value cannot be told apart.** With `lo = ε` the samples depend on `x` and `d` only
through `x + |d|`: a temperature of 30 eV with a spread of 40 eV and one of 35 eV with a spread of 35 eV both give samples
from 1 to 70 eV, and so the same spectrum. A fit that varies both there has a flat direction. The package warns, before a
deck's fit when the bounds allow it and after the fit when the result is there (Section 6).

## 3. What leaves the model unchanged

- At `n = 1` there is one sample, at `s = 0`, and the model is the one spectrum of the plasma.
- Every spread with its sign flipped gives the same model: the same plasmas, in the opposite order. Flipping only some of
  them does not, since the leaves share one coordinate.
- A model with one spread alone is even in it, so its derivative with respect to that spread vanishes at zero.
- A line that the spread moves linearly, by `D` to each side of its place, keeps its integral and its centroid and gains
  `D² (1 - 1/n²)/3` in variance.
- A half-range of `√3 σ` has the variance of a normal distribution of width `σ`.

## 4. The quadrature

The error of `n` points falls as `1/n²`. Below, the largest error over all pixels against `n = 65`, in σ of a pixel (600
wavelengths, 32 bins), on a warm electron plasma wave (EPW), a cold and narrow one, and a two-ion acoustic feature (IAW),
with a relative density spread:

| n | EPW, n_e 0.1 | narrow EPW, n_e 0.1 | narrow EPW, n_e 0.3 | IAW, n_e 0.1 |
|---|---|---|---|---|
| 1 | 0.170 | 23.1 | 78.6 | 0.0365 |
| 5 | 6.7e-3 | 0.593 | 4.74 | 1.5e-3 |
| 9 | 2.0e-3 | 0.178 | 1.39 | 4.4e-4 |
| 17 | 5.4e-4 | 0.0471 | 0.350 | 1.2e-4 |
| 33 | 1.1e-4 | 0.0100 | 0.0729 | 2.5e-5 |

The row `n = 1` is what leaving the spread out costs. A narrow line swept by more than its width needs more points than a
broad one; the default is 9. The cost is about `n` times the spectrum evaluations.

## 5. How well a spread is determined

A spread widens the spectrum, and so do a temperature, a flow spread and the instrument. How well it is told apart from
them depends on the shape of the feature. A 10 % density spread, fitted as one number, was known to 0.0003 on a narrow
peak and to 0.011 to 0.025 on a warm, broad one. Fitted per bin it is weaker still, and on a broad feature it may not be
useful at all. Look at the spread's uncertainty (`laplace`) before believing its value.

## 6. How to fit a spread

In a deck:

```toml
[fit.volume_gradient]
samples = 9
floor_T_eV = 1.0          # under an absolute spread of a temperature
floor_n_e_cm3 = 1.0e16    # under an absolute spread of the density

[fit.volume_gradient.spread]
n_e_cm3            = { value = "dn", relative = true }
"electrons.e.T_eV" = 0.1                                  # short for { value = 0.1, relative = true }
"ions.D.u_kms"     = { value = 30.0, relative = false }
```

A leaf's whole key goes in quotes. `value` is a number or the name of a fitted variable or a dependent. In Julia, give
the trace the rows and `Experiment` a `VolumeGradient(trace)`.

1. **Fit without the spread first**, and start the fit with it from that result (`[fit.start]`). On the example
   (`examples/density_gradient.toml`), starting everything from constants with the spread free ended far from the truth
   each time it was tried. `read_deck` warns when a spread is a fitted variable and the deck has no `[fit.start]`.
2. **Prefer a relative spread for a temperature or the density**, with bounds such as (0, 0.9): it keeps every sample
   positive and never meets the floor. On the floor an absolute spread and its value cannot be told apart, and the package
   warns.
3. **Bound one fitted spread at zero from below**, since all signs flipped is the same model, and **start it well above
   zero**, where its derivative is not small.
4. **It may be weakly determined** (Section 5).
5. **With `enabled = false`, set `vary = false` on a variable only the table uses**: nothing else depends on it, and the
   fit's minimum check then says it cannot be computed.

**From `gradient_smearing`.** The key is gone, and a deck that gives it is refused. A width `σ` on a temperature or a flow
becomes an absolute spread of `√3 σ`, and a logarithmic width `σ` on the density a relative one of about `√3 σ`, for `σ`
well below 0.5. The two have equal variance and not equal shape, so a fit's numbers move a little.

## 7. What the model leaves out

- The weight across the volume is uniform. A collection efficiency or a probe intensity that varies across it is not
  modelled.
- There is one coordinate. Every spread varies together, in step or against each other by their signs; two independent
  gradients cannot be described.
- A species' fraction, an ion's charge and a shape parameter cannot be spread.
- The convective gain weights the scattering volume in its own way (`gain.md`, Section 7), and that weighting is not
  reconciled with this one.
