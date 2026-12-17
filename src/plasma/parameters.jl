# Per-species derived quantities: thermal speed, plasma frequency, Debye length, the
# dimensionless scattering parameter alpha and phase velocity xi, and f_lab. All SI in, SI or
# dimensionless out. conventions.md 1.4, 1.6.

"""
    thermal_speed(sp) -> FT

The thermal speed `v_th = √(2T/m)`, **with the factor of two** (`conventions.md` 1.4): the one
place this formula is written in the package. `sp` is a `Species` or a `SpeciesSpec`. `sp.T` is
in J, `sp.mass` in kg; returns m/s. A `Species` holds it, computed once when it was built (its field
`vth`); a `SpeciesSpec` computes it here.

`conventions.md` 1.4; `docs/derivations/shapes.md`.
"""
thermal_speed(sp::Species) = sp.vth
thermal_speed(sp::SpeciesSpec) = _thermal_speed(sp.T, sp.mass)

# The one place `√(2T/m)` is written: `Species`' constructor and `thermal_speed(::SpeciesSpec)` both call it,
# with plain numbers (Phase O, Step O.2).
_thermal_speed(T, mass) = sqrt(2 * T / mass)

"""
    plasma_frequency(sp::Species) -> FT

The species plasma frequency `ω_p = √(n q² / (ε₀ m))`, with `q = charge·e`, `charge` the species'
charge number, a real number since Phase 4.J (`-1` for an electron;
[OQ-60](../../dev/open_questions.md#oq-60)). `sp.n` is in m⁻³, `sp.mass` in kg; returns rad/s.

`conventions.md` 1.6.
"""
plasma_frequency(sp::Species) = sqrt(sp.n * (sp.charge * ELEMENTARY_CHARGE)^2 / (VACUUM_PERMITTIVITY * sp.mass))

"""
    debye_length(sp::Species) -> FT

The species Debye length `λ_D = √(ε₀ T / (n q²))`, with `q = charge·e`, `charge` a real number since
Phase 4.J. `sp.T` is in J, `sp.n` in m⁻³; returns m. Held by the `Species`, computed once when it was
built (its field `debye`).

`conventions.md` 1.6.
"""
debye_length(sp::Species) = sp.debye

# The one place `√(ε₀T/(nq²))` is written, `Species`' constructor being its one caller, with plain numbers
# (Phase O, Step O.2).
_debye_length(T, n, charge) = sqrt(VACUUM_PERMITTIVITY * T / (n * (charge * ELEMENTARY_CHARGE)^2))

"""
    alpha(sp::Species, k) -> FT

The species scattering parameter `α = 1/(k λ_D)` (**not** `α²`; `conventions.md` 1.6 defines
`α² = 1/(kλ_D)²`, and `susceptibility` at Step 1.1 squares it). `k` is in m⁻¹; returns a
dimensionless value.

`conventions.md` 1.6.
"""
alpha(sp::Species, k) = 1 / (k * debye_length(sp))

"""
    xi(sp, k, omega) -> FT

The dimensionless phase velocity in the species frame, `ξ = (ω/k − u) / v_th`. `sp` is a
`Species` or a `SpeciesSpec`. `k` is in m⁻¹, `omega` in rad/s; returns a dimensionless value.

`conventions.md` 1.6.
"""
xi(sp::Union{Species,SpeciesSpec}, k, omega) = (omega / k - sp.u) / thermal_speed(sp)

"""
    f_lab(sp, v) -> FT

The dimensional, lab-frame 1-D distribution along k̂, `f_lab(v) = φ((v−u)/v_th) / v_th` — the
only place the shift and the `1/v_th` scaling are applied (`conventions.md` 1.5). `sp` is a
`Species` or a `SpeciesSpec`. `v` is in m/s; returns s/m.

`conventions.md` 1.4, 1.5; `docs/derivations/shapes.md`.
"""
function f_lab(sp::Union{Species,SpeciesSpec}, v)
    vth = thermal_speed(sp)
    return sp.f((v - sp.u) / vth) / vth
end
