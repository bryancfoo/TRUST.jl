using Test
using TRUST
using TRUST: _widen_plasma, f_lab, susceptibility
using ForwardDiff

# Phase O, Step O.1 (spec Section 4, A1): the sums over a set of species. `dielectric` and
# `spectral_density` sum over a `SpeciesSet`, and a set of seven ions of which one has another shape
# type is not a tuple Julia can walk with a fixed type unless `mapreduce` and `mapfoldl` forward to
# the tuple inside. MS1 is the allocation (exactly zero bytes, plain and with eight derivatives); MS2
# holds the order of the sums against an explicit left-to-right loop, exact on purpose.

const _MS_DUAL8 = ForwardDiff.Dual{Nothing,Float64,8}
const _MS_K = 2.2e7
const _MS_OMEGA = 2.0e13

# the seven ions of the user's decks' kind, one of them a Kappa (a second shape type in the tuple)
function _ms_ions()
    return (
        ion(name="H",  mass_amu=1.008,  charge=1,  T_eV=200.0, u_kms=0.0,    fraction=1 / 7),
        ion(name="He", mass_amu=4.0026, charge=2,  T_eV=220.0, u_kms=100.0,  fraction=1 / 7),
        ion(name="N",  mass_amu=14.007, charge=7,  T_eV=240.0, u_kms=-200.0, fraction=1 / 7, f=Kappa(4.0)),
        ion(name="O",  mass_amu=15.999, charge=8,  T_eV=260.0, u_kms=300.0,  fraction=1 / 7),
        ion(name="Ne", mass_amu=20.18,  charge=10, T_eV=280.0, u_kms=-400.0, fraction=1 / 7),
        ion(name="Al", mass_amu=26.98,  charge=13, T_eV=300.0, u_kms=500.0,  fraction=1 / 7),
        ion(name="Si", mass_amu=28.085, charge=14, T_eV=320.0, u_kms=-600.0, fraction=1 / 7),
    )
end

_ms_plasma_one() = Plasma(n_e_cm3=5.0e19,
    electrons=(electrons(T_eV=800.0, f=SuperGaussian(3.0)),), ions=_ms_ions())

_ms_plasma_two() = Plasma(n_e_cm3=5.0e19,
    electrons=(electrons(name="e1", T_eV=800.0, f=SuperGaussian(3.0), fraction=0.9),
               electrons(name="e2", T_eV=300.0, fraction=0.1)),
    ions=_ms_ions())

# @allocated at the top level reports bytes that are not there: measure inside a function, on the
# second call.
function _ms_alloc_dielectric(p, k, omega)
    dielectric(p, k, omega)
    return @allocated dielectric(p, k, omega)
end

function _ms_alloc_spectral(p, k, omega, d)
    spectral_density(p, k, omega, d)
    return @allocated spectral_density(p, k, omega, d)
end

@testset "MS1: the sums over seven ions of mixed shape types allocate nothing" begin
    p = _ms_plasma_one()
    pd = _widen_plasma(p, _MS_DUAL8)
    for q in (p, pd)
        d = dielectric(q, _MS_K, _MS_OMEGA)
        @test _ms_alloc_dielectric(q, _MS_K, _MS_OMEGA) == 0
        @test _ms_alloc_spectral(q, _MS_K, _MS_OMEGA, d) == 0
    end
end

# the order of the sums is what must not change: `===`, not `isapprox`
@testset "MS2: the sums are what an explicit left-to-right loop gives" begin
    p = _ms_plasma_two()
    for q in (p, _widen_plasma(p, _MS_DUAL8))
        d = dielectric(q, _MS_K, _MS_OMEGA)

        es = q.electrons.species
        chi_e = susceptibility(es[1], _MS_K, _MS_OMEGA)
        for sp in es[2:end]
            chi_e += susceptibility(sp, _MS_K, _MS_OMEGA)
        end
        chi_i = zero(chi_e)
        for sp in q.ions.species
            chi_i += susceptibility(sp, _MS_K, _MS_OMEGA)
        end
        epsilon = one(chi_e) + chi_e + chi_i
        @test d.chi_e === chi_e
        @test d.epsilon === epsilon

        v = _MS_OMEGA / _MS_K
        n_e = q.n_e
        et = (es[1].n / n_e) * f_lab(es[1], v)
        for sp in es[2:end]
            et += (sp.n / n_e) * f_lab(sp, v)
        end
        it = zero(et)
        for sp in q.ions.species
            it += (sp.charge^2 * sp.n / n_e) * f_lab(sp, v)
        end
        S = (2π / _MS_K) * (abs2(one(epsilon) - chi_e / epsilon) * et + abs2(chi_e / epsilon) * it)
        @test spectral_density(q, _MS_K, _MS_OMEGA, d) === S
    end
end
