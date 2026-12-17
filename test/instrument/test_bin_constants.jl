using Test
using TRUST
using TRUST: _accumulate!, _spectrum_eltype, _subsample_lambda, VACUUM_PERMITTIVITY, ELEMENTARY_CHARGE
using ForwardDiff

# Phase O, Step O.2 (spec Section 5): the constants of a bin, kept once per species (`Species.vth` and
# `Species.debye`) and once per bin (`_bin_constants`), used by the two innermost `_accumulate!`
# methods. BC1 holds the per-bin path to the public one bit for bit, with every operation in today's
# order; BC2 the refusals, with today's text; BC3 the two stored fields against their formulas; BC4 an
# ion at fraction zero.

# a number with `n` partials, the `i`-th one; `i = 0` for none
_bc_dual(v, i, n) = ForwardDiff.Dual{:BC,Float64,n}(v, ForwardDiff.Partials{n,Float64}(ntuple(j -> j == i ? 1.0 : 0.0, n)))

# the plasma of the spec: 5.0e25 m^-3, 0.8 keV super-Gaussian electrons at 100 km/s, hydrogen 250 eV at
# -50 km/s and nitrogen 300 eV; `fN` the nitrogen's fraction, the hydrogen's being one minus it
function _bc_plasma(; n_e=5.0e25, fN=0.2, T_e=0.8)
    return Plasma(n_e_m3=n_e,
        electrons=(electrons(T_keV=T_e, u_kms=100.0, f=SuperGaussian(3.0)),),
        ions=(ion(name="H", mass_amu=1.008, charge=1, T_eV=250.0, u_kms=-50.0, fraction=1 - fN),
              ion(name="N", mass_amu=14.007, charge=7, T_eV=300.0, fraction=fN)))
end

_bc_probe(; lambda_nm=263.25, intensity=5.0e14, diameter=120.0) =
    ProbeBeam(lambda_probe_nm=lambda_nm, intensity_wcm2=intensity, diameter_um=diameter, polarization_deg=20.0)

const _BC_LAMBDA = vcat(collect(range(262.0e-9, 264.5e-9; length=41)), 263.25e-9,
    collect(range(270.0e-9, 290.0e-9; length=41)))

# every entry the same to the last bit, and a derivative of -0.0 told from 0.0 (`isequal`, not `==`)
_bc_same(a, b) = length(a) == length(b) && all(i -> isequal(a[i], b[i]), eachindex(a))

# the four modes of BC1: plain numbers; a dual plasma of three partials (n_e, the electron temperature,
# the nitrogen fraction); a dual theta of two; a dual probe wavelength of two
function _bc_modes()
    return (
        plain = (_bc_plasma(), _bc_probe(), Collection(theta_rad=1.05)),
        plasma = (_bc_plasma(n_e=_bc_dual(5.0e25, 1, 3), T_e=_bc_dual(0.8, 2, 3), fN=_bc_dual(0.2, 3, 3)),
                  _bc_probe(), Collection(theta_rad=1.05)),
        theta = (_bc_plasma(), _bc_probe(), Collection(theta_rad=_bc_dual(1.05, 1, 2))),
        probe = (_bc_plasma(), ProbeBeam(lambda_probe_m=_bc_dual(263.25e-9, 2, 2), intensity_wcm2=5.0e14,
                                         diameter_um=120.0, polarization_deg=20.0), Collection(theta_rad=1.05)),
    )
end

@testset "BC1: the per-bin path is the public one" begin
    for (mode, (p, probe, coll0)) in pairs(_bc_modes())
        for k_model in (:exact, :approximate), gain in (:none, :convective, :weak), prefactor in (:first_order, :none)
            coll = Collection(theta_rad=coll0.theta, k_model=k_model)
            T = _spectrum_eltype(p, probe, coll, _BC_LAMBDA)
            col = zeros(T, length(_BC_LAMBDA))
            _accumulate!(col, p, probe, coll, _BC_LAMBDA, (), one(T), prefactor === :first_order, gain)
            ref = zero(T) .+ one(T) .* spectrum(p, probe, coll, _BC_LAMBDA; prefactor=prefactor, gain=gain)
            @test _bc_same(col, ref)
        end
    end
    # PixelIntegration: the sum over the four sub-samples, in order, each weighted one quarter
    let (p, probe, coll0) = _bc_modes().plasma
        coll = Collection(theta_rad=coll0.theta, k_model=:exact)
        T = _spectrum_eltype(p, probe, coll, _BC_LAMBDA)
        col = zeros(T, length(_BC_LAMBDA))
        _accumulate!(col, p, probe, coll, _BC_LAMBDA, (PixelIntegration(subsamples=4),), one(T), true, :convective)
        ref = zeros(T, length(_BC_LAMBDA))
        for i in 1:4
            shifted = [_subsample_lambda(_BC_LAMBDA, l, (i - 5 / 2) / 4) for l in eachindex(_BC_LAMBDA)]
            ref .+= (one(T) * (1.0 / 4)) .* spectrum(p, probe, coll, shifted; prefactor=:first_order, gain=:convective)
        end
        @test _bc_same(col, ref)
    end
end

# what `showerror` prints for whatever `f` throws, or `nothing` where it does not throw
_bc_message(f) = try
    f()
    nothing
catch e
    sprint(showerror, e)
end

@testset "BC2: the same refusals, with the same text" begin
    lam264 = [264.0e-9]
    cases = (
        ("beyond cutoff", _bc_plasma(n_e=2.0e28), _bc_probe(), Collection(theta_rad=1.05), lam264, :none),
        ("scattered light beyond cutoff", _bc_plasma(), _bc_probe(), Collection(theta_rad=1.05), [1.0e-4], :none),
        ("k = 0, exact", _bc_plasma(), _bc_probe(), Collection(theta_rad=0.0, k_model=:exact), [263.25e-9], :none),
        ("k = 0, approximate", _bc_plasma(), _bc_probe(), Collection(theta_rad=0.0, k_model=:approximate), lam264, :none),
        ("no intensity", _bc_plasma(), _bc_probe(intensity=0.0), Collection(theta_rad=1.05), lam264, :convective),
        ("no diameter", _bc_plasma(), _bc_probe(diameter=0.0), Collection(theta_rad=1.05), lam264, :weak),
        ("theta too small for the gain length", _bc_plasma(), _bc_probe(), Collection(theta_rad=1.0e-7), lam264, :convective),
        ("a gain that does not exist", _bc_plasma(), _bc_probe(), Collection(theta_rad=1.05), lam264, :strong),
    )
    for (name, p, probe, coll, lam, gain) in cases
        T = _spectrum_eltype(p, probe, coll, lam)
        acc = _bc_message(() -> _accumulate!(zeros(T, length(lam)), p, probe, coll, lam, (), one(T), true, gain))
        pub = _bc_message(() -> spectrum(p, probe, coll, lam; gain=gain))
        @test acc !== nothing
        @test acc == pub
    end
end

@testset "BC3: the stored thermal speed and Debye length" begin
    for (mode, (p, probe, coll)) in pairs(_bc_modes())
        for sp in (p.electrons.species..., p.ions.species...)
            @test sp.vth === sqrt(2 * sp.T / sp.mass)
            @test sp.debye === sqrt(VACUUM_PERMITTIVITY * sp.T / (sp.n * (sp.charge * ELEMENTARY_CHARGE)^2))
        end
    end
end

@testset "BC4: an ion at fraction zero adds nothing" begin
    with_n = _bc_plasma(fN=0.0)
    without_n = Plasma(n_e_m3=5.0e25, electrons=(electrons(T_keV=0.8, u_kms=100.0, f=SuperGaussian(3.0)),),
        ions=(ion(name="H", mass_amu=1.008, charge=1, T_eV=250.0, u_kms=-50.0, fraction=1.0),))
    probe, coll = _bc_probe(), Collection(theta_rad=1.05)
    a = spectrum(with_n, probe, coll, _BC_LAMBDA; gain=:convective)
    b = spectrum(without_n, probe, coll, _BC_LAMBDA; gain=:convective)
    @test _bc_same(a, b)
end
