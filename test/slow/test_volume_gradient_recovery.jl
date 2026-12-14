# Step 4.Q.2, slow tier: the recovery of a density spread at full size (Phase 4.Q; OQ-74). Gate "volume gradient
# recovery (slow)", row VR1: VF9's two fits (test/inversion/test_volume_gradient_fit.jl) with 600 wavelengths and 32
# bins, and the same bounds on the results.

using Test
using TRUST
using Random: Xoshiro

const _VR_NLAMBDA = 600
const _VR_NT = 32

# BLAS on one thread for these fits, as fit(deck) pins it (conventions.md 6.6); the count found is restored at the end.
const _VR_NBLAS = pin_blas_threads(1)

_vr_template() = Plasma(; n_e_cm3=3e19, electrons=[electrons(T_eV=250.0, f=SuperGaussian(2.3))],
    ions=[ion(name="D", mass_amu=2.014, charge=1, T_eV=100.0)])

_vr_chain() = (WavelengthCalibration(lambda_offset_nm=0.0), SpectralIRF(fwhm_nm=0.5), Sensitivity(scale=1.0e-4),
    ConstantBackground(level=25.0))

function _vr_expt(trace; kwargs...)
    return Experiment(; trace, probe=ProbeBeam(lambda_probe_nm=263.25),
        collection=Collection(theta_deg=60.0, k_model=:exact),
        lambda_m=collect(range(222.0e-9, 258.0e-9; length=_VR_NLAMBDA)), effects=_vr_chain(), kwargs...)
end

# The truth and its noisy streak, made with 33 samples.
function _vr_data()
    t = [3.2 * (k - 0.5) / _VR_NT for k in 1:_VR_NT]
    n_e = [3e19 + 5e19 / (1 + exp(-(tk - 1.23) / 0.12)) for tk in t]
    T_e = [250 + 60 * tk / 3.2 for tk in t]
    trace = PlasmaTrace(_vr_template(); t_ns=t, leaves=["n_e_cm3" => n_e, "electrons.e.T_eV" => T_e,
        "volume_gradient.relative.n_e" => fill(0.1, _VR_NT)])
    e = _vr_expt(trace; volume_gradient=VolumeGradient(trace; samples=33))
    clean = measure(e)
    s = sigma(GaussianNoise(a=400.0, b=1.2), clean)
    image = clean .+ s .* randn(Xoshiro(1), size(clean)...)
    return (; t, n_e, T_e, data=StreakData(lambda_m=e.lambda, t_s=e.t, image=image, sigma=s))
end

# The fit, with 9 samples of a fitted spread, or without one.
function _vr_fit(truth; spread)
    rows = spread ? ["volume_gradient.relative.n_e" => fill(0.2, _VR_NT)] : Pair{String,Vector{Float64}}[]
    trace = PlasmaTrace(_vr_template(); t_ns=truth.t, leaves=rows)
    gradient_keyword(tr) = spread ? (; volume_gradient=VolumeGradient(tr; samples=9)) : (;)
    e = _vr_expt(trace; gradient_keyword(trace)...)
    variables = [FittedVariable("ne"; bounds=(1e19, 2e20), init=5e19, time_varying=true),
        FittedVariable("Te"; bounds=(100.0, 800.0), init=300.0, time_varying=true),
        FittedVariable("amp"; bounds=(1e-5, 1e-3), init=1e-4)]
    isens = findfirst(x -> x isa Sensitivity, e.effects)
    bindings = Any["ne" => "n_e_cm3", "Te" => "electrons.e.T_eV", "amp" => (isens, :scale)]
    if spread
        push!(variables, FittedVariable("d"; bounds=(0.0, 0.5), init=0.2))
        push!(bindings, "d" => "volume_gradient.relative.n_e")
    end
    pspec = ParameterSpec(e; variables, bindings)
    w = _vr_expt(pspec.trace; gradient_keyword(pspec.trace)...)
    problem = FitProblem(w, pspec, truth.data)
    start = flatten(pspec, Dict("ne" => 1.03 .* truth.n_e, "Te" => 1.08 .* truth.T_e, "amp" => 1.1e-4, "d" => 0.2))
    result = polish(problem, solve(problem, LevenbergMarquardt(); start=start)).result
    return (; problem, result)
end

# The rms relative errors of T_e and n_e, chi2 per degree of freedom, and d.
function _vr_summary(truth, fit)
    r = fit.result
    rms(a, b) = sqrt(sum(abs2, a ./ b .- 1) / length(b))
    return (; e_T=rms(r.values["Te"], truth.T_e), e_n=rms(r.values["ne"], truth.n_e),
        chi2_dof=r.chi2 / (r.npixels - fit.problem.pspec.ntheta),
        d=haskey(r.values, "d") ? r.values["d"][1] : nothing,
        r.status, r.termination, r.iterations, r.elapsed)
end

@testset "VR1: the recovery at full size" begin
    truth = _vr_data()
    a = _vr_summary(truth, _vr_fit(truth; spread=true))
    b = _vr_summary(truth, _vr_fit(truth; spread=false))
    @info "VR1: with the spread" a
    @info "VR1: without it" b

    @test a.e_T < 0.005
    @test a.e_n < 0.004
    @test a.chi2_dof < 1.15
    @test abs(a.d - 0.1) <= 0.005
    @test b.e_T > 0.03
    @test b.e_n > 0.015
    @test b.chi2_dof > 3
end

pin_blas_threads(_VR_NBLAS)
