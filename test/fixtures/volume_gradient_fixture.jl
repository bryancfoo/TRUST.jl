# The recovery of a density spread across the scattering volume (Phase 4.Q; OQ-74), shared by VF9
# (test/inversion/test_volume_gradient_fit.jl, fast) and VR1 (test/slow/test_volume_gradient_recovery.jl), which differ
# only in the number of wavelengths and of bins. A density that rises across a window from 3e19 to 8e19 cm^-3 with a
# relative spread of 0.1, super-Gaussian electrons on deuterons, data made with 33 samples and fitted with 9, so that
# data and fit do not share a model.

using Random: Xoshiro

_vg_template() = Plasma(; n_e_cm3=3e19, electrons=[electrons(T_eV=250.0, f=SuperGaussian(2.3))],
    ions=[ion(name="D", mass_amu=2.014, charge=1, T_eV=100.0)])

_vg_chain() = (WavelengthCalibration(lambda_offset_nm=0.0), SpectralIRF(fwhm_nm=0.5), Sensitivity(scale=1.0e-4),
    ConstantBackground(level=25.0))

function _vg_expt(trace, nlambda; kwargs...)
    return Experiment(; trace, probe=ProbeBeam(lambda_probe_nm=263.25),
        collection=Collection(theta_deg=60.0, k_model=:exact),
        lambda_m=collect(range(222.0e-9, 258.0e-9; length=nlambda)), effects=_vg_chain(), kwargs...)
end

# The truth and its noisy streak, made with 33 samples.
function _vg_data(nlambda, nt)
    t = [3.2 * (k - 0.5) / nt for k in 1:nt]
    n_e = [3e19 + 5e19 / (1 + exp(-(tk - 1.23) / 0.12)) for tk in t]
    T_e = [250 + 60 * tk / 3.2 for tk in t]
    trace = PlasmaTrace(_vg_template(); t_ns=t, leaves=["n_e_cm3" => n_e, "electrons.e.T_eV" => T_e,
        "volume_gradient.relative.n_e" => fill(0.1, nt)])
    e = _vg_expt(trace, nlambda; volume_gradient=VolumeGradient(trace; samples=33))
    clean = measure(e)
    s = sigma(GaussianNoise(a=400.0, b=1.2), clean)
    image = clean .+ s .* randn(Xoshiro(1), size(clean)...)
    return (; nlambda, nt, t, n_e, T_e, data=StreakData(lambda_m=e.lambda, t_s=e.t, image=image, sigma=s))
end

# The fit, with 9 samples of a fitted spread, or without one: `keyword` then says whether the experiment is built with
# `volume_gradient = nothing` or with no keyword at all. Each call builds its own trace.
function _vg_fit(truth; spread, keyword=false)
    rows = spread ? ["volume_gradient.relative.n_e" => fill(0.2, truth.nt)] : Pair{String,Vector{Float64}}[]
    trace = PlasmaTrace(_vg_template(); t_ns=truth.t, leaves=rows)
    gradient_keyword(tr) = spread ? (; volume_gradient=VolumeGradient(tr; samples=9)) :
                           keyword ? (; volume_gradient=nothing) : (;)
    e = _vg_expt(trace, truth.nlambda; gradient_keyword(trace)...)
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
    w = _vg_expt(pspec.trace, truth.nlambda; gradient_keyword(pspec.trace)...)
    problem = FitProblem(w, pspec, truth.data)
    start = flatten(pspec, Dict("ne" => 1.03 .* truth.n_e, "Te" => 1.08 .* truth.T_e, "amp" => 1.1e-4, "d" => 0.2))
    result = polish(problem, solve(problem, LevenbergMarquardt(); start=start)).result
    return (; problem, result)
end

# The table's quantities: the rms relative errors of T_e and n_e, chi2 per degree of freedom, and d.
function _vg_summary(truth, fit)
    r = fit.result
    rms(a, b) = sqrt(sum(abs2, a ./ b .- 1) / length(b))
    return (; e_T=rms(r.values["Te"], truth.T_e), e_n=rms(r.values["ne"], truth.n_e),
        chi2_dof=r.chi2 / (r.npixels - fit.problem.pspec.ntheta),
        d=haskey(r.values, "d") ? r.values["d"][1] : nothing,
        r.status, r.termination, r.iterations, r.elapsed)
end
