# Step 4.Q.2: the derivatives and the fit of a model with a spread across the scattering volume (Phase 4.Q; OQ-74). Gate
# "volume gradient fit", rows VF1 to VF9. The reference is ForwardDiff.jacobian of _full_residuals, which differentiates
# the forward model itself and shares nothing with the block assembly.

using Test
using TRUST
using TRUST: jvp!, jtvp!, _full_residuals, _gauss_newton_diagonal, _jacobian_bin!, _kernel_effects, _widen_trace,
    _make_cache, _to_unconstrained, _prefactor_flag, _JacobianTag, JACOBIAN_CHUNK
import ForwardDiff
using LinearAlgebra: dot
using Random: Xoshiro

const _VF_EV = 1.602176634e-19

# BLAS on one thread for this file, as fit(deck) pins it (conventions.md 6.6); the count found is restored at the end.
const _VF_NBLAS = pin_blas_threads(1)

# dT's values (eV) at theta: above T_e (about 400 eV) in bins 3 and 5, so that those are on the floor.
const _VF_DT = [100.0, 150.0, 600.0, 120.0, 700.0, 90.0, 200.0]

# Seven windows (ns): four that meet, a gap, one alone, a gap, two that meet.
const _VF_STARTS = [0.0, 0.4, 0.8, 1.4, 2.5, 3.5, 4.0]
const _VF_ENDS = [0.4, 0.8, 1.4, 2.0, 3.0, 4.0, 4.5]

# One channel's experiment: an in-kernel global (unless `smear` is false), a spectral response, a per-bin amplitude with a
# curve, a background, and the gradient.
function _vf_expt(trace, integration; lambda, amplitude, smear=true, samples=3)
    chain = (SpectralIRF(fwhm_nm=0.08),
        Sensitivity(scale=amplitude, lambda_nm=[262.0, 263.25, 264.5], response=[0.8, 1.0, 0.9]),
        ConstantBackground(level=5.0))
    effects = smear ? (KSmearing(half_angle_deg=2.0, nodes=3), chain...) : chain
    return Experiment(; trace, probe=ProbeBeam(lambda_probe_nm=263.25),
        collection=Collection(theta_deg=60.0, k_model=:exact), lambda_m=lambda, integration, effects,
        volume_gradient=VolumeGradient(trace; samples=samples))
end

# Fitted: T_e per bin; u per bin on an interval that ends inside the meeting windows; amp per bin; fD, a scalar bound to
# a leaf and read by the dependent T_i; half, an in-kernel parameter; level and sig, chain globals; dn, the density's
# relative spread, a scalar, read too by the dependent dTi, D's relative temperature spread; dT, T_e's absolute spread,
# per bin. u_D's spread is fixed.
function _vf_problem(; on=true, joint=false, regularized=false, scheduler=:auto, smear=true)
    t = (_VF_STARTS .+ _VF_ENDS) ./ 2 .+ 0.03 .* [1, -1, 1, 0, 1, -1, 1]
    b = on ? TimeBinIntegration(t_ns=t, starts_ns=_VF_STARTS, ends_ns=_VF_ENDS, substeps=3) : nothing
    template = Plasma(; n_e_cm3=3e19, electrons=[electrons(T_eV=400.0)],
        ions=[ion(name="D", mass_amu=2.014, charge=1, T_eV=200.0, fraction=0.7),
              ion(name="C", mass_amu=12.0, charge=6, T_eV=200.0, fraction=0.3)])
    trace = PlasmaTrace(template; t_ns=t, leaves=["n_e_cm3" => [3.0, 3.2, 3.5, 3.8, 4.0, 4.1, 4.2] .* 1e19,
        "volume_gradient.absolute.ions.D.u_kms" => [40.0, 60.0, 30.0, 80.0, 50.0, 20.0, 70.0],
        "volume_gradient.relative.n_e" => fill(0.1, 7),
        "volume_gradient.absolute.electrons.e.T_eV" => fill(100.0, 7),
        "volume_gradient.relative.ions.D.T" => fill(0.1, 7)])
    amplitude = 1.0e-6 .* [1.0, 1.2, 0.8, 1.1, 1.0, 0.9, 1.3]
    e1 = _vf_expt(trace, b; lambda=collect(range(262.9e-9, 263.6e-9; length=12)), amplitude, smear)
    expts = joint ? (e1, _vf_expt(trace, b; lambda=collect(range(262.5e-9, 264.0e-9; length=9)),
        amplitude=fill(2.0e-6, 7), smear)) : (e1,)

    variables = [FittedVariable("T_e"; bounds=(100.0, 800.0), init=400.0, time_varying=true),
        FittedVariable("u"; bounds=(-300.0, 300.0), init=20.0, time_varying=true, interval=1),
        FittedVariable("amp"; bounds=(1e-7, 1e-5), init=1e-6, time_varying=true),
        FittedVariable("fD"; bounds=(0.3, 0.9), init=0.7),
        FittedVariable("level"; bounds=(0.0, 50.0), init=5.0), FittedVariable("sig"; bounds=(1e-11, 2e-10), init=3.5e-11),
        FittedVariable("dn"; bounds=(0.0, 0.5), init=0.15),
        FittedVariable("dT"; bounds=(0.0, 800.0), init=200.0, time_varying=true)]
    smear && push!(variables, FittedVariable("half"; bounds=(0.001, 0.2), init=0.035))
    dependents = ["T_i" => "fD * T_e * (1 + 0.1*t)", "dTi" => "0.1 + 0.5*dn"]
    o = smear ? 1 : 0
    target(effect, field) = (channel=1, effect=effect, field=field)
    bindings = Any["T_e" => "electrons.e.T_eV", "u" => "ions.D.u_kms", "T_i" => "ions.D.T_eV",
        "fD" => "ions.D.fraction", "amp" => target(2 + o, :scale), "level" => target(3 + o, :level),
        "sig" => target(1 + o, :sigma), "dn" => "volume_gradient.relative.n_e",
        "dT" => "volume_gradient.absolute.electrons.e.T_eV", "dTi" => "volume_gradient.relative.ions.D.T"]
    smear && push!(bindings, "half" => target(1, :half_angle))
    pspec = ParameterSpec(expts; variables, dependents, bindings,
        intervals=[FitInterval("early", trace.axis; t_range_ns=(0.0, 1.2))])
    theta = flatten(pspec)
    theta .+= 0.1 .* sin.(1.7 .* eachindex(theta))
    idT = findfirst(v -> v.name == "dT", pspec.variables)
    theta[pspec.offsets[idT] .+ (0:6)] .= _to_unconstrained.(_VF_DT, 0.0, 800.0)
    reg = regularized ? Regularizer([RegularizerTerm(pspec; select="dT", operator=:D2, normalization=:relative)];
        weight=1e-2) : nothing

    problems = ntuple(length(expts)) do c
        e = expts[c]
        w = Experiment(; trace=pspec.trace, probe=e.probe, collection=e.collection, lambda_m=e.lambda,
            effects=e.effects, integration=b, volume_gradient=VolumeGradient(pspec.trace; samples=3))
        image = measure(unflatten(w, pspec, theta; channel=c))
        mask = trues(size(image))
        mask[3, 2] = false
        data = StreakData(lambda_m=w.lambda, t_s=w.t, image=0.97 .* image, sigma=sqrt.(image .+ 1),
            mask=collect(mask))
        FitProblem(w, pspec, data; scheduler, channel=c, name="c$c", regularizer=joint ? nothing : reg)
    end
    return (joint ? JointFitProblem(problems; weights=[1.0, 0.5], regularizer=reg) : problems[1]), theta
end

# J column by column through jvp!, and row by row through jtvp!.
function _vf_dense(problem, J, nrows)
    n = problem.pspec.ntheta
    by_column, by_row = zeros(nrows, n), zeros(nrows, n)
    for k in 1:n
        v = zeros(n); v[k] = 1.0
        out = zeros(nrows)
        by_column[:, k] = jvp!(out, problem, J, v)
    end
    for i in 1:nrows
        w = zeros(nrows); w[i] = 1.0
        out = zeros(n)
        by_row[i, :] = jtvp!(out, problem, J, w)
    end
    return by_column, by_row
end

function _vf_oracle(problem, theta)
    f(x) = _full_residuals(problem, x)
    return ForwardDiff.jacobian(f, theta, ForwardDiff.JacobianConfig(f, theta, ForwardDiff.Chunk{6}()))
end

# Column by column, the largest difference against the reference column's largest entry; a zero reference column fails.
function _vf_columns(A, B)
    return map(axes(B, 2)) do k
        top = maximum(abs, view(B, :, k))
        top == 0 ? Inf : maximum(abs, view(A, :, k) .- view(B, :, k)) / top
    end
end

# The variable (and, for a per-bin one, the entry) that theta index k belongs to.
function _vf_name(pspec, k)
    for (i, v) in enumerate(pspec.variables)
        o = pspec.offsets[i]
        (v.vary && o <= k < o + pspec.widths[i]) && return v.time_varying ? "$(v.name)[$(k - o + 1)]" : v.name
    end
    return "?"
end

# VF1's two assertions, with its record of the worst column.
function _vf_check_jacobian(problem, theta; label)
    J = jacobian(problem, theta)
    oracle = _vf_oracle(problem, theta)
    by_column, by_row = _vf_dense(problem, J, size(oracle, 1))
    columns = _vf_columns(by_column, oracle)
    worst, k = findmax(columns)
    @info "$label" worst column=_vf_name(problem.pspec, k) rows=maximum(abs, by_row .- by_column) / maximum(abs, by_column)
    @test worst <= 1e-12
    @test isapprox(by_row, by_column; rtol=1e-12)
    return J
end

@testset "VF1: the Jacobian" begin
    problem, theta = _vf_problem()
    # bins 3 and 5 are on the floor at theta, the others above it
    u = unflatten(problem.experiment, problem.pspec, theta)
    row(path) = u.trace.values[findfirst(p -> string(p) == path, u.trace.paths), :]
    Te, dT = row("electrons.e.T"), row("volume_gradient.absolute.electrons.e.T")
    @test (Te .- dT .< _VF_EV) == [false, false, true, false, true, false, false]

    for on in (true, false)
        problem, theta = _vf_problem(; on)
        J = _vf_check_jacobian(problem, theta; label="VF1: integration = $on")
        on || @test isempty(J.previous_blocks) && isempty(J.next_blocks)
    end
end

@testset "VF2: the adjoint identity" begin
    for on in (true, false)
        problem, theta = _vf_problem(; on)
        J = jacobian(problem, theta)
        rng = Xoshiro(20261213)
        for _ in 1:3
            v, w = randn(rng, problem.pspec.ntheta), randn(rng, problem.npixels)
            a = dot(jvp!(zeros(problem.npixels), problem, J, v), w)
            b = dot(v, jtvp!(zeros(length(v)), problem, J, w))
            @info "VF2: integration = $on" rel=abs(a - b) / abs(a)
            @test isapprox(a, b; rtol=1e-12)
        end
    end
end

@testset "VF3: the Gauss-Newton diagonal against the dense one" begin
    for (on, regularized) in ((true, true), (false, false))
        problem, theta = _vf_problem(; on, regularized)
        J = jacobian(problem, theta)
        dense = vec(sum(abs2, _vf_oracle(problem, theta); dims=1))
        d = _gauss_newton_diagonal(problem, J)
        @info "VF3: integration = $on, regularized = $regularized" worst=maximum(abs.(d .- dense) ./ dense)
        @test isapprox(d, dense; rtol=1e-10)
    end
end

@testset "VF4: threads change nothing" begin
    for on in (true, false)
        (a, theta), (b, _) = _vf_problem(; on), _vf_problem(; on, scheduler=:serial)
        Ja, Jb = jacobian(a, theta), jacobian(b, theta)
        for field in (:blocks, :previous_blocks, :next_blocks, :kernel_globals, :chain_globals, :chain_blocks)
            @test getfield(Ja, field) == getfield(Jb, field)
        end
    end
end

@testset "VF5: a joint problem" begin
    problem, theta = _vf_problem(; joint=true, regularized=true)
    J = _vf_check_jacobian(problem, theta; label="VF5: two channels")
    dense = vec(sum(abs2, _vf_oracle(problem, theta); dims=1))
    d = _gauss_newton_diagonal(problem, J)
    @info "VF5: the diagonal" worst=maximum(abs.(d .- dense) ./ dense)
    @test isapprox(d, dense; rtol=1e-10)

    # every channel's experiment carries the same gradient: two built alike pass, one with another count does not
    two = _vf_problem(; joint=true)[1].channels
    function channel(c, samples)
        e = two[c].experiment
        w = Experiment(; trace=e.trace, probe=e.probe, collection=e.collection, lambda_m=e.lambda, effects=e.effects,
            integration=e.integration, volume_gradient=VolumeGradient(e.trace; samples=samples))
        return FitProblem(w, two[c].pspec, two[c].data; channel=c, name="c$c")
    end
    @test JointFitProblem((channel(1, 3), channel(2, 3))) isa JointFitProblem
    @test_throws "every channel must carry the same volume gradient" JointFitProblem((two[1], channel(2, 4)))
end

# Behind a function barrier, set up as JT11 is: no kernel global seeded.
function _vf_bin_allocated(problem, theta, j)
    pspec = problem.pspec
    expt = unflatten(problem.experiment, pspec, theta)
    nvar = length(pspec.variables)
    nlambda = length(expt.lambda)
    kernel_effects0 = _kernel_effects(expt)
    DFT = ForwardDiff.Dual{_JacobianTag,Float64,JACOBIAN_CHUNK}
    work_trace = _widen_trace(pspec.trace, DFT)
    vals = Vector{DFT}(undef, pspec.nslots)
    col_cache = _make_cache(DFT, nlambda)
    block = Matrix{Float64}(undef, nlambda, length(pspec.bin_entries[j]))
    kernel_globals = Array{Float64,3}(undef, nlambda, length(pspec.trace.axis), 0)
    args = (block, kernel_globals, j, work_trace, vals, col_cache, pspec, nvar, 0, Int[], zeros(Int, nvar),
        kernel_effects0, (), expt.probe, expt.collection, expt.lambda, _prefactor_flag(expt.prefactor), theta,
        expt.gain, expt.volume_gradient)
    _vf_jacobian_bin!(args)   # warm
    return @allocated _vf_jacobian_bin!(args)
end
_vf_jacobian_bin!(args::Tuple) = _jacobian_bin!(args...)

@testset "VF6: the per-bin dual pass allocates zero" begin
    problem, theta = _vf_problem(; on=false, smear=false)
    @test isempty(_kernel_effects(problem.experiment))
    bytes = _vf_bin_allocated(problem, theta, 3)
    @info "VF6: _jacobian_bin!, bin 3" bytes
    @test bytes == 0
end

@testset "VF7: the gradient against finite differences" begin
    problem, theta = _vf_problem(; regularized=true)
    g = gradient!(zeros(length(theta)), problem, theta)
    f(x) = sum(abs2, _full_residuals(problem, x))
    h = 1e-5
    fd = map(eachindex(theta)) do k
        up, down = copy(theta), copy(theta)
        up[k] += h
        down[k] -= h
        (f(up) - f(down)) / (2h)
    end
    @info "VF7" rel=maximum(abs, g .- fd) / maximum(abs, fd)
    @test isapprox(g, fd; rtol=1e-6)
end

# A ParameterSpec that binds one variable to one spread.
function _vf_bound(key, bounds; init=0.1, vary=true)
    template = Plasma(; n_e_cm3=3e19, electrons=[electrons(T_eV=400.0)], ions=[ion(name="D", mass_amu=2.014, charge=1,
        T_eV=200.0)])
    trace = PlasmaTrace(template; t_ns=[0.0, 1.0], leaves=[key => fill(init, 2)])
    e = Experiment(; trace, probe=ProbeBeam(lambda_probe_nm=263.25), collection=Collection(theta_deg=60.0),
        lambda_m=collect(range(262.0e-9, 264.0e-9; length=8)), volume_gradient=VolumeGradient(trace))
    return ParameterSpec(e; variables=[FittedVariable("d"; bounds=bounds, init=init, vary=vary)],
        bindings=["d" => key])
end

@testset "VF8: the bounds of a relative spread" begin
    for bounds in ((-1.0, 0.5), (0.0, 1.0), (0.0, 1.5)), vary in (true, false)
        @test_throws "they must lie inside (-1, 1)" _vf_bound("volume_gradient.relative.n_e", bounds; vary)
    end
    @test _vf_bound("volume_gradient.relative.n_e", (-0.9, 0.9)) isa ParameterSpec
    @test _vf_bound("volume_gradient.absolute.electrons.e.T_eV", (0.0, 800.0); init=100.0) isa ParameterSpec
end

# --- VF9: the recovery -------------------------------------------------------------------------

const _VF_NLAMBDA = 160
const _VF_NT = 8

_vf9_template() = Plasma(; n_e_cm3=3e19, electrons=[electrons(T_eV=250.0, f=SuperGaussian(2.3))],
    ions=[ion(name="D", mass_amu=2.014, charge=1, T_eV=100.0)])

_vf9_chain() = (WavelengthCalibration(lambda_offset_nm=0.0), SpectralIRF(fwhm_nm=0.5), Sensitivity(scale=1.0e-4),
    ConstantBackground(level=25.0))

function _vf9_expt(trace; kwargs...)
    return Experiment(; trace, probe=ProbeBeam(lambda_probe_nm=263.25),
        collection=Collection(theta_deg=60.0, k_model=:exact),
        lambda_m=collect(range(222.0e-9, 258.0e-9; length=_VF_NLAMBDA)), effects=_vf9_chain(), kwargs...)
end

# The truth and its noisy streak, made with 33 samples.
function _vf9_data()
    t = [3.2 * (k - 0.5) / _VF_NT for k in 1:_VF_NT]
    n_e = [3e19 + 5e19 / (1 + exp(-(tk - 1.23) / 0.12)) for tk in t]
    T_e = [250 + 60 * tk / 3.2 for tk in t]
    trace = PlasmaTrace(_vf9_template(); t_ns=t, leaves=["n_e_cm3" => n_e, "electrons.e.T_eV" => T_e,
        "volume_gradient.relative.n_e" => fill(0.1, _VF_NT)])
    e = _vf9_expt(trace; volume_gradient=VolumeGradient(trace; samples=33))
    clean = measure(e)
    s = sigma(GaussianNoise(a=400.0, b=1.2), clean)
    image = clean .+ s .* randn(Xoshiro(1), size(clean)...)
    return (; t, n_e, T_e, data=StreakData(lambda_m=e.lambda, t_s=e.t, image=image, sigma=s))
end

# The fit, with 9 samples of a fitted spread, or without one: `keyword` then says whether the experiment is built with
# `volume_gradient = nothing` or with no keyword at all. Each call builds its own trace.
function _vf9_fit(truth; spread, keyword=false)
    rows = spread ? ["volume_gradient.relative.n_e" => fill(0.2, _VF_NT)] : Pair{String,Vector{Float64}}[]
    trace = PlasmaTrace(_vf9_template(); t_ns=truth.t, leaves=rows)
    gradient_keyword(tr) = spread ? (; volume_gradient=VolumeGradient(tr; samples=9)) :
                           keyword ? (; volume_gradient=nothing) : (;)
    e = _vf9_expt(trace; gradient_keyword(trace)...)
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
    w = _vf9_expt(pspec.trace; gradient_keyword(pspec.trace)...)
    problem = FitProblem(w, pspec, truth.data)
    start = flatten(pspec, Dict("ne" => 1.03 .* truth.n_e, "Te" => 1.08 .* truth.T_e, "amp" => 1.1e-4, "d" => 0.2))
    result = polish(problem, solve(problem, LevenbergMarquardt(); start=start)).result
    return (; problem, result)
end

# The table's quantities: the rms relative errors of T_e and n_e, chi2 per degree of freedom, and d.
function _vf9_summary(truth, fit)
    r = fit.result
    rms(a, b) = sqrt(sum(abs2, a ./ b .- 1) / length(b))
    return (; e_T=rms(r.values["Te"], truth.T_e), e_n=rms(r.values["ne"], truth.n_e),
        chi2_dof=r.chi2 / (r.npixels - fit.problem.pspec.ntheta),
        d=haskey(r.values, "d") ? r.values["d"][1] : nothing,
        r.status, r.termination, r.iterations, r.elapsed)
end

@testset "VF9: the recovery, and a fit that is off" begin
    truth = _vf9_data()
    with = _vf9_fit(truth; spread=true)
    without = _vf9_fit(truth; spread=false)
    a, b = _vf9_summary(truth, with), _vf9_summary(truth, without)
    @info "VF9: with the spread" a
    @info "VF9: without it" b

    @test a.e_T < 0.005
    @test a.e_n < 0.004
    @test a.chi2_dof < 1.15
    @test abs(a.d - 0.1) <= 0.005
    @test b.e_T > 0.03
    @test b.e_n > 0.015
    @test b.chi2_dof > 3

    # LBFGS: restarted at a minimum, LevenbergMarquardt can step to NaN (OQ-75)
    scan = calibration_scan(with.problem, with.result.theta, [0.0]; optimizer=LBFGS())
    @test scan.results[1].experiments[1].volume_gradient === with.problem.experiment.volume_gradient !== nothing

    # off is bitwise
    explicit = _vf9_fit(truth; spread=false, keyword=true)
    @test all(explicit.result.theta .=== without.result.theta)
    @test explicit.result.chi2 === without.result.chi2
end

pin_blas_threads(_VF_NBLAS)
