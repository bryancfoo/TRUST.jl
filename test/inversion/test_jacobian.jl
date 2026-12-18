using Test
using TRUST
using TRUST: FitJacobian, jvp!, jtvp!, Binding, _kernel_effects, _widen_trace, _make_cache,
    _jacobian_bin!, _chain_order, JACOBIAN_CHUNK, _dx_dy, _from_unconstrained, _collect_kernel_bindings
import ForwardDiff
import Random
using LinearAlgebra: dot
include(joinpath(@__DIR__, "..", "fixtures", "folded_fixture.jl"))

# JT1 to JT15 against dev/phase3_instructions.md Section 5's JT table (spec D17-D21), gated
# "fit jacobian". D46's P2 (the ten-bin problem) and P3 (the oracle problem, every effect on)
# are built here, not imported across the @safetestset boundary.

# ------------------------------------------------------------------------------------------
# shared fixtures -- D46's P2 and P3
# ------------------------------------------------------------------------------------------

function _jt_p2_template()
    return Plasma(; n_e_cm3=3e19,
        electrons=[electrons(T_eV=400.0)],
        ions=[ion(name="D", mass_amu=2.014, charge=1, T_eV=200.0, u_kms=0.0)])
end

# P2 (D46): ten bins, 0 to 3 ns, 32 wavelengths; SpectralIRF + a TemporalIRF deliberately wide
# against the 0.33 ns bin spacing (so JT6's block-banded coupling is real) + Sensitivity.
function _jt_p2_expt()
    trace = PlasmaTrace(_jt_p2_template(); t_ns=collect(range(0.0, 3.0; length=10)))
    probe = ProbeBeam(lambda_probe_nm=263.25)
    collection = Collection(theta_deg=60.0, k_model=:exact)
    lambda_m = collect(range(262.0, 264.5; length=32)) .* 1e-9
    return Experiment(trace=trace, probe=probe, collection=collection, lambda_m=lambda_m,
        effects=(SpectralIRF(fwhm_nm=0.08), TemporalIRF(fwhm_ns=0.4), Sensitivity(scale=1.0e-6)))
end

function _jt_p2_pspec(expt::Experiment)
    v_T = FittedVariable("T_D"; bounds=(50.0, 800.0), init=200.0, time_varying=true)
    v_u = FittedVariable("u_D"; bounds=(-300.0, 300.0), init=0.0, time_varying=true)
    return ParameterSpec(expt; variables=[v_T, v_u],
        bindings=["T_D" => "ions.D.T_eV", "u_D" => "ions.D.u_kms"])
end

# P3 (D46): four bins, eight wavelengths, every effect on. A SuperGaussian(2.5) electron
# species and two ion species; an absolute spread of T_e across the volume (50 eV, three samples);
# KSmearing/WavelengthCalibration in the kernel; a
# GaussianKernel SpectralIRF, a deliberately asymmetric TabulatedKernel TemporalIRF, a
# Sensitivity with a three-point response curve, and a RationalBackground. Fitted: one trace
# variable (T_e), one scalar plasma variable (f_D), one kernel global (KSmearing's half_angle),
# and three chain globals (SpectralIRF's sigma, Sensitivity's scale, the rational numerator's
# constant term). The wavelength window is placed on the spectral feature itself (not the wider
# 262-264.5 nm window P1/P2 use) so that the SpectralIRF sigma column is well-conditioned rather
# than round-off-dominated -- Level 3's choice of concrete numbers under D46's qualitative recipe,
# flagged in the chunk 6 report.
function _jt_p3_template()
    return Plasma(; n_e_cm3=3e19,
        electrons=[electrons(T_eV=400.0, f=SuperGaussian(2.5))],
        ions=[ion(name="D", mass_amu=2.014, charge=1, T_eV=200.0, u_kms=0.0, fraction=0.7),
              ion(name="C", mass_amu=12.0, charge=6, T_eV=200.0, u_kms=0.0, fraction=0.3)])
end

const _JT_P3_LAMBDA_NM = collect(range(262.9, 263.6; length=8))

function _jt_p3_expt()
    trace = PlasmaTrace(_jt_p3_template(); t_ns=[0.0, 1.0, 2.0, 3.0],
        leaves=["volume_gradient.absolute.electrons.e.T_eV" => fill(50.0, 4)])
    probe = ProbeBeam(lambda_probe_nm=263.25)
    collection = Collection(theta_deg=60.0, k_model=:exact)
    lambda_m = _JT_P3_LAMBDA_NM .* 1e-9
    effects = (
        KSmearing(half_angle_deg=2.0, nodes=3),
        WavelengthCalibration(lambda_offset_nm=0.02),
        SpectralIRF(fwhm_nm=0.08),
        TemporalIRF(TabulatedKernel((-1, 0, 2), (0.2, 0.5, 0.3))),
        Sensitivity(scale=1.0e-6, lambda_nm=[262.0, 263.25, 264.5], response=[0.8, 1.0, 0.9]),
        RationalBackground(numerator=(20.0, 2.0), denominator=(0.3,)),
    )
    return Experiment(trace=trace, probe=probe, collection=collection, lambda_m=lambda_m, effects=effects,
        volume_gradient=VolumeGradient(trace; samples=3))
end

function _jt_p3_pspec(expt::Experiment)
    ksmearing_idx = findfirst(e -> e isa KSmearing, expt.effects)
    calib_idx = findfirst(e -> e isa WavelengthCalibration, expt.effects)
    spectral_idx = findfirst(e -> e isa SpectralIRF, expt.effects)
    sens_idx = findfirst(e -> e isa Sensitivity, expt.effects)
    rational_idx = findfirst(e -> e isa RationalBackground, expt.effects)

    v_Te = FittedVariable("T_e"; bounds=(100.0, 800.0), init=400.0, time_varying=true)
    v_fD = FittedVariable("f_D"; bounds=(0.3, 0.9), init=0.7)
    v_half = FittedVariable("half_angle"; bounds=(0.001, 0.2), init=2.0 * pi / 180)
    v_sig = FittedVariable("sig_spec"; bounds=(1e-11, 2e-10), init=3.5e-11)
    v_scale = FittedVariable("scale"; bounds=(1e-7, 1e-5), init=1e-6)
    v_numer = FittedVariable("numer0"; bounds=(5.0, 50.0), init=20.0)
    # P3's seventh variable (chunk 4, D6/D18): a fitted calibration offset, third kernel global,
    # bound in the hand-built (four-element) form -- factor 1.0, SI metres.
    v_dlam = FittedVariable("dlam"; bounds=(-0.2e-9, 0.2e-9), init=0.02e-9)

    return ParameterSpec(expt;
        variables=[v_Te, v_fD, v_half, v_sig, v_scale, v_numer, v_dlam],
        bindings=["T_e" => "electrons.e.T_eV", "f_D" => "ions.D.fraction",
            "half_angle" => (ksmearing_idx, :half_angle),
            "sig_spec" => (spectral_idx, :sigma),
            "scale" => (sens_idx, :scale),
            "numer0" => (rational_idx, :numerator, 1),
            "dlam" => (calib_idx, :offset)])
end

# A rebuilt experiment/pspec pair wired the way unflatten requires: expt built from pspec's own
# (rebuilt) trace, exactly test_residuals.jl's _rs_working (D12's precondition). A volume gradient
# is built from that trace too, with the experiment's own sample count.
function _jt_working(expt::Experiment, pspec::ParameterSpec)
    gradient = expt.volume_gradient === nothing ? nothing :
               VolumeGradient(pspec.trace; samples=expt.volume_gradient.samples)
    return Experiment(; trace=pspec.trace, probe=expt.probe, collection=expt.collection,
        lambda_m=expt.lambda, effects=expt.effects, prefactor=expt.prefactor, volume_gradient=gradient)
end

function _jt_data(working::Experiment, pspec::ParameterSpec, theta::AbstractVector; mask=nothing)
    truth = unflatten(working, pspec, theta)
    image = measure(truth)
    sig = sigma(GaussianNoise(a=1.0, b=0.02), image)
    return StreakData(lambda_m=working.lambda, t_s=working.t, image=image, sigma=sig, mask=mask)
end

_jt_perturb(theta0::AbstractVector, scale::Real=0.05) = theta0 .+ scale .* (1:length(theta0))

function _jt_p2_problem(; scheduler::Symbol=:auto)
    expt = _jt_p2_expt()
    pspec = _jt_p2_pspec(expt)
    working = _jt_working(expt, pspec)
    theta0 = flatten(pspec)
    data = _jt_data(working, pspec, theta0)
    problem = FitProblem(working, pspec, data; scheduler=scheduler)
    theta = _jt_perturb(theta0)
    return problem, theta
end

function _jt_p3_problem(; scheduler::Symbol=:auto)
    expt = _jt_p3_expt()
    pspec = _jt_p3_pspec(expt)
    working = _jt_working(expt, pspec)
    theta0 = flatten(pspec)
    data = _jt_data(working, pspec, theta0)
    problem = FitProblem(working, pspec, data; scheduler=scheduler)
    theta = _jt_perturb(theta0, 0.02)
    return problem, theta
end

# ------------------------------------------------------------------------------------------
# The dense transcription (D21): built from FitJacobian's FIELDS directly, never by calling
# jvp!/jtvp! -- rule 8.2, so a slip in jvp!/jtvp! cannot hide behind its own assembler.
# Returns (J_ideal, J_dense): J_ideal is the ideal streak's dense N_lambda*N_t x ntheta
# Jacobian (dP/dtheta, before the chain, D17's "the ideal streak is block-diagonal" claim);
# J_dense is the full residual Jacobian after the chain and the sigma divide.
# ------------------------------------------------------------------------------------------

function _jt_dense_transcription(Jac::FitJacobian{FT}, problem::FitProblem, ntheta::Int) where {FT}
    pspec = problem.pspec
    nl, nt, _ = size(Jac.kernel_globals)

    dP = zeros(FT, nl, nt, ntheta)
    for j in 1:nt
        bj = pspec.bin_entries[j]
        for (k, idx) in enumerate(bj)
            dP[:, j, idx] .+= Jac.blocks[j][:, k]
        end
    end
    for (k, idx) in enumerate(Jac.kernel_global_idx)
        dP[:, :, idx] .+= Jac.kernel_globals[:, :, k]
    end

    dM = zeros(FT, nl, nt, ntheta)
    for idx in 1:ntheta
        slice = @view dP[:, :, idx]
        Wl = Jac.Klambda === nothing ? slice : Jac.Klambda * slice
        W = Jac.Kt === nothing ? Wl : Wl * transpose(Jac.Kt)
        dM[:, :, idx] = W .* Jac.response
    end
    for (c, idx) in enumerate(Jac.chain_global_idx)
        dM[:, :, idx] .+= Jac.chain_globals[c]
    end

    sig = problem.sigma
    pixel_index = problem.pixel_index
    J_ideal = zeros(FT, nl * nt, ntheta)
    J_dense = zeros(FT, problem.npixels, ntheta)
    for idx in 1:ntheta
        J_ideal[:, idx] = vec(@view dP[:, :, idx])
        col = vec(@view dM[:, :, idx]) ./ vec(sig)
        J_dense[:, idx] = col[pixel_index]
    end
    return J_ideal, J_dense
end

# ------------------------------------------------------------------------------------------
# JT2: the adjoint identity -- no oracle, cheap, sharp. Written first (spec's own advice).
# ------------------------------------------------------------------------------------------

@testset "JT2: the adjoint identity (P2)" begin
    problem, theta = _jt_p2_problem()
    Jac = jacobian(problem, theta)
    ntheta = problem.pspec.ntheta
    rng = Random.Xoshiro(20260907)
    for _ in 1:5
        v = randn(rng, ntheta)
        w = randn(rng, problem.npixels)
        out1 = zeros(problem.npixels)
        jvp!(out1, problem, Jac, v)
        out2 = zeros(ntheta)
        jtvp!(out2, problem, Jac, w)
        lhs = dot(out1, w)
        rhs = dot(v, out2)
        @test isapprox(lhs, rhs; rtol=1e-12)
    end
end

# ------------------------------------------------------------------------------------------
# JT3: the adjoint identity on P3's deliberately asymmetric TabulatedKernel -- a symmetric
# kernel would let a swapped transpose pass (Pitfall 5).
# ------------------------------------------------------------------------------------------

@testset "JT3: the adjoint identity on an asymmetric kernel (P3)" begin
    problem, theta = _jt_p3_problem()
    Jac = jacobian(problem, theta)
    ntheta = problem.pspec.ntheta
    rng = Random.Xoshiro(20260907)
    for _ in 1:5
        v = randn(rng, ntheta)
        w = randn(rng, problem.npixels)
        out1 = zeros(problem.npixels)
        jvp!(out1, problem, Jac, v)
        out2 = zeros(ntheta)
        jtvp!(out2, problem, Jac, w)
        @test isapprox(dot(out1, w), dot(v, out2); rtol=1e-12)
    end
end

# ------------------------------------------------------------------------------------------
# JT1: the brute-force oracle -- P3, every effect on. The phase's most load-bearing row.
# ------------------------------------------------------------------------------------------

@testset "JT1: the brute-force oracle (P3, every effect on)" begin
    problem, theta = _jt_p3_problem()
    Jac = jacobian(problem, theta)
    ntheta = problem.pspec.ntheta

    J_dense_bruteforce = ForwardDiff.jacobian(th -> residuals(problem, th), theta)
    @test maximum(abs, J_dense_bruteforce) > 0   # D21: a vacuous oracle must never pass

    _, J_dense_fields = _jt_dense_transcription(Jac, problem, ntheta)

    worst = 0.0
    worst_col = 0
    for k in 1:ntheta
        colref = @view J_dense_bruteforce[:, k]
        colours = @view J_dense_fields[:, k]
        floor_k = 1e-10 * maximum(abs, colref)
        relerr = maximum(abs.(colours .- colref) ./ max.(abs.(colref), floor_k))
        if relerr > worst
            worst = relerr
            worst_col = k
        end
        @test relerr <= 1e-10
    end
    # Recorded for the report: JT1's worst error, its column and which binding it belongs to.
    @info "JT1 worst relative error" worst worst_col
end

# ------------------------------------------------------------------------------------------
# JT4: jvp!/jtvp! against the dense transcription, all unit vectors (affordable: P3 is 32 x 9).
# ------------------------------------------------------------------------------------------

@testset "JT4: jvp!/jtvp! against the dense transcription (P3)" begin
    problem, theta = _jt_p3_problem()
    Jac = jacobian(problem, theta)
    ntheta = problem.pspec.ntheta
    _, J_dense = _jt_dense_transcription(Jac, problem, ntheta)

    for k in 1:ntheta
        v = zeros(ntheta)
        v[k] = 1.0
        out = zeros(problem.npixels)
        jvp!(out, problem, Jac, v)
        @test isapprox(out, J_dense[:, k]; rtol=1e-12, atol=1e-12 * maximum(abs, J_dense[:, k]))
    end
    for k in 1:problem.npixels
        w = zeros(problem.npixels)
        w[k] = 1.0
        out = zeros(ntheta)
        jtvp!(out, problem, Jac, w)
        @test isapprox(out, J_dense[k, :]; rtol=1e-12, atol=1e-12 * maximum(abs, J_dense[k, :]))
    end
end

# ------------------------------------------------------------------------------------------
# JT5: the block structure is real (P2) -- the ideal streak is exactly block-diagonal.
# ------------------------------------------------------------------------------------------

@testset "JT5: the block structure is real (P2)" begin
    problem, theta = _jt_p2_problem()
    Jac = jacobian(problem, theta)
    pspec = problem.pspec
    ntheta = pspec.ntheta
    J_ideal, _ = _jt_dense_transcription(Jac, problem, ntheta)
    nl, nt = size(Jac.kernel_globals)[1:2]

    for j in 1:nt
        @test size(Jac.blocks[j], 2) == length(pspec.bin_entries[j])
    end

    J_ideal_3 = reshape(J_ideal, nl, nt, ntheta)
    for j in 1:nt
        for idx in pspec.bin_entries[j]
            for jp in 1:nt
                jp == j && continue
                @test all(iszero, @view J_ideal_3[:, jp, idx])
            end
        end
    end
end

# ------------------------------------------------------------------------------------------
# JT6: J^T J is block-BANDED, not block-diagonal (P2's TemporalIRF is deliberately wide).
# ------------------------------------------------------------------------------------------

@testset "JT6: J^T J is block-banded, not block-diagonal (P2)" begin
    problem, theta = _jt_p2_problem()
    Jac = jacobian(problem, theta)
    pspec = problem.pspec
    ntheta = pspec.ntheta
    _, J_dense = _jt_dense_transcription(Jac, problem, ntheta)
    JtJ = transpose(J_dense) * J_dense

    # bin 1's entries (T_D, u_D at j=1) against bin 2's entries (j=2): off-diagonal coupling
    idx1 = pspec.bin_entries[1]
    idx2 = pspec.bin_entries[2]
    diag_scale = maximum(abs, [JtJ[i, i] for i in 1:ntheta])
    coupling = maximum(abs, JtJ[idx1, idx2])
    @test coupling > 1e-8 * diag_scale
end

# ------------------------------------------------------------------------------------------
# JT7: a global entry is seeded in every bin -- zeroing one bin's contribution to a kernel
# global's slice gives the wrong answer; the full assembly (already proven by JT1) does not.
# ------------------------------------------------------------------------------------------

@testset "JT7: a kernel global is seeded in every bin (P3)" begin
    problem, theta = _jt_p3_problem()
    Jac = jacobian(problem, theta)
    ntheta = problem.pspec.ntheta
    J_dense_bruteforce = ForwardDiff.jacobian(th -> residuals(problem, th), theta)

    @test !isempty(Jac.kernel_global_idx)
    k = 1   # the first kernel global (f_D or half_angle)
    theta_idx = Jac.kernel_global_idx[k]
    full_col = zeros(problem.npixels)
    v = zeros(ntheta); v[theta_idx] = 1.0
    jvp!(full_col, problem, Jac, v)
    oracle_col = J_dense_bruteforce[:, theta_idx]
    @test isapprox(full_col, oracle_col; rtol=1e-10, atol=1e-10 * maximum(abs, oracle_col))

    # a broken assembler that used only bin 1's contribution to this kernel global
    broken = Matrix{Float64}(undef, size(Jac.kernel_globals, 1), size(Jac.kernel_globals, 2))
    fill!(broken, 0.0)
    broken[:, 1] .= Jac.kernel_globals[:, 1, k]   # only bin 1's slice, not the whole N_lambda x N_t
    pixel_index = problem.pixel_index
    sig = problem.sigma
    broken_full = broken .* Jac.response  # (missing the K_lambda/K_t chain, deliberately -- just to get a wrong, nonzero, comparably-scaled column)
    # heuristically compare: the broken column must NOT match the oracle to JT1's tolerance
    broken_col = vec(broken_full)[pixel_index] ./ vec(sig)[pixel_index]
    relerr_broken = maximum(abs.(broken_col .- oracle_col) ./ max.(abs.(oracle_col), 1e-10 * maximum(abs, oracle_col)))
    @test relerr_broken > 1e-6
end

# ------------------------------------------------------------------------------------------
# JT8: a variable bound to both a kernel global and a chain global -- its column is the sum.
# ------------------------------------------------------------------------------------------

@testset "JT8: a variable that is both a kernel and a chain global (P3 variant)" begin
    trace = PlasmaTrace(_jt_p3_template(); t_ns=[0.0, 1.0, 2.0, 3.0])
    probe = ProbeBeam(lambda_probe_nm=263.25)
    collection = Collection(theta_deg=60.0, k_model=:exact)
    lambda_m = _JT_P3_LAMBDA_NM .* 1e-9
    effects = (
        KSmearing(half_angle_deg=2.0, nodes=3),
        SpectralIRF(fwhm_nm=0.08),
        TemporalIRF(TabulatedKernel((-1, 0, 2), (0.2, 0.5, 0.3))),
        Sensitivity(scale=1.0e-6, lambda_nm=[262.0, 263.25, 264.5], response=[0.8, 1.0, 0.9]),
    )
    expt = Experiment(trace=trace, probe=probe, collection=collection, lambda_m=lambda_m, effects=effects)
    ksmearing_idx = findfirst(e -> e isa KSmearing, expt.effects)
    sens_idx = findfirst(e -> e isa Sensitivity, expt.effects)

    v_Te = FittedVariable("T_e"; bounds=(100.0, 800.0), init=400.0, time_varying=true)
    v_both = FittedVariable("both"; bounds=(1e-7, 1e-5), init=1e-6)
    pspec = ParameterSpec(expt; variables=[v_Te, v_both],
        bindings=["T_e" => "electrons.e.T_eV",
            "both" => (ksmearing_idx, :half_angle),
            "both" => (sens_idx, :scale)])

    working = _jt_working(expt, pspec)
    theta0 = flatten(pspec)
    data = _jt_data(working, pspec, theta0)
    problem = FitProblem(working, pspec, data)
    theta = _jt_perturb(theta0, 0.02)

    Jac = jacobian(problem, theta)
    @test length(Jac.kernel_global_idx) == 1
    @test length(Jac.chain_global_idx) == 1
    @test Jac.kernel_global_idx[1] == Jac.chain_global_idx[1]

    ntheta = pspec.ntheta
    J_dense_bruteforce = ForwardDiff.jacobian(th -> residuals(problem, th), theta)
    idx = Jac.kernel_global_idx[1]
    v = zeros(ntheta); v[idx] = 1.0
    out = zeros(problem.npixels)
    jvp!(out, problem, Jac, v)
    oracle = J_dense_bruteforce[:, idx]
    @test isapprox(out, oracle; rtol=1e-10, atol=1e-10 * maximum(abs, oracle))
end

# ------------------------------------------------------------------------------------------
# JT9: gradient! against central finite differences (P2 and P3).
# ------------------------------------------------------------------------------------------

@testset "JT9: gradient! against finite differences (P2, P3)" begin
    for (problem, theta) in (_jt_p2_problem(), _jt_p3_problem())
        ntheta = problem.pspec.ntheta
        g = zeros(ntheta)
        gradient!(g, problem, theta)
        h = 1e-6
        fd = zeros(ntheta)
        for k in 1:ntheta
            thp = copy(theta); thp[k] += h * max(abs(theta[k]), 1.0)
            thm = copy(theta); thm[k] -= h * max(abs(theta[k]), 1.0)
            step = thp[k] - thm[k]
            fd[k] = (chi2(problem, thp) - chi2(problem, thm)) / step
        end
        floor_k = 1e-6 * maximum(abs, fd)
        for k in 1:ntheta
            @test isapprox(g[k], fd[k]; rtol=1e-6, atol=max(1e-6, floor_k))
        end
    end
end

# JT10 withdrawn 2026-09-13 (unsound on P2: a dense J is only 2x the bound there); replaced by
# OB8 in test/inversion/test_objective.jl.

# ------------------------------------------------------------------------------------------
# JT11: the per-bin dual pass allocates nothing beyond its cache (P2).
# ------------------------------------------------------------------------------------------

@testset "JT11: the per-bin dual pass allocates zero (P2)" begin
    problem, theta = _jt_p2_problem()
    pspec = problem.pspec
    expt = unflatten(problem.experiment, pspec, theta)
    nvar = length(pspec.variables)
    nlambda = length(problem.experiment.lambda)

    kernel_effects0 = _kernel_effects(expt)
    kernel_bindings = Tuple(Union{Nothing,Binding}[nothing for _ in 1:length(kernel_effects0)])
    kernel_global_idx = Int[]
    kernel_global_of_var = zeros(Int, nvar)
    G = 0

    DFT = ForwardDiff.Dual{TRUST._JacobianTag,Float64,JACOBIAN_CHUNK}
    work_trace = _widen_trace(pspec.trace, DFT)
    vals = Vector{DFT}(undef, pspec.nslots)
    col_cache = _make_cache(DFT, nlambda)
    block = Matrix{Float64}(undef, nlambda, length(pspec.bin_entries[1]))
    kernel_globals = Array{Float64,3}(undef, nlambda, length(pspec.trace.axis), 0)
    probe0, collection0, lambda0 = expt.probe, expt.collection, expt.lambda
    prefactor_flag = TRUST._prefactor_flag(expt.prefactor)

    _jb!() = _jacobian_bin!(block, kernel_globals, 1, work_trace, vals, col_cache, pspec, nvar, G,
        kernel_global_idx, kernel_global_of_var, kernel_effects0, kernel_bindings,
        probe0, collection0, lambda0, prefactor_flag, theta)
    _jb!()   # warm
    bytes = @allocated _jb!()
    @test bytes == 0
end

# ------------------------------------------------------------------------------------------
# JT12: the chunk is one constant -- the assembled Jacobian at C = 4, 8, 12 agrees with itself.
# ------------------------------------------------------------------------------------------

@testset "JT12: JACOBIAN_CHUNK does not change the answer (P3)" begin
    problem, theta = _jt_p3_problem()
    ntheta = problem.pspec.ntheta
    Jac4 = jacobian(problem, theta; chunk=4)
    Jac8 = jacobian(problem, theta; chunk=8)
    Jac12 = jacobian(problem, theta; chunk=12)
    _, J4 = _jt_dense_transcription(Jac4, problem, ntheta)
    _, J8 = _jt_dense_transcription(Jac8, problem, ntheta)
    _, J12 = _jt_dense_transcription(Jac12, problem, ntheta)
    @test isapprox(J4, J8; rtol=1e-14)
    @test isapprox(J8, J12; rtol=1e-14)
end

# ------------------------------------------------------------------------------------------
# JT13: threads change nothing -- scheduler = :serial and :auto agree bitwise.
# ------------------------------------------------------------------------------------------

@testset "JT13: scheduler = :serial and :auto agree bitwise (P2)" begin
    problem_s, theta = _jt_p2_problem(; scheduler=:serial)
    problem_a, _ = _jt_p2_problem(; scheduler=:auto)
    Jac_s = jacobian(problem_s, theta)
    Jac_a = jacobian(problem_a, theta)
    for j in eachindex(Jac_s.blocks)
        @test Jac_s.blocks[j] == Jac_a.blocks[j]
    end
    @test Jac_s.kernel_globals == Jac_a.kernel_globals
    @test length(Jac_s.chain_globals) == length(Jac_a.chain_globals)
    for c in eachindex(Jac_s.chain_globals)
        @test Jac_s.chain_globals[c] == Jac_a.chain_globals[c]
    end
end

# ------------------------------------------------------------------------------------------
# JT14: an IRF width's column -- P3 with SpectralIRF's sigma bound, against JT1's oracle.
# ------------------------------------------------------------------------------------------

@testset "JT14: an IRF width's column (P3)" begin
    problem, theta = _jt_p3_problem()
    Jac = jacobian(problem, theta)
    ntheta = problem.pspec.ntheta
    J_dense_bruteforce = ForwardDiff.jacobian(th -> residuals(problem, th), theta)
    sig_idx = findfirst(nm -> nm.name == "sig_spec", problem.pspec.variables)
    @test sig_idx !== nothing
    theta_idx = problem.pspec.offsets[sig_idx]
    @test theta_idx in Jac.chain_global_idx

    v = zeros(ntheta); v[theta_idx] = 1.0
    out = zeros(problem.npixels)
    jvp!(out, problem, Jac, v)
    oracle = J_dense_bruteforce[:, theta_idx]
    @test isapprox(out, oracle; rtol=1e-10, atol=1e-10 * maximum(abs, oracle))
end

# ------------------------------------------------------------------------------------------
# JT15: a TabulatedKernel has nothing to bind.
# ------------------------------------------------------------------------------------------

@testset "JT15: a TabulatedKernel has nothing to bind (P3)" begin
    expt = _jt_p3_expt()
    temporal_idx = findfirst(e -> e isa TemporalIRF, expt.effects)
    v = FittedVariable("bad_sigma"; bounds=(1e-11, 1e-9), init=1e-10)
    @test_throws r"has no fittable parameters" ParameterSpec(expt; variables=[v],
        bindings=["bad_sigma" => (temporal_idx, :sigma)])
end

# ------------------------------------------------------------------------------------------
# The KB fixture ("kernel binding", D25, chunk 4): four bins, sixteen wavelengths, every
# kernel-stage effect (KSmearing, WavelengthCalibration) with a fittable parameter, an absolute
# spread of T_e across the volume (three samples) whose half-range is fitted, plus SpectralIRF and
# Sensitivity. A Maxwellian electron, deliberately (D25): a
# super-Gaussian template allocates one Plasma per bin under 5.2's own recorded exception (A33,
# GA5), and JT16 would then measure that, not the rebuild.
# ------------------------------------------------------------------------------------------

function _jt_kb_template()
    return Plasma(; n_e_cm3=3e19,
        electrons=[electrons(T_eV=400.0)],
        ions=[ion(name="D", mass_amu=2.014, charge=1, T_eV=200.0, u_kms=0.0)])
end

const _JT_KB_LAMBDA_NM = collect(range(262.9, 263.6; length=16))

function _jt_kb_expt()
    trace = PlasmaTrace(_jt_kb_template(); t_ns=[0.0, 1.0, 2.0, 3.0],
        leaves=["volume_gradient.absolute.electrons.e.T_eV" => fill(50.0, 4)])
    probe = ProbeBeam(lambda_probe_nm=263.25)
    collection = Collection(theta_deg=60.0, k_model=:exact)
    lambda_m = _JT_KB_LAMBDA_NM .* 1e-9
    effects = (
        KSmearing(half_angle_deg=2.0, nodes=3),
        WavelengthCalibration(lambda_offset_nm=0.02, dispersion_scale=0.001),
        SpectralIRF(fwhm_nm=0.08),
        Sensitivity(scale=1.0e-6),
    )
    return Experiment(trace=trace, probe=probe, collection=collection, lambda_m=lambda_m, effects=effects,
        volume_gradient=VolumeGradient(trace; samples=3))
end

# JT16: half, dlam, eps bound in the two-element (hand-built, factor 1.0, SI) form; gw, the spread's
# half-range, by its leaf key, in eV.
function _jt_kb_pspec16(expt::Experiment)
    ksmearing_idx = findfirst(e -> e isa KSmearing, expt.effects)
    calib_idx = findfirst(e -> e isa WavelengthCalibration, expt.effects)

    v_TD = FittedVariable("T_D"; bounds=(50.0, 800.0), init=200.0, time_varying=true)
    v_half = FittedVariable("half"; bounds=(0.001, 0.2), init=2 * pi / 180)
    v_gw = FittedVariable("gw"; bounds=(1.0, 150.0), init=50.0)
    v_dlam = FittedVariable("dlam"; bounds=(-0.2e-9, 0.2e-9), init=0.02e-9)
    v_eps = FittedVariable("eps"; bounds=(-0.01, 0.01), init=0.001)

    return ParameterSpec(expt;
        variables=[v_TD, v_half, v_gw, v_dlam, v_eps],
        bindings=["T_D" => "ions.D.T_eV",
            "half" => (ksmearing_idx, :half_angle),
            "gw" => "volume_gradient.absolute.electrons.e.T_eV",
            "dlam" => (calib_idx, :offset),
            "eps" => (calib_idx, :dispersion_scale)])
end

# JT17: dlam and sig declared in deck units, bound through the five-element (factor, unit_key)
# form; eps stays two-element.
function _jt_kb_pspec17(expt::Experiment)
    ksmearing_idx = findfirst(e -> e isa KSmearing, expt.effects)
    calib_idx = findfirst(e -> e isa WavelengthCalibration, expt.effects)
    spectral_idx = findfirst(e -> e isa SpectralIRF, expt.effects)

    v_TD = FittedVariable("T_D"; bounds=(50.0, 800.0), init=200.0, time_varying=true)
    v_half = FittedVariable("half"; bounds=(0.001, 0.2), init=2 * pi / 180)
    v_gw = FittedVariable("gw"; bounds=(1.0, 150.0), init=50.0)
    v_dlam = FittedVariable("dlam"; bounds=(-0.2, 0.2), init=0.02)
    v_eps = FittedVariable("eps"; bounds=(-0.01, 0.01), init=0.001)
    v_sig = FittedVariable("sig"; bounds=(0.02, 0.5), init=0.08)

    return ParameterSpec(expt;
        variables=[v_TD, v_half, v_gw, v_dlam, v_eps, v_sig],
        bindings=["T_D" => "ions.D.T_eV",
            "half" => (ksmearing_idx, :half_angle),
            "gw" => "volume_gradient.absolute.electrons.e.T_eV",
            "dlam" => (calib_idx, :offset, 0, 1e-9, "lambda_offset_nm"),
            "eps" => (calib_idx, :dispersion_scale),
            "sig" => (spectral_idx, :sigma, 0, 1e-9 * TRUST._SIGMA_PER_FWHM, "fwhm_nm")])
end

function _jt_kb_problem(pspec_builder)
    expt = _jt_kb_expt()
    pspec = pspec_builder(expt)
    working = _jt_working(expt, pspec)
    theta0 = flatten(pspec)
    data = _jt_data(working, pspec, theta0)
    problem = FitProblem(working, pspec, data)
    theta = _jt_perturb(theta0, 0.02)
    return problem, theta
end

# ------------------------------------------------------------------------------------------
# JT16: the per-bin dual pass allocates zero with every kernel-stage parameter bound (D25).
# ------------------------------------------------------------------------------------------

@testset "JT16: the per-bin dual pass allocates zero with every kernel-stage parameter bound (KB fixture)" begin
    problem, theta = _jt_kb_problem(_jt_kb_pspec16)
    pspec = problem.pspec
    expt = unflatten(problem.experiment, pspec, theta)
    nvar = length(pspec.variables)
    nlambda = length(problem.experiment.lambda)

    kernel_effects0 = _kernel_effects(expt)
    nkernel_eff = length(kernel_effects0)
    kernel_bindings = _collect_kernel_bindings(pspec, expt, nkernel_eff)

    kernel_global_var = Int[]
    for i in 1:nvar
        v = pspec.variables[i]
        (v.vary && !v.time_varying) || continue
        affects_P = false
        for b in pspec.bindings
            b.slot == i || continue
            if b.kind === :leaf
                affects_P = true
            elseif b.kind === :effect && 1 <= b.effect <= nkernel_eff && _chain_order(expt.effects[b.effect]) == 1
                affects_P = true
            end
        end
        affects_P && push!(kernel_global_var, i)
    end
    G = length(kernel_global_var)
    @test G == 4   # half, gw, dlam, eps -- every kernel-stage parameter and the spread (T_D is time-varying)
    kernel_global_idx = [pspec.offsets[i] for i in kernel_global_var]
    kernel_global_of_var = zeros(Int, nvar)
    for (gk, i) in enumerate(kernel_global_var)
        kernel_global_of_var[i] = gk
    end

    DFT = ForwardDiff.Dual{TRUST._JacobianTag,Float64,JACOBIAN_CHUNK}
    work_trace = _widen_trace(pspec.trace, DFT)
    vals = Vector{DFT}(undef, pspec.nslots)
    col_cache = _make_cache(DFT, nlambda)
    block = Matrix{Float64}(undef, nlambda, length(pspec.bin_entries[1]))
    kernel_globals = Array{Float64,3}(undef, nlambda, length(pspec.trace.axis), G)
    probe0, collection0, lambda0 = expt.probe, expt.collection, expt.lambda
    prefactor_flag = TRUST._prefactor_flag(expt.prefactor)

    _jb!() = _jacobian_bin!(block, kernel_globals, 1, work_trace, vals, col_cache, pspec, nvar, G,
        kernel_global_idx, kernel_global_of_var, kernel_effects0, kernel_bindings,
        probe0, collection0, lambda0, prefactor_flag, theta, expt.gain, expt.volume_gradient)
    _jb!()   # warm
    bytes = @allocated _jb!()
    @test bytes == 0
end

# ------------------------------------------------------------------------------------------
# JT17: two bindings on one kernel-stage effect, and a factor on both a kernel and a chain
# global, against the brute-force oracle (D25, D9-D11).
# ------------------------------------------------------------------------------------------

@testset "JT17: two bindings on one kernel-stage effect, and a factor on both kinds of global (KB fixture)" begin
    problem, theta = _jt_kb_problem(_jt_kb_pspec17)
    ntheta = problem.pspec.ntheta

    Jac = jacobian(problem, theta)
    J_dense_bruteforce = ForwardDiff.jacobian(th -> residuals(problem, th), theta)
    @test maximum(abs, J_dense_bruteforce) > 0

    _, J_dense_fields = _jt_dense_transcription(Jac, problem, ntheta)

    worst = 0.0
    worst_col = 0
    for k in 1:ntheta
        colref = @view J_dense_bruteforce[:, k]
        colours = @view J_dense_fields[:, k]
        floor_k = 1e-10 * maximum(abs, colref)
        relerr = maximum(abs.(colours .- colref) ./ max.(abs.(colref), floor_k))
        if relerr > worst
            worst = relerr
            worst_col = k
        end
        @test relerr <= 1e-10
    end
    @info "JT17 worst relative error" worst worst_col
end

# ------------------------------------------------------------------------------------------
# JT18 (Step 4.A.3a, chunk 6, A19): a variable bound only into channel 2 has an identically zero
# column in channel 1's Jacobian and is in neither of its global index lists (D33, Pitfall 24).
# ------------------------------------------------------------------------------------------

function _jt18_experiments()
    trace = PlasmaTrace(_jt_kb_template(); t_ns=[0.0, 1.0, 2.0, 3.0])
    probe = ProbeBeam(lambda_probe_nm=263.25)
    collection = Collection(theta_deg=60.0, k_model=:exact)
    lambda_m = _JT_KB_LAMBDA_NM .* 1e-9
    expt_a = Experiment(trace=trace, probe=probe, collection=collection, lambda_m=lambda_m,
        effects=(WavelengthCalibration(lambda_offset_nm=0.02), SpectralIRF(fwhm_nm=0.08)))
    expt_b = Experiment(trace=trace, probe=probe, collection=collection, lambda_m=lambda_m,
        effects=(WavelengthCalibration(lambda_offset_nm=0.03), SpectralIRF(fwhm_nm=0.10)))
    return expt_a, expt_b
end

@testset "JT18: a variable bound only into channel 2 is invisible to channel 1's Jacobian (D33)" begin
    expt_a, expt_b = _jt18_experiments()
    calib_idx = findfirst(e -> e isa WavelengthCalibration, expt_a.effects)

    v_TD = FittedVariable("T_D"; bounds=(50.0, 800.0), init=200.0, time_varying=true)
    v_dlam_b = FittedVariable("dlam_b"; bounds=(-0.2e-9, 0.2e-9), init=0.02e-9)

    pspec = ParameterSpec((expt_a, expt_b); variables=[v_TD, v_dlam_b],
        bindings=["T_D" => "ions.D.T_eV",
            "dlam_b" => (channel=2, effect=calib_idx, field=:offset)])

    working_a = _jt_working(expt_a, pspec)
    theta0 = flatten(pspec)
    data_a = _jt_data(working_a, pspec, theta0)
    problem_a = FitProblem(working_a, pspec, data_a; channel=1, name="a")
    theta = _jt_perturb(theta0, 0.02)

    dlam_idx = pspec.offsets[findfirst(v -> v.name == "dlam_b", pspec.variables)]

    Jac = jacobian(problem_a, theta)
    @test !(dlam_idx in Jac.kernel_global_idx)
    @test !(dlam_idx in Jac.chain_global_idx)

    ntheta = pspec.ntheta
    J_ideal, J_dense = _jt_dense_transcription(Jac, problem_a, ntheta)
    @test all(iszero, @view J_ideal[:, dlam_idx])
    @test all(iszero, @view J_dense[:, dlam_idx])
end

# ------------------------------------------------------------------------------------------
# JT19 (Step 4.Q.0): a fitted scalar that reaches the model only through dependents has its
# column. `r` reaches the ion temperature through two dependents, `h` KSmearing's half angle
# through one; neither, nor `ratio`, is bound to anything itself.
# ------------------------------------------------------------------------------------------

@testset "JT19: a scalar read only by dependents" begin
    trace = PlasmaTrace(_jt_p2_template(); t_ns=[0.0, 1.0, 2.0])
    probe = ProbeBeam(lambda_probe_nm=263.25)
    collection = Collection(theta_deg=60.0, k_model=:exact)
    lambda_m = collect(range(262.5, 264.0; length=8)) .* 1e-9
    expt = Experiment(trace=trace, probe=probe, collection=collection, lambda_m=lambda_m,
        effects=(KSmearing(half_angle_deg=2.0, nodes=3), Sensitivity(scale=1.0e-6)))

    v_Te = FittedVariable("Te"; bounds=(100.0, 800.0), init=400.0, time_varying=true)
    v_r = FittedVariable("r"; bounds=(0.1, 0.9), init=0.5)
    v_h = FittedVariable("h"; bounds=(0.5, 4.0), init=2.0)
    pspec = ParameterSpec(expt; variables=[v_Te, v_r, v_h],
        dependents=["ratio" => "0.8 * r", "Ti" => "ratio * Te", "half" => "h * 0.017453292519943295"],
        bindings=["Te" => "electrons.e.T_eV", "Ti" => "ions.D.T_eV", "half" => (1, :half_angle)])

    working = _jt_working(expt, pspec)
    theta0 = flatten(pspec)
    data = _jt_data(working, pspec, theta0)
    problem = FitProblem(working, pspec, data)
    theta = _jt_perturb(theta0, 0.02)

    ntheta = pspec.ntheta
    idx_r = pspec.offsets[2]
    idx_h = pspec.offsets[3]

    Jac = jacobian(problem, theta)
    J_oracle = ForwardDiff.jacobian(th -> residuals(problem, th), theta)
    _, J_dense = _jt_dense_transcription(Jac, problem, ntheta)

    @test Jac.kernel_global_idx == [idx_r, idx_h]
    @test maximum(abs, @view J_oracle[:, idx_r]) > 0
    @test maximum(abs, @view J_oracle[:, idx_h]) > 0

    worst = 0.0
    worst_col = 0
    for k in 1:ntheta
        colref = @view J_oracle[:, k]
        colours = @view J_dense[:, k]
        floor_k = 1e-10 * maximum(abs, colref)
        relerr = maximum(abs.(colours .- colref) ./ max.(abs.(colref), floor_k))
        if relerr > worst
            worst = relerr
            worst_col = k
        end
        @test relerr <= 1e-10
    end
    @info "JT19 worst relative error" worst worst_col idx_r idx_h
end

# ------------------------------------------------------------------------------------------
# Phase O, Step O.3: the forward model handed from the residuals to the Jacobian (JT20 to JT23)
# ------------------------------------------------------------------------------------------

using TRUST: _full_residuals, _full_residuals_model, _jacobian, _chain_reads, _HeldModel, _NO_MODEL,
    _chain_global_column, _gauss_newton_diagonal, _gauss_newton_floor, _cgls

# Every field of two FitJacobians the same, bit for bit (isequal tells -0.0 from 0.0 and takes NaN for NaN).
_jt_same_jacobian(a::FitJacobian, b::FitJacobian) =
    all(f -> isequal(getfield(a, f), getfield(b, f)), fieldnames(typeof(a)))

@testset "JT20: the model handed over (P2, P3)" begin
    problem, theta0 = _jt_p3_problem()
    nl, nt = length(problem.experiment.lambda), length(problem.experiment.t)
    @test _chain_reads(problem) == (true, true)
    for theta in (theta0, theta0 .+ 0.05 .* sin.(1:length(theta0)))
        r, held = _full_residuals_model(problem, theta)
        @test isequal(r, _full_residuals(problem, theta))
        @test held.given
        @test isequal(held.theta, theta) && held.theta !== theta
        @test size(held.ideal) == (nl, nt)
        @test size(held.smeared) == (nl, nt)
        @test _jt_same_jacobian(_jacobian(problem, theta, JACOBIAN_CHUNK, held), jacobian(problem, theta))
    end

    # P2: every fitted variable is on a plasma leaf, so neither streak is read and neither is held
    p2, theta2 = _jt_p2_problem()
    @test _chain_reads(p2) == (false, false)
    r2, held2 = _full_residuals_model(p2, theta2)
    @test isequal(r2, _full_residuals(p2, theta2))
    @test held2.given && size(held2.ideal) == (0, 0) && size(held2.smeared) == (0, 0)
    @test _jt_same_jacobian(_jacobian(p2, theta2, JACOBIAN_CHUNK, held2), jacobian(p2, theta2))

    # P3 with only T_e and numer0 fitted: neither is read, and numer0's column is P3's own at the same numer0
    expt = _jt_p3_expt()
    rational_idx = findfirst(e -> e isa RationalBackground, expt.effects)
    pspec2 = ParameterSpec(expt;
        variables=[FittedVariable("T_e"; bounds=(100.0, 800.0), init=400.0, time_varying=true),
            FittedVariable("numer0"; bounds=(5.0, 50.0), init=20.0)],
        bindings=["T_e" => "electrons.e.T_eV", "numer0" => (rational_idx, :numerator, 1)])
    working = _jt_working(expt, pspec2)
    th0 = flatten(pspec2)
    prob_small = FitProblem(working, pspec2, _jt_data(working, pspec2, th0))
    th_small = _jt_perturb(th0, 0.02)
    k3 = findfirst(==(problem.pspec.offsets[6]), _jacobian(problem, theta0, JACOBIAN_CHUNK, _NO_MODEL).chain_global_idx)
    th_small[pspec2.offsets[2]] = theta0[problem.pspec.offsets[6]]
    @test _chain_reads(prob_small) == (false, false)
    rs, helds = _full_residuals_model(prob_small, th_small)
    @test helds.given && size(helds.ideal) == (0, 0) && size(helds.smeared) == (0, 0)
    Js = _jacobian(prob_small, th_small, JACOBIAN_CHUNK, helds)
    @test _jt_same_jacobian(Js, jacobian(prob_small, th_small))
    J3 = jacobian(problem, theta0)
    @test isequal(Js.chain_globals[1], J3.chain_globals[k3])

    # dual numbers: no model is given
    dual = [ForwardDiff.Dual{Nothing}(x, 1.0) for x in theta0]
    _, held_dual = _full_residuals_model(problem, dual)
    @test held_dual === _NO_MODEL

    # each background's column, built with no streak held, has the streak's size
    lambda = problem.experiment.lambda
    Q0 = zeros(0, 0)
    curve0 = ones(nl)
    mk(field, element) = Binding("b", 1, :effect, TRUST._DUMMY_LEAF_PATH, 0, 1, field, element, 1.0, "")
    colc = _chain_global_column(ConstantBackground(level=3.0), mk(:level, 1), lambda, nt, Float64, Q0, curve0)
    @test colc == ones(nl, nt)
    poly = PolynomialBackground(coefficients=(1.0, 2.0, 3.0))
    s = (lambda .- (first(lambda) + last(lambda)) / 2) ./ ((last(lambda) - first(lambda)) / 2)
    for k in 1:3
        colp = _chain_global_column(poly, mk(:coefficients, k), lambda, nt, Float64, Q0, curve0)
        @test size(colp) == (nl, nt)
        @test colp == repeat(s .^ (k - 1), outer=(1, nt))
    end
    img = reshape(collect(1.0:(nl * nt)), nl, nt)
    @test _chain_global_column(ImageBackground(image=img, scale=2.0), mk(:scale, 1), lambda, nt, Float64, Q0,
        curve0) === img
end

@testset "JT21: a model of another theta is refused (P3)" begin
    problem, theta = _jt_p3_problem()
    _, held = _full_residuals_model(problem, theta)
    other = copy(theta)
    other[3] = nextfloat(other[3])
    @test_throws ArgumentError _jacobian(problem, other, JACOBIAN_CHUNK, held)
    @test_throws "the forward model handed over was evaluated at another theta" _jacobian(problem, other,
        JACOBIAN_CHUNK, held)
    @test _jacobian(problem, theta, JACOBIAN_CHUNK, held) isa FitJacobian
end

@testset "JT22: an effect no binding rebuilds keeps its operator (P3)" begin
    problem, theta = _jt_p3_problem()
    template = problem.experiment
    expt = unflatten(template, problem.pspec, theta)
    idx(T) = findfirst(e -> e isa T, template.effects)
    ti = idx(TemporalIRF)
    @test template.operators[ti] !== nothing
    @test expt.operators[ti] === template.operators[ti]
    for T in (SpectralIRF, Sensitivity, RationalBackground)
        i = idx(T)
        @test expt.operators[i] !== template.operators[i]
        @test isequal(expt.operators[i], TRUST._prepare(expt.effects[i], expt.lambda, expt.t))
    end
    dual = [ForwardDiff.Dual{Nothing}(x, 1.0) for x in theta]
    expt_d = unflatten(template, problem.pspec, dual)
    for i in eachindex(template.effects)
        template.operators[i] === nothing && continue
        @test expt_d.operators[i] !== template.operators[i]
    end
end

@testset "JT23: the second step of Levenberg-Marquardt (P3)" begin
    problem, theta = _jt_p3_problem()
    one_step = solve(problem, LevenbergMarquardt(iterations=1); start=theta)
    y = copy(one_step.theta)
    mu = Float64[]
    second = solve(problem, LevenbergMarquardt(iterations=2); start=theta, mu_trace=mu)
    @test length(second.trajectory) == 3          # both steps were accepted
    opt = LevenbergMarquardt()
    r = _full_residuals(problem, y)
    J = jacobian(problem, y)
    g = zeros(length(y))
    jtvp!(g, problem, J, r)
    dg = _gauss_newton_floor(_gauss_newton_diagonal(problem, J))
    delta, _ = _cgls(problem, J, r, g, mu[2], opt.cgls_tol, opt.cgls_maxiter; precond=dg .+ mu[2])
    @test maximum(abs, (y .+ delta) .- second.theta) <= 1e-6 * maximum(abs, delta)
    @test second.chi2 === chi2(problem, second.theta)
    @test only(second.channels).chi2 === chi2(problem, second.theta)
end

# ------------------------------------------------------------------------------------------
# JT24 to JT26 (Phase O, Step O.5, spec Section 8): the folded Jacobian and the matrices assembled by bins, against the references
# of test/fixtures/folded_fixture.jl (written from Step O.4's code). The bounds are tight on purpose (OQ-77 allows rounding and
# nothing more): 1e-13 for a product or a matrix (Level 2 read at most 4.8e-16 and 8.3e-16), 1e-11 for one step solved to 1e-13
# (read 7.5e-13), 1e-5 of a standard deviation and 1e-12 of the objective for a whole fit (read 1.5e-10 and 2.8e-14).
# ------------------------------------------------------------------------------------------

_jt_three_points(theta) = (theta, theta .+ 0.1 .* cos.(1:length(theta)), theta .- 0.1 .* cos.(1:length(theta)))

@testset "JT24: the folded Jacobian's products and the assembled matrices, three points (P2, P3)" begin
    for (name, (problem, theta)) in (("P2", _jt_p2_problem()), ("P3", _jt_p3_problem()))
        for x in _jt_three_points(theta)
            m = _ff_products(problem, x)
            @info "JT24 $name" m
            @test m.forward <= 1e-13
            @test m.adjoint <= 1e-13
            @test m.all_rows <= 1e-13
            @test m.data_rows <= 1e-13
            @test m.same_diagonal
        end
        J = jacobian(problem, theta)
        F = TRUST._folded(J)
        @test J.Klambda !== nothing
        @test F.Klambda === nothing
        @test F.chain_globals === J.chain_globals
        @test F.response === J.response
        @test F.Kt === J.Kt
        @test TRUST._folded(F) === F
    end
end

@testset "JT25: one step of the inner solver, folded and not (P2, P3)" begin
    for (name, (problem, theta)) in (("P2", _jt_p2_problem()), ("P3", _jt_p3_problem()))
        for x in _jt_three_points(theta)
            m = _ff_step(problem, x)
            @info "JT25 $name" m
            @test m <= 1e-11
        end
    end
end

@testset "JT26: whole Levenberg-Marquardt fits, folded and not (P3)" begin
    problem, theta = _jt_p3_problem()
    m = _ff_fits(problem, theta)
    @info "JT26" m
    @test m.sigma <= 1e-5
    @test m.of_start <= 1e-12
end
