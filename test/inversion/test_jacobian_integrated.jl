# Step 4.P.2: the Jacobian of the model averaged over each time window (Phase 4.P; OQ-73). Gate "integrated jacobian",
# rows WJ1 to WJ8. The oracle is ForwardDiff.jacobian of _full_residuals, which differentiates the integrated forward
# model itself and shares nothing with the composition; the tolerances are JT1's, JT2's and JT4's.

using Test
using TRUST
using TRUST: jvp!, jtvp!, _full_residuals, _gauss_newton_diagonal, FitJacobian
import ForwardDiff
using LinearAlgebra: dot
using Random: Xoshiro
include(joinpath(@__DIR__, "..", "fixtures", "folded_fixture.jl"))

# Seven windows (ns): four that meet, a gap, one alone, a gap, two that meet; or seven equal ones that meet.
function _wj_windows(gap::Bool)
    gap || return collect(0.0:0.5:3.0), collect(0.5:0.5:3.5)
    return [0.0, 0.4, 0.8, 1.4, 2.5, 3.5, 4.0], [0.4, 0.8, 1.4, 2.0, 3.0, 4.0, 4.5]
end

# One channel's experiment: an in-kernel global, a spectral response, a per-bin amplitude with a curve, a background.
function _wj_expt(trace, integration; lambda, amplitude)
    return Experiment(; trace, probe=ProbeBeam(lambda_probe_nm=263.25), collection=Collection(theta_deg=60.0, k_model=:exact),
        lambda_m=lambda, integration=integration,
        effects=(KSmearing(half_angle_deg=2.0, nodes=3), SpectralIRF(fwhm_nm=0.08),
            Sensitivity(scale=amplitude, lambda_nm=[262.0, 263.25, 264.5], response=[0.8, 1.0, 0.9]), ConstantBackground(level=5.0)))
end

# Fitted: T_e per bin; u per bin on an interval that ends inside the meeting windows; fD, a scalar bound to a leaf and
# read by the dependent T_i; half, an in-kernel parameter; amp per bin; level and sig, chain globals.
function _wj_problem(; substeps=3, gap=true, on=true, joint=false, regularized=false, scheduler=:auto)
    starts, ends = _wj_windows(gap)
    t = (starts .+ ends) ./ 2 .+ 0.03 .* [1, -1, 1, 0, 1, -1, 1]
    b = on ? TimeBinIntegration(t_ns=t, starts_ns=starts, ends_ns=ends, substeps=substeps) : nothing
    template = Plasma(; n_e_cm3=3e19, electrons=[electrons(T_eV=400.0)],
        ions=[ion(name="D", mass_amu=2.014, charge=1, T_eV=200.0, fraction=0.7),
              ion(name="C", mass_amu=12.0, charge=6, T_eV=200.0, fraction=0.3)])
    trace = PlasmaTrace(template; t_ns=t)
    amplitude = 1.0e-6 .* [1.0, 1.2, 0.8, 1.1, 1.0, 0.9, 1.3]
    e1 = _wj_expt(trace, b; lambda=collect(range(262.9e-9, 263.6e-9; length=12)), amplitude)
    expts = joint ? (e1, _wj_expt(trace, b; lambda=collect(range(262.5e-9, 264.0e-9; length=9)), amplitude=fill(2.0e-6, 7))) : (e1,)

    variables = [FittedVariable("T_e"; bounds=(100.0, 800.0), init=400.0, time_varying=true),
        FittedVariable("u"; bounds=(-300.0, 300.0), init=20.0, time_varying=true, interval=1),
        FittedVariable("amp"; bounds=(1e-7, 1e-5), init=1e-6, time_varying=true),
        FittedVariable("fD"; bounds=(0.3, 0.9), init=0.7), FittedVariable("half"; bounds=(0.001, 0.2), init=0.035),
        FittedVariable("level"; bounds=(0.0, 50.0), init=5.0), FittedVariable("sig"; bounds=(1e-11, 2e-10), init=3.5e-11)]
    dependents = ["T_i" => "fD * T_e * (1 + 0.1*t)"]
    target(effect, field) = (channel=1, effect=effect, field=field)
    bindings = Any["T_e" => "electrons.e.T_eV", "u" => "ions.D.u_kms", "T_i" => "ions.D.T_eV", "fD" => "ions.D.fraction",
        "amp" => target(3, :scale), "half" => target(1, :half_angle), "level" => target(4, :level), "sig" => target(2, :sigma)]
    pspec = ParameterSpec(expts; variables, dependents, bindings,
        intervals=[FitInterval("early", trace.axis; t_range_ns=(0.0, 1.2))])
    theta = flatten(pspec)
    theta .+= 0.1 .* sin.(1.7 .* eachindex(theta))
    reg = regularized ? Regularizer([RegularizerTerm(pspec; select="T_e", operator=:D2, normalization=:relative)]; weight=1e-2) : nothing

    problems = ntuple(length(expts)) do c
        e = expts[c]
        w = Experiment(; trace=pspec.trace, probe=e.probe, collection=e.collection, lambda_m=e.lambda, effects=e.effects, integration=b)
        image = measure(unflatten(w, pspec, theta; channel=c))
        mask = trues(size(image))
        mask[3, 2] = false
        data = StreakData(lambda_m=w.lambda, t_s=w.t, image=0.97 .* image, sigma=sqrt.(image .+ 1), mask=collect(mask))
        FitProblem(w, pspec, data; scheduler, channel=c, name="c$c", regularizer=joint ? nothing : reg)
    end
    return (joint ? JointFitProblem(problems; weights=[1.0, 0.5], regularizer=reg) : problems[1]), theta
end

# J column by column through jvp!, and row by row through jtvp!.
function _wj_dense(problem, J, nrows)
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

function _wj_oracle(problem, theta)
    f(x) = _full_residuals(problem, x)
    return ForwardDiff.jacobian(f, theta, ForwardDiff.JacobianConfig(f, theta, ForwardDiff.Chunk{6}()))
end

# JT1's measure: the worst relative error of any column, floored at 1e-10 of the column's largest entry.
function _wj_worst(A, B)
    return maximum(axes(B, 2)) do k
        top = maximum(abs, view(B, :, k))
        top == 0 ? Inf : maximum(abs.(A[:, k] .- B[:, k]) ./ max.(abs.(B[:, k]), 1e-10 * top))
    end
end

@testset "WJ1: against ForwardDiff, gaps or none" begin
    for (substeps, gap) in ((3, true), (2, false))
        problem, theta = _wj_problem(; substeps, gap)
        J = jacobian(problem, theta)
        oracle = _wj_oracle(problem, theta)
        by_column, by_row = _wj_dense(problem, J, problem.npixels)
        worst = _wj_worst(by_column, oracle)
        @info "WJ1" substeps gap worst
        @test worst <= 1e-10
        @test isapprox(by_row, by_column; rtol=1e-12)
        # which neighbours reach which window: none across a gap or beyond the ends
        reach = [(size(J.previous_blocks[k], 2) > 0, size(J.next_blocks[k], 2) > 0) for k in 1:7]
        @test reach == (gap ? [(false, true), (true, true), (true, true), (true, false), (false, false), (false, true), (true, false)] :
                        [(k > 1, k < 7) for k in 1:7])
        # and the neighbours' columns are not small on this fixture
        @test maximum(abs, J.next_blocks[1]) > 1e-2 * maximum(abs, J.blocks[1])
    end
end

@testset "WJ2: the adjoint identity" begin
    problem, theta = _wj_problem()
    J = jacobian(problem, theta)
    rng = Xoshiro(20261212)
    for _ in 1:3
        v, w = randn(rng, problem.pspec.ntheta), randn(rng, problem.npixels)
        @test isapprox(dot(jvp!(zeros(problem.npixels), problem, J, v), w), dot(v, jtvp!(zeros(length(v)), problem, J, w)); rtol=1e-12)
    end
end

@testset "WJ3: the Gauss-Newton diagonal against the dense one" begin
    for regularized in (false, true)
        problem, theta = _wj_problem(; regularized)
        J = jacobian(problem, theta)
        oracle = _wj_oracle(problem, theta)
        @test isapprox(_gauss_newton_diagonal(problem, J), vec(sum(abs2, oracle; dims=1)); rtol=1e-10)
    end
end

@testset "WJ4: threads change nothing" begin
    (a, theta), (b, _) = _wj_problem(), _wj_problem(; scheduler=:serial)
    Ja, Jb = jacobian(a, theta), jacobian(b, theta)
    for field in (:blocks, :previous_blocks, :next_blocks, :kernel_globals, :chain_globals, :chain_blocks)
        @test getfield(Ja, field) == getfield(Jb, field)
    end
end

@testset "WJ5: a joint problem" begin
    problem, theta = _wj_problem(; joint=true, regularized=true)
    J = jacobian(problem, theta)
    oracle = _wj_oracle(problem, theta)
    by_column, by_row = _wj_dense(problem, J, size(oracle, 1))
    @test _wj_worst(by_column, oracle) <= 1e-10
    @test isapprox(by_row, by_column; rtol=1e-12)
    @test isapprox(_gauss_newton_diagonal(problem, J), vec(sum(abs2, oracle; dims=1)); rtol=1e-10)

    # every channel's experiment carries the same integration, or the joint problem is refused
    two = _wj_problem(; joint=true)[1].channels
    e = two[2].experiment
    bare = Experiment(; trace=e.trace, probe=e.probe, collection=e.collection, lambda_m=e.lambda, effects=e.effects)
    other = FitProblem(bare, two[2].pspec, two[2].data; channel=2, name="c2")
    @test_throws "every channel must carry the same time-bin integration" JointFitProblem((two[1], other))
end

@testset "WJ6: without an integration" begin
    problem, theta = _wj_problem(; on=false)
    J = jacobian(problem, theta)
    @test isempty(J.previous_blocks) && isempty(J.next_blocks)
    # the thirteen-argument form, which earlier rows call, is the Jacobian without neighbours
    K = FitJacobian{Float64}(ntuple(i -> getfield(J, i), 13)...)
    @test isempty(K.previous_blocks) && isempty(K.next_blocks)
    v = collect(range(-1.0, 1.0; length=length(theta)))
    @test jvp!(zeros(problem.npixels), problem, K, v) == jvp!(zeros(problem.npixels), problem, J, v)
end

@testset "WJ7: the gradient against finite differences" begin
    problem, theta = _wj_problem(; regularized=true)
    g = gradient!(zeros(length(theta)), problem, theta)
    f(x) = sum(abs2, _full_residuals(problem, x))
    h = 1e-5
    fd = map(eachindex(theta)) do k
        up, down = copy(theta), copy(theta)
        up[k] += h
        down[k] -= h
        (f(up) - f(down)) / (2h)
    end
    @test isapprox(g, fd; rtol=1e-6)
end

@testset "WJ8: the uncertainty reports take it unchanged" begin
    problem, theta = _wj_problem()
    oracle = _wj_oracle(problem, theta)
    JtJ = normal_matrices(problem, theta)[1]
    @test isapprox(JtJ, transpose(oracle) * oracle; rtol=1e-10)
end

# ------------------------------------------------------------------------------------------
# WJ9 and WJ12 (Phase O, Step O.5, spec Section 8): the folded Jacobian and the matrices assembled by bins under the integration
# (neighbours' blocks, per-bin amplitudes, scalars that are both kernel and chain globals), against test/fixtures/folded_fixture.jl.
# Bounds as in JT24 to JT26: tight on purpose. Level 2 read at most 4.8e-16 and 8.3e-16 (WJ9), 7.5e-13 (WJ12's steps).
# ------------------------------------------------------------------------------------------

_wj_three_points(theta) = (theta, theta .+ 0.1 .* cos.(1:length(theta)), theta .- 0.1 .* cos.(1:length(theta)))

@testset "WJ9: the folded Jacobian's products and the assembled matrices, three points" begin
    for (name, (problem, theta)) in (("plain", _wj_problem()), ("joint, regularized", _wj_problem(; joint=true, regularized=true)))
        for x in _wj_three_points(theta)
            m = _ff_products(problem, x)
            @info "WJ9 $name" m
            @test m.forward <= 1e-13
            @test m.adjoint <= 1e-13
            @test m.all_rows <= 1e-13
            @test m.data_rows <= 1e-13
            @test m.same_diagonal
        end
        J = jacobian(problem, theta)
        F = TRUST._folded(J)
        chans = J isa FitJacobian ? (J,) : J.channels
        fchans = F isa FitJacobian ? (F,) : F.channels
        for (a, b) in zip(chans, fchans)
            @test a.Klambda !== nothing
            @test b.Klambda === nothing
            @test b.chain_globals === a.chain_globals
            @test b.response === a.response
            @test b.Kt === a.Kt
            @test !isempty(b.previous_blocks)
        end
        @test TRUST._folded(F) === F
    end
end

@testset "WJ12: one inner step and whole fits, folded and not, under the integration" begin
    for (problem, theta) in (_wj_problem(), _wj_problem(; joint=true, regularized=true))
        for x in _wj_three_points(theta)
            m = _ff_step(problem, x)
            @info "WJ12 step" m
            @test m <= 1e-11
        end
    end
    problem, theta = _wj_problem()
    m = _ff_fits(problem, theta)
    @info "WJ12 fits" m
    @test m.sigma <= 1e-5
    @test m.of_start <= 1e-12
end

# ------------------------------------------------------------------------------------------
# WJ10, WJ11 and WJ13 (Phase O, Step O.7, spec Section 10): which rows of the trace the window pass differentiates, one
# sweep or several, and the one case in which the digits may move (a shape's parameter or an ion's charge bound beside more
# than eight rows and parameters).
# ------------------------------------------------------------------------------------------

# WJ10's spec: three bins, a super-Gaussian electron, ions D and C; T_e fitted, the rest held, three dependents.
function _wj10_pspec(; fitted=String[])
    template = Plasma(; n_e_cm3=3e19, electrons=[electrons(T_eV=400.0, f=SuperGaussian(3.0))],
        ions=[ion(name="D", mass_amu=2.014, charge=1, T_eV=200.0, fraction=0.7),
              ion(name="C", mass_amu=12.011, charge=4, T_eV=150.0, fraction=0.3)])
    trace = PlasmaTrace(template; t_ns=[0.2, 0.7, 1.2])
    expt = Experiment(; trace, probe=ProbeBeam(lambda_probe_nm=263.25), collection=Collection(theta_deg=60.0, k_model=:exact),
        lambda_m=collect(range(262.9e-9, 263.6e-9; length=4)), effects=())
    var(name, lo, hi, init) = FittedVariable(name; bounds=(lo, hi), init=init, time_varying=true, vary=name in fitted)
    variables = [FittedVariable("T_e"; bounds=(100.0, 800.0), init=400.0, time_varying=true),
        var("n", 1e19, 1e20, 3e19), var("m", 2.0, 5.0, 3.0), var("Z", 1.0, 6.0, 4.0), var("u", -300.0, 300.0, 20.0),
        var("x", 0.01, 0.9, 0.3)]
    dependents = ["T_i" => "0.5 * T_e", "T_c" => "100 + 10*t", "f" => "1 - x"]
    bindings = Any["T_e" => "electrons.e.T_eV", "n" => "n_e_cm3", "m" => "electrons.e.f.m", "Z" => "ions.C.charge",
        "u" => "ions.D.u_kms", "x" => "ions.C.fraction", "T_i" => "ions.D.T_eV", "T_c" => "ions.C.T_eV", "f" => "ions.D.fraction"]
    return ParameterSpec((expt,); variables, dependents, bindings)
end

_wj10_rows(pspec) = sort!([join(pspec.trace.paths[b.row].segments, ".") for b in TRUST._window_leaves(pspec)])

@testset "WJ10: which rows of the trace the window pass keeps" begin
    # T_e fitted only: the temperatures of the electrons and of D (through T_i), and, fitted or not, the exponent and the charge
    @test _wj10_rows(_wj10_pspec()) == ["electrons.e.T", "electrons.e.f.m", "ions.C.charge", "ions.D.T"]
    @test _wj10_rows(_wj10_pspec(; fitted=["u"])) == ["electrons.e.T", "electrons.e.f.m", "ions.C.charge", "ions.D.T", "ions.D.u"]
    @test _wj10_rows(_wj10_pspec(; fitted=["u", "x"])) ==
          ["electrons.e.T", "electrons.e.f.m", "ions.C.charge", "ions.C.fraction", "ions.D.T", "ions.D.fraction", "ions.D.u"]
    # one binding a row, in the order of the bindings; the rule reads the deck, never a value
    leaves = TRUST._window_leaves(_wj10_pspec())
    @test length(unique(b.row for b in leaves)) == length(leaves) == 4
end

# every number the same to the last bit, array by array (a vector of matrices, a matrix, a vector, nothing)
_wj_same(a::AbstractArray{<:AbstractArray}, b) = size(a) == size(b) && all(_wj_same(x, y) for (x, y) in zip(a, b))
_wj_same(a::AbstractArray, b) = size(a) == size(b) && all(x === y for (x, y) in zip(a, b))
_wj_same(a, b) = a === b

@testset "WJ11: several sweeps and one" begin
    problem, theta = _wj_problem()
    a = jacobian(problem, theta; chunk=1)      # the window pass takes its rows and parameters three at a time
    b = jacobian(problem, theta)               # and all at once
    for f in fieldnames(FitJacobian)
        @test _wj_same(getfield(a, f), getfield(b, f))
    end
end

# WJ13's fixture: exponents and charges bound beside more than eight rows. `exponent` and `charge` are :fitted or :held.
function _ws_problem(; exponent::Symbol, charge::Symbol)
    t = [0.2, 0.7, 1.2]
    b = TimeBinIntegration(t_ns=t, starts_ns=[0.0, 0.5, 1.0], ends_ns=[0.4, 1.0, 1.4], substeps=2)
    template = Plasma(; n_e_cm3=3e19, electrons=[electrons(T_eV=400.0, f=SuperGaussian(2.7))],
        ions=[ion(name="D", mass_amu=2.014, charge=1, T_eV=200.0, fraction=0.7),
              ion(name="C", mass_amu=12.011, charge=4.6, T_eV=150.0, fraction=0.3)])
    trace = PlasmaTrace(template; t_ns=t)
    expt = Experiment(; trace, probe=ProbeBeam(lambda_probe_nm=263.25), collection=Collection(theta_deg=60.0, k_model=:exact),
        lambda_m=collect(range(262.8e-9, 263.7e-9; length=6)), integration=b,
        effects=(WavelengthCalibration(lambda_offset_nm=0.01), Sensitivity(scale=1.0e-6), ConstantBackground(level=5.0)))
    tv(name, lo, hi, init; vary=true) = FittedVariable(name; bounds=(lo, hi), init=init, time_varying=true, vary=vary)
    variables = [tv("n", 1e19, 1e20, 3e19), tv("T_e", 100.0, 800.0, 400.0), tv("T_D", 50.0, 800.0, 200.0),
        tv("u_D", -300.0, 300.0, 20.0), tv("T_C", 50.0, 800.0, 150.0), tv("u_C", -300.0, 300.0, -30.0),
        tv("x", 0.01, 0.9, 0.3), tv("m", 2.0, 5.0, 2.7; vary=exponent === :fitted), tv("Z", 1.0, 6.0, 4.6; vary=charge === :fitted),
        FittedVariable("dlam"; bounds=(-2e-10, 2e-10), init=1e-11)]
    bindings = Any["n" => "n_e_cm3", "T_e" => "electrons.e.T_eV", "T_D" => "ions.D.T_eV", "u_D" => "ions.D.u_kms",
        "T_C" => "ions.C.T_eV", "u_C" => "ions.C.u_kms", "x" => "ions.C.fraction", "m" => "electrons.e.f.m",
        "Z" => "ions.C.charge", "f" => "ions.D.fraction", "dlam" => (channel=1, effect=1, field=:offset)]
    pspec = ParameterSpec((expt,); variables, dependents=["f" => "1 - x"], bindings)
    theta = flatten(pspec)
    theta .+= 0.1 .* sin.(1.7 .* eachindex(theta))
    w = Experiment(; trace=pspec.trace, probe=expt.probe, collection=expt.collection, lambda_m=expt.lambda, effects=expt.effects,
        integration=b)
    image = measure(unflatten(w, pspec, theta; channel=1))
    data = StreakData(lambda_m=w.lambda, t_s=w.t, image=0.97 .* image, sigma=sqrt.(image .+ 1))
    return FitProblem(w, pspec, data; channel=1, name="ws"), theta
end

# the largest change of an entry, over the largest entry of its block or matrix, over every field of two Jacobians
function _ws_compare(a, b)
    worst, moved = 0.0, 0
    for f in fieldnames(FitJacobian)
        x, y = getfield(a, f), getfield(b, f)
        blocks = x isa AbstractArray{<:AbstractArray} ? zip(x, y) : x isa AbstractArray{<:AbstractFloat} ? ((x, y),) : ()
        for (u, v) in blocks
            size(u) == size(v) || return (Inf, typemax(Int))
            isempty(u) && continue
            scale = maximum(abs, v)
            moved += count(((p, q),) -> p !== q, zip(u, v))
            scale == 0 || (worst = max(worst, maximum(abs.(u .- v)) / scale))
        end
        x isa AbstractArray{<:Number} || x isa AbstractArray{<:AbstractArray} || x == y || return (Inf, typemax(Int))
    end
    return worst, moved
end

@testset "WJ13: an exponent and a charge bound beside more than eight rows" begin
    for exponent in (:fitted, :held), charge in (:fitted, :held)
        problem, theta = _ws_problem(; exponent, charge)
        @test length(TRUST._window_leaves(problem.pspec)) == 10     # ten rows, one in-kernel parameter: a sweep is eleven wide
        for x in (theta, theta .+ 0.3 .* cos.(1:length(theta)), theta .- 0.3 .* cos.(1:length(theta)))
            worst, moved = _ws_compare(jacobian(problem, x; chunk=1), jacobian(problem, x))
            @info "WJ13" exponent charge worst moved
            @test worst <= 1e-13
        end
    end
end
