# Step 4.P.1: the model averaged over each time window (Phase 4.P; OQ-73). Gate "time-bin integration", rows WI1 to
# WI8. The oracle shares no code with the integration (conventions.md 8.2): a second trace on the fine axis of every
# node, its rows interpolated by the test's own function, each window's columns averaged by hand.

using Test
using TRUST
using TRUST: _bin_kernel!, _window_kernel!, _node_trace, _make_cache, _widen_trace
import ForwardDiff

# Seven windows (ns): four that meet, of three widths; a gap; a window alone between two gaps; two that meet. The axis
# is off each window's midpoint, as an average over source pixels is.
const _WI_STARTS = [0.0, 0.4, 0.8, 1.4, 2.5, 3.5, 4.0]
const _WI_ENDS = [0.4, 0.8, 1.4, 2.0, 3.0, 4.0, 4.5]
const _WI_T = (_WI_STARTS .+ _WI_ENDS) ./ 2 .+ 0.03 .* [1, -1, 1, 0, 1, -1, 1]
const _WI_GAP_AFTER = (4, 5)

_wi_integration(Nm; t=_WI_T, starts=_WI_STARTS, ends=_WI_ENDS) =
    TimeBinIntegration(t_ns=t, starts_ns=starts, ends_ns=ends, substeps=Nm)

function _wi_template(; f=Maxwellian())
    return Plasma(; n_e_cm3=3e19, electrons=[electrons(T_eV=400.0, f=f)],
        ions=[ion(name="D", mass_amu=2.014, charge=1, T_eV=200.0, fraction=0.7),
              ion(name="C", mass_amu=12.0, charge=6, T_eV=200.0, fraction=0.3)])
end

const _WI_ROWS = ["n_e_cm3" => [2.0, 3.0, 5.0, 6.0, 5.0, 4.0, 3.0] .* 1e19,
    "electrons.e.T_eV" => [300.0, 450.0, 500.0, 520.0, 600.0, 580.0, 500.0],
    "ions.D.u_kms" => [0.0, 80.0, 150.0, 60.0, -40.0, 0.0, 30.0]]
const _WI_LAMBDA = collect(range(262.0e-9, 264.5e-9; length=24))
const _WI_SCALE = 1.0e-6 .* [1.0, 1.2, 0.8, 1.1, 1.0, 0.9, 1.3]

_wi_chain(scale) = (KSmearing(half_angle_deg=2.0, nodes=3), SpectralIRF(fwhm_nm=0.15),
    Sensitivity(scale=scale, lambda_nm=[262.0, 263.25, 264.5], response=[0.8, 1.0, 0.9]), ConstantBackground(level=5.0))

function _wi_expt(t, rows; integration=nothing, effects=_wi_chain(_WI_SCALE), template=_wi_template())
    return Experiment(; trace=PlasmaTrace(template; t_ns=t, leaves=rows), probe=ProbeBeam(lambda_probe_nm=263.25),
        collection=Collection(theta_deg=60.0, k_model=:exact), lambda_m=_WI_LAMBDA, effects=effects, integration=integration)
end

# The value of a row at time t (ns) in window k, by OQ-73's words.
function _wi_value(y, t, k)
    t <= _WI_T[1] && return y[1]
    t >= _WI_T[end] && return y[end]
    j = searchsortedlast(_WI_T, t)
    j in _WI_GAP_AFTER && return y[k]
    f = (t - _WI_T[j]) / (_WI_T[j+1] - _WI_T[j])
    return (1 - f) * y[j] + f * y[j+1]
end

# The averaged ideal streak from the fine axis; `effects` must hold no per-bin scale.
function _wi_oracle(Nm, effects)
    q = [(a + (m - 0.5) * (b - a) / Nm, k) for (k, (a, b)) in enumerate(zip(_WI_STARTS, _WI_ENDS)) for m in 1:Nm]
    fine = [key => [_wi_value(y, t, k) for (t, k) in q] for (key, y) in _WI_ROWS]
    F = ideal_streak(_wi_expt(first.(q), fine; effects=effects))
    P = zeros(length(_WI_LAMBDA), length(_WI_T))
    for k in eachindex(_WI_T), m in 1:Nm
        P[:, k] .+= F[:, (k-1)*Nm+m] ./ Nm
    end
    return P
end

@testset "WI1: the windows, the nodes and the interpolation" begin
    b = _wi_integration(2)
    @test b.method === :midpoint && b.substeps == 2
    @test b.t == _WI_T .* 1e-9 && b.starts == _WI_STARTS .* 1e-9 && b.ends == _WI_ENDS .* 1e-9
    # window 1: nodes 0.1 (before t[1] = 0.23, held) and 0.3 (toward bin 2, t[2] = 0.57)
    @test b.left[:, 1] == [1, 1] && b.fraction[1, 1] == 0.0
    @test isapprox(b.fraction[2, 1], (0.3 - 0.23) / (0.57 - 0.23); rtol=1e-12)
    # window 4: nodes 1.55 (from bin 3, t[3] = 1.13, t[4] = 1.7) and 1.85 (a gap follows: held at bin 4)
    @test b.left[:, 4] == [3, 4] && b.fraction[2, 4] == 0.0
    @test isapprox(b.fraction[1, 4], (1.55 - 1.13) / (1.7 - 1.13); rtol=1e-12)
    # window 5 stands between two gaps; window 7's second node lies beyond the axis
    @test b.held == [false, false, false, false, true, false, false]
    @test b.fraction[2, 7] == 0.0 && b.left[2, 7] == 7
    @test TimeBinIntegration(t_ns=[0.5], starts_ns=[0.0], ends_ns=[1.0]).substeps == 40
    @test TimeBinIntegration(t_ns=[0.5], starts_ns=[0.0], ends_ns=[1.0]).held == [true]
    @test occursin("substeps=2, 7 windows", sprint(show, b))

    @test_throws "method must be :midpoint" TimeBinIntegration(t_ns=[0.5], starts_ns=[0.0], ends_ns=[1.0], method=:source_samples)
    @test_throws "substeps must be >= 1" _wi_integration(0)
    @test_throws "outside its window" _wi_integration(2; t=_WI_T .+ 0.3)
    @test_throws "before window 1 ends" _wi_integration(2; ends=_WI_ENDS .+ 0.1)
    @test_throws "must have one length" _wi_integration(2; ends=_WI_ENDS[1:6])
    @test_throws "start < end" TimeBinIntegration(t_ns=[0.5], starts_ns=[0.5], ends_ns=[0.5])
end

@testset "WI2: without an integration, today's model" begin
    a = _wi_expt(_WI_T, _WI_ROWS)
    @test a.integration === nothing
    b = Experiment(; trace=a.trace, probe=a.probe, collection=a.collection, lambda_m=a.lambda, effects=a.effects)
    @test all(measure(a) .=== measure(b))
    P = similar(ideal_streak(a))
    cache = _make_cache(Float64, length(_WI_LAMBDA))
    foreach(j -> _bin_kernel!(P, a, j, cache), eachindex(_WI_T))
    @test all(P .=== ideal_streak(a))
end

@testset "WI3: the fine-axis oracle" begin
    scalar = _wi_chain(1.0e-6)
    for Nm in (1, 2, 5)
        P = _wi_oracle(Nm, scalar)
        e = _wi_expt(_WI_T, _WI_ROWS; integration=_wi_integration(Nm))
        @test isapprox(ideal_streak(e), P; rtol=1e-13)
        # the chain once, on the average: K_lambda, then the response and the window's own amplitude, then the background
        K = e.operators[2]
        M = (K * P) .* e.operators[3] .* transpose(_WI_SCALE) .+ 5.0
        @test isapprox(measure(e), M; rtol=1e-13)
        # and the average matters on this fixture
        @test maximum(abs, measure(e) .- measure(_wi_expt(_WI_T, _WI_ROWS))) > 0.01 * maximum(M)
    end
end

@testset "WI4: the invariances" begin
    still = [key => fill(y[2], 7) for (key, y) in _WI_ROWS]
    @test isapprox(measure(_wi_expt(_WI_T, still; integration=_wi_integration(5))), measure(_wi_expt(_WI_T, still)); rtol=1e-13)
    mid = (_WI_STARTS .+ _WI_ENDS) ./ 2
    @test isapprox(measure(_wi_expt(mid, _WI_ROWS; integration=_wi_integration(1; t=mid))), measure(_wi_expt(mid, _WI_ROWS)); rtol=1e-12)
    # N = 1 is not off: here the axis is not the midpoint
    @test maximum(abs, measure(_wi_expt(_WI_T, _WI_ROWS; integration=_wi_integration(1))) .- measure(_wi_expt(_WI_T, _WI_ROWS))) >
          1e-3 * maximum(measure(_wi_expt(_WI_T, _WI_ROWS)))
end

@testset "WI5: a line moving linearly in wavelength" begin
    # Dense and cold, so that the window holds the ion feature alone; every species drifts at one speed.
    template = Plasma(; n_e_cm3=1e21, electrons=[electrons(T_eV=100.0)], ions=[ion(name="D", mass_amu=2.014, charge=1, T_eV=100.0)])
    lambda = collect(range(261.5e-9, 264.5e-9; length=1501))
    t, u, Nm = [0.5, 1.5, 2.5], [0.0, 300.0, 600.0], 5
    expt(b) = Experiment(; trace=PlasmaTrace(template; t_ns=t, leaves=["ions.D.u_kms" => u, "electrons.e.u_kms" => u]),
        probe=ProbeBeam(lambda_probe_nm=263.25), collection=Collection(theta_deg=60.0, k_model=:exact), lambda_m=lambda, integration=b)
    function moments(c)
        centre = sum(lambda .* c) / sum(c)
        return sum(c), centre, sum((lambda .- centre) .^ 2 .* c) / sum(c)
    end
    U = ideal_streak(expt(nothing))
    P = ideal_streak(expt(TimeBinIntegration(t_ns=t, starts_ns=[0.0, 1.0, 2.0], ends_ns=[1.0, 2.0, 3.0], substeps=Nm)))
    sweep = (moments(U[:, 3])[2] - moments(U[:, 1])[2]) / 2
    s0, c0, v0 = moments(U[:, 2])
    s, c, v = moments(P[:, 2])
    @test isapprox(s, s0; rtol=1e-5)
    @test abs(c - c0) < 1e-3 * abs(sweep)
    # N equally spaced nodes across a sweep D add the variance D²(1 − 1/N²)/12
    @test isapprox(v - v0, sweep^2 * (1 - 1 / Nm^2) / 12; rtol=1e-4)
end

@testset "WI6: a window held at one bin's values is one evaluation" begin
    e = _wi_expt(_WI_T, _WI_ROWS; integration=_wi_integration(3))
    P = ideal_streak(e)
    @test P[:, 5] == ideal_streak(_wi_expt(_WI_T, _WI_ROWS))[:, 5]
    b = e.integration
    long = TimeBinIntegration(b.method, b.substeps, b.t, b.starts, b.ends, b.left, b.fraction, fill(false, 7))
    @test isapprox(ideal_streak(_wi_expt(_WI_T, _WI_ROWS; integration=long)), P; rtol=1e-14)
    one = TimeBinIntegration(t_ns=[0.4], starts_ns=[0.0], ends_ns=[1.0], substeps=4)
    row = [key => y[1:1] for (key, y) in _WI_ROWS]
    chain = _wi_chain(1.0e-6)
    @test measure(_wi_expt([0.4], row; integration=one, effects=chain)) == measure(_wi_expt([0.4], row; effects=chain))
end

# Behind a function barrier, so that nothing outside the kernels is counted.
function _wi_allocated(kernel!, e::Experiment, ::Type{T}) where {T}
    P = Matrix{T}(undef, length(e.lambda), length(e.t))
    cache = _make_cache(T, length(e.lambda))
    node = _node_trace(e.trace)
    kernel!(P, e, cache, node)
    return @allocated kernel!(P, e, cache, node)
end
_wi_window!(P, e, cache, node) = _window_kernel!(P, e, e.integration, 2, cache, node)
_wi_bin!(P, e, cache, node) = _bin_kernel!(P, e, 2, cache)

@testset "WI7: allocations" begin
    D = ForwardDiff.Dual{Nothing,Float64,8}
    widened(e, T) = Experiment(; trace=_widen_trace(e.trace, T), probe=e.probe, collection=e.collection, lambda_m=e.lambda,
        effects=e.effects, integration=e.integration)
    plain = _wi_expt(_WI_T, _WI_ROWS; integration=_wi_integration(4), effects=())
    @test _wi_allocated(_wi_window!, plain, Float64) == 0
    @test _wi_allocated(_wi_window!, widened(plain, D), D) == 0
    # a shape that allocates in its own dual evaluation costs the window its nodes' evaluations and nothing more
    shaped = widened(_wi_expt(_WI_T, _WI_ROWS; integration=_wi_integration(4), effects=(), template=_wi_template(f=SuperGaussian(2.5))), D)
    @test _wi_allocated(_wi_window!, shaped, D) == 4 * _wi_allocated(_wi_bin!, shaped, D)
end

@testset "WI8: the experiment carries it" begin
    b = _wi_integration(3)
    e = _wi_expt(_WI_T, _WI_ROWS; integration=b)
    @test ideal_streak(e) == ideal_streak(e; scheduler=:serial)
    @test occursin("integration: TimeBinIntegration", sprint(show, MIME("text/plain"), e))
    @test !occursin("integration", sprint(show, MIME("text/plain"), _wi_expt(_WI_T, _WI_ROWS)))
    @test_throws "cannot stand beside a TemporalIRF" _wi_expt(_WI_T, _WI_ROWS; integration=b, effects=(TemporalIRF(fwhm_ns=0.2),))
    @test_throws "axis disagrees with the trace's at bin 1" _wi_expt(_WI_T .+ 1e-3, _WI_ROWS; integration=b)
    @test_throws "7 windows, but the trace has 3 bins" _wi_expt(_WI_T[1:3], [k => y[1:3] for (k, y) in _WI_ROWS];
        integration=b, effects=())
    # unflatten rebuilds the experiment, at plain numbers with a bound effect and at duals, and keeps the integration
    pspec = ParameterSpec(e; variables=[FittedVariable("Te"; bounds=(100.0, 900.0), init=400.0, time_varying=true),
            FittedVariable("level"; bounds=(0.0, 50.0), init=5.0)], bindings=["Te" => "electrons.e.T_eV", "level" => (4, :level)])
    w = Experiment(; trace=pspec.trace, probe=e.probe, collection=e.collection, lambda_m=e.lambda, effects=e.effects, integration=b)
    @test unflatten(w, pspec, flatten(pspec)).integration === b
    @test unflatten(w, pspec, ForwardDiff.Dual.(flatten(pspec), 1.0)).integration === b
    # no silent derivative of another model before Step 4.P.2
    data = StreakData(lambda_m=w.lambda, t_s=w.t, image=measure(w), sigma=ones(size(measure(w))))
    @test_throws "no Jacobian until Step 4.P.2" jacobian(FitProblem(w, pspec, data), flatten(pspec))
end
