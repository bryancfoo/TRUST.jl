# Step 4.Q.1: the model averaged over a spread of plasma values across the scattering volume (Phase 4.Q; OQ-74). Gate
# "volume gradient", rows VG1 to VG8. The oracle shares no code with the feature (conventions.md 8.2): for each sample
# point the test offsets the leaves' rows itself, in boundary units, builds a trace that holds no spread, and averages
# the ideal streaks by hand.

using Test
using TRUST
using TRUST: _bin_kernel!, _window_kernel!, _node_trace, _make_cache, _widen_trace, LeafRef
import ForwardDiff

const _VG_T = [0.23, 0.57, 1.13, 1.72]
const _VG_LAMBDA = collect(range(262.0e-9, 264.5e-9; length=24))

_vg_template(; f=Maxwellian()) = Plasma(; n_e_cm3=3e19, electrons=[electrons(T_eV=400.0, f=f)],
    ions=[ion(name="D", mass_amu=2.014, charge=1, T_eV=200.0, fraction=0.7),
          ion(name="C", mass_amu=12.0, charge=6, T_eV=200.0, fraction=0.3)])

const _VG_ROWS = ["n_e_cm3" => [2.0, 3.0, 5.0, 6.0] .* 1e19,
    "electrons.e.T_eV" => [300.0, 450.0, 500.0, 520.0],
    "ions.D.u_kms" => [0.0, 80.0, 150.0, 60.0]]

_vg_chain() = (KSmearing(half_angle_deg=2.0, nodes=3), SpectralIRF(fwhm_nm=0.15), Sensitivity(scale=1.0e-6),
    ConstantBackground(level=5.0))

# Each spread: (its key, the leaf's row key, relative or absolute, its values per bin in the row key's unit).
const _VG_DENSITY = ("volume_gradient.relative.n_e", "n_e_cm3", :relative, [0.1, 0.25, 0.3, 0.2])
const _VG_CASES = (
    A=[_VG_DENSITY],
    B=[("volume_gradient.absolute.electrons.e.T_eV", "electrons.e.T_eV", :absolute, [30.0, 50.0, 80.0, 60.0])],
    C=[_VG_DENSITY,
       ("volume_gradient.relative.electrons.e.T", "electrons.e.T_eV", :relative, [-0.1, -0.05, -0.2, -0.15]),
       ("volume_gradient.absolute.ions.D.u_kms", "ions.D.u_kms", :absolute, [40.0, 60.0, 30.0, 80.0])],
    D=[("volume_gradient.relative.ions.C.T", "ions.C.T_eV", :relative, fill(0.2, 4))],
)
# the template's value of a spread leaf that is not a row
const _VG_CONSTANT = Dict("ions.C.T_eV" => 200.0)

_vg_spread_rows(case) = [key => d for (key, _, _, d) in case]

function _vg_expt(rows=_VG_ROWS; t=_VG_T, samples=nothing, effects=_vg_chain(), template=_vg_template(),
                  integration=nothing)
    trace = PlasmaTrace(template; t_ns=t, leaves=rows)
    g = samples === nothing ? nothing : VolumeGradient(trace; samples=samples)
    return Experiment(; trace=trace, probe=ProbeBeam(lambda_probe_nm=263.25),
        collection=Collection(theta_deg=60.0, k_model=:exact), lambda_m=_VG_LAMBDA, effects=effects,
        integration=integration, volume_gradient=g)
end

_vg_case(case; samples=9, kwargs...) = _vg_expt(vcat(_VG_ROWS, _vg_spread_rows(case)); samples=samples, kwargs...)

# The rows (without any spread) at the coordinate s: `values(key)` the leaf's per-bin values, `spread(i)` spread i's.
function _vg_offset_rows(case, s; values, spread)
    keys_ = first.(_VG_ROWS)
    for (_, leaf, _, _) in case
        leaf in keys_ || push!(keys_, leaf)
    end
    rows = Dict(key => values(key) for key in keys_)
    for (i, (_, leaf, kind, _)) in enumerate(case)
        d = spread(i)
        rows[leaf] = kind === :relative ? rows[leaf] .* (1 .+ d .* s) : rows[leaf] .+ d .* s
    end
    return [key => rows[key] for key in keys_]
end

_vg_row(key) = haskey(_VG_CONSTANT, key) ? fill(_VG_CONSTANT[key], 4) : Dict(_VG_ROWS)[key]

function _vg_oracle(case, n; kwargs...)
    P = zeros(length(_VG_LAMBDA), length(_VG_T))
    for q in 1:n
        s = -1 + (2q - 1) / n
        rows = _vg_offset_rows(case, s; values=_vg_row, spread=i -> case[i][4])
        P .+= ideal_streak(_vg_expt(rows; kwargs...)) ./ n
    end
    return P
end

_vg_rel(A, B) = maximum(abs, A .- B) / maximum(abs, B)

@testset "VG1: the paths and the type" begin
    d = [0.1, 0.25, 0.3, 0.2]
    rows = vcat(_VG_ROWS, ["volume_gradient.relative.electrons.e.T_eV" => d,
        "volume_gradient.absolute.electrons.e.T_eV" => 100 .* d, "volume_gradient.absolute.ions.D.u_kms" => 200 .* d])
    trace = PlasmaTrace(_vg_template(); t_ns=_VG_T, leaves=rows)
    @test string.(trace.paths[4:6]) == ["volume_gradient.relative.electrons.e.T",
        "volume_gradient.absolute.electrons.e.T", "volume_gradient.absolute.ions.D.u"]
    @test trace.values[4, :] == d
    @test isapprox(trace.values[5, :], 100 .* d .* 1.602176634e-19; rtol=1e-15)
    @test isapprox(trace.values[6, :], 200 .* d .* 1e3; rtol=1e-15)
    # an SI spread path, as ParameterSpec's rebuild gives it, passes unchanged
    si = PlasmaTrace(_vg_template(); t_ns=_VG_T,
        leaves=[string(trace.paths[i]) => trace.values[i, :] for i in eachindex(trace.paths)[4:6]])
    @test si.values == trace.values[4:6, :]

    bare = PlasmaTrace(_vg_template(); t_ns=_VG_T, leaves=_VG_ROWS)
    same(a, b) = a.n_e == b.n_e && all(map((x, y) -> x.T == y.T && x.u == y.u && x.n == y.n,
        (a.electrons.species..., a.ions.species...), (b.electrons.species..., b.ions.species...)))
    @test all(j -> same(plasma(trace, j), plasma(bare, j)), 1:4)

    c = PlasmaTrace(_vg_template(); t_ns=_VG_T, leaves=vcat(_VG_ROWS, _vg_spread_rows(_VG_CASES.C)))
    g = VolumeGradient(c)
    @test g.samples == 9
    @test g.refs == (LeafRef(:n_e, 0, :n_e, false), LeafRef(:electrons, 1, :T, false), LeafRef(:ions, 1, :u, false))
    @test g.rows == (4, 5, 6)
    @test g.relative == (true, true, false)
    @test sprint(show, g) == "VolumeGradient(samples=9, 3 spreads)"
    one_row(row; template=_vg_template()) = PlasmaTrace(template; t_ns=_VG_T, leaves=[row])
    @test sprint(show, VolumeGradient(one_row("volume_gradient.relative.n_e" => d); samples=3)) ==
          "VolumeGradient(samples=3, 1 spread)"
    printed = sprint(show, MIME("text/plain"), one_row("volume_gradient.relative.electrons.e.T_eV" => fill(0.1, 4)))
    @test occursin("volume_gradient.relative.electrons.e.T: 0.1 to 0.1\n", printed)

    # Build 1: the paths
    spread(key; kw...) = one_row(key => d; kw...)
    @test_throws "is not a spread across the volume" spread("volume_gradient.relativ.n_e")
    @test_throws "is not a spread across the volume" spread("volume_gradient.relative")
    @test_throws "is not a spread across the volume" spread("volume_gradient.relative.volume_gradient.relative.n_e")
    @test_throws "a fraction cannot be spread" spread("volume_gradient.absolute.ions.D.fraction")
    @test_throws "a charge cannot be spread" spread("volume_gradient.absolute.ions.C.charge")
    @test_throws "a shape parameter cannot be spread" spread("volume_gradient.absolute.electrons.e.f.m";
        template=_vg_template(f=SuperGaussian(2.5)))
    @test_throws "a flow cannot have a relative spread" spread("volume_gradient.relative.ions.D.u_kms")
    @test_throws "has no species named" spread("volume_gradient.relative.ions.X.T_eV")
    @test_throws "is not a leaf" spread("volume_gradient.relative.ions.D.foo")
    @test_throws "has no value on a plasma" TRUST._leaf_value(_vg_template(),
        LeafRef(:volume_gradient, 0, :relative, false))
    @test_throws "which a snapshot does not hold" PlasmaTrace([_vg_template(), _vg_template()]; t_ns=[0.0, 1.0],
        leaves=["volume_gradient.relative.n_e"])

    # Build 2: the type
    with_spread = one_row("volume_gradient.relative.n_e" => d)
    @test_throws "samples must be >= 1; got 0" VolumeGradient(with_spread; samples=0)
    @test_throws "the trace holds no spread" VolumeGradient(bare)
    @test_throws "\"electrons.e.T\" has both a relative and an absolute spread" VolumeGradient(trace)
    @test_throws "is NaN at bin 2; a spread must be finite" VolumeGradient(
        one_row("volume_gradient.absolute.n_e_cm3" => [1.0e18, NaN, 1.0e18, 1.0e18]))
    @test_throws "is -1.0 at bin 3; a relative spread must be inside (-1, 1)" VolumeGradient(
        one_row("volume_gradient.relative.n_e" => [0.1, 0.1, -1.0, 0.1]))

    # Build 3: the experiment
    probe, coll = ProbeBeam(lambda_probe_nm=263.25), Collection(theta_deg=60.0, k_model=:exact)
    @test_throws "but volume_gradient is nothing" Experiment(; trace=c, probe=probe, collection=coll,
        lambda_m=_VG_LAMBDA)
    a = PlasmaTrace(_vg_template(); t_ns=_VG_T, leaves=vcat(_VG_ROWS, _vg_spread_rows(_VG_CASES.A)))
    @test_throws "was not built from this trace's spreads" Experiment(; trace=c, probe=probe, collection=coll,
        lambda_m=_VG_LAMBDA, volume_gradient=VolumeGradient(a))
end

@testset "VG2: off" begin
    a = _vg_expt()
    @test a.volume_gradient === nothing
    b = Experiment(; trace=a.trace, probe=a.probe, collection=a.collection, lambda_m=a.lambda, effects=a.effects,
        volume_gradient=nothing)
    @test all(measure(a) .=== measure(b))
    image = measure(a)
    data = StreakData(lambda_m=a.lambda, t_s=a.t, image=image, sigma=sigma(GaussianNoise(a=1.0, b=0.02), image))
    # unflatten writes into its experiment's trace, so each side builds its own
    function res(e)
        pspec = ParameterSpec(e; variables=[FittedVariable("Te"; bounds=(100.0, 900.0), init=400.0,
                time_varying=true)], bindings=["Te" => "electrons.e.T_eV"])
        working = Experiment(; trace=pspec.trace, probe=e.probe, collection=e.collection, lambda_m=e.lambda,
            effects=e.effects, volume_gradient=e.volume_gradient)
        return residuals(FitProblem(working, pspec, data), flatten(pspec))
    end
    bare = _vg_expt()
    explicit = Experiment(; trace=_vg_expt().trace, probe=a.probe, collection=a.collection, lambda_m=a.lambda,
        effects=a.effects, volume_gradient=nothing)
    @test all(res(bare) .=== res(explicit))
    one = ideal_streak(_vg_case(_VG_CASES.C; samples=1))
    off = ideal_streak(_vg_expt())
    @info "VG2: n = 1 against no spread" rel=_vg_rel(one, off)
    @test isapprox(one, off; rtol=1e-13)
end

@testset "VG3: the offset-trace oracle" begin
    off = ideal_streak(_vg_expt())
    for (name, case) in pairs(_VG_CASES), n in (2, 5)
        P = _vg_oracle(case, n)
        e = _vg_case(case; samples=n)
        got = ideal_streak(e)
        @info "VG3: case $name, n = $n" rel=_vg_rel(got, P) change=_vg_rel(got, off)
        @test isapprox(got, P; rtol=1e-13)
        if n == 5
            @test maximum(abs, got .- off) > 1e-3 * maximum(off)
            if name === :C
                M = (e.operators[2] * P) .* 1.0e-6 .+ 5.0
                @info "VG3: measure, case C" rel=_vg_rel(measure(e), M)
                @test isapprox(measure(e), M; rtol=1e-13)
            end
        end
    end
end

@testset "VG4: the invariances" begin
    n = 5
    case = _VG_CASES.C
    with_signs(signs) = [(k, l, kind, signs[i] .* d) for (i, (k, l, kind, d)) in enumerate(case)]
    off = ideal_streak(_vg_expt())
    zeroed = ideal_streak(_vg_case(with_signs((0, 0, 0)); samples=n))
    @info "VG4: zero spreads" rel=_vg_rel(zeroed, off)
    @test isapprox(zeroed, off; rtol=1e-13)
    base = ideal_streak(_vg_case(case; samples=n))
    flipped = ideal_streak(_vg_case(with_signs((-1, -1, -1)); samples=n))
    @info "VG4: all signs flipped" rel=_vg_rel(flipped, base)
    @test isapprox(flipped, base; rtol=1e-13)
    temperature = ideal_streak(_vg_case(with_signs((1, -1, 1)); samples=n))
    @info "VG4: the temperature's sign alone flipped" change=_vg_rel(temperature, base)
    @test maximum(abs, temperature .- base) > 1e-2 * maximum(base)
end

@testset "VG5: a moving line" begin
    # Dense and cold, so that the window holds the ion feature alone; every species drifts at one speed.
    template = Plasma(; n_e_cm3=1e21, electrons=[electrons(T_eV=100.0)],
        ions=[ion(name="D", mass_amu=2.014, charge=1, T_eV=100.0)])
    lambda = collect(range(261.5e-9, 264.5e-9; length=1501))
    n = 5
    function line(u; spread=nothing)
        rows = Pair{String,Vector{Float64}}["ions.D.u_kms" => [u], "electrons.e.u_kms" => [u]]
        if spread !== nothing
            push!(rows, "volume_gradient.absolute.ions.D.u_kms" => [spread],
                "volume_gradient.absolute.electrons.e.u_kms" => [spread])
        end
        trace = PlasmaTrace(template; t_ns=[0.5], leaves=rows)
        g = spread === nothing ? nothing : VolumeGradient(trace; samples=n)
        c = vec(ideal_streak(Experiment(; trace=trace, probe=ProbeBeam(lambda_probe_nm=263.25),
            collection=Collection(theta_deg=60.0, k_model=:exact), lambda_m=lambda, volume_gradient=g)))
        centre = sum(lambda .* c) / sum(c)
        return sum(c), centre, sum((lambda .- centre) .^ 2 .* c) / sum(c)
    end
    h = (line(450.0)[2] - line(150.0)[2]) / 2
    s0, c0, v0 = line(300.0)
    s, c, v = line(300.0; spread=150.0)
    expected = h^2 * (1 - 1 / n^2) / 3
    @info "VG5" integral=abs(s - s0) / s0 centroid=abs(c - c0) / abs(h) variance=abs((v - v0) - expected) / expected
    @test isapprox(s, s0; rtol=1e-5)
    @test abs(c - c0) < 1e-3 * abs(h)
    # n equally spaced points of a half-range h add the variance h²(1 − 1/n²)/3
    @test isapprox(v - v0, expected; rtol=1e-4)
end

# Windows (ns) with a gap before the last.
const _VG_STARTS = [0.0, 0.4, 0.8, 1.5]
const _VG_ENDS = [0.4, 0.8, 1.4, 2.0]

# The value of a per-bin series at time t (ns) in window k: linear between the two bins that bracket t, the end bins'
# values beyond the axis, and the window's own bin's on the side of the gap (between bins 3 and 4).
function _vg_value(y, t, k)
    t <= _VG_T[1] && return y[1]
    t >= _VG_T[end] && return y[end]
    j = searchsortedlast(_VG_T, t)
    j == 3 && return y[k]
    f = (t - _VG_T[j]) / (_VG_T[j+1] - _VG_T[j])
    return (1 - f) * y[j] + f * y[j+1]
end

function _vg_window_oracle(case, Nm, n)
    nodes = [(a + (m - 0.5) * (b - a) / Nm, k) for (k, (a, b)) in enumerate(zip(_VG_STARTS, _VG_ENDS)) for m in 1:Nm]
    at_nodes(y) = [_vg_value(y, t, k) for (t, k) in nodes]
    P = zeros(length(_VG_LAMBDA), length(_VG_T))
    for q in 1:n
        s = -1 + (2q - 1) / n
        rows = _vg_offset_rows(case, s; values=key -> at_nodes(_vg_row(key)), spread=i -> at_nodes(case[i][4]))
        F = ideal_streak(_vg_expt(rows; t=first.(nodes)))
        for k in eachindex(_VG_T), m in 1:Nm
            P[:, k] .+= F[:, (k-1)*Nm+m] ./ (Nm * n)
        end
    end
    return P
end

_vg_integration(Nm) = TimeBinIntegration(t_ns=_VG_T, starts_ns=_VG_STARTS, ends_ns=_VG_ENDS, substeps=Nm)

@testset "VG6: with the time-bin integration" begin
    for Nm in (1, 2, 5)
        P = _vg_window_oracle(_VG_CASES.C, Nm, 3)
        got = ideal_streak(_vg_case(_VG_CASES.C; samples=3, integration=_vg_integration(Nm)))
        @info "VG6: N = $Nm" rel=_vg_rel(got, P)
        @test isapprox(got, P; rtol=1e-13)
    end
end

# Behind a function barrier, so that nothing outside the kernels is counted.
function _vg_allocated(kernel!, e::Experiment, ::Type{T}) where {T}
    P = Matrix{T}(undef, length(e.lambda), length(e.t))
    cache = _make_cache(T, length(e.lambda))
    node = _node_trace(e.trace)
    kernel!(P, e, cache, node)
    return @allocated kernel!(P, e, cache, node)
end
_vg_window!(P, e, cache, node) = _window_kernel!(P, e, e.integration, 2, cache, node)
_vg_bin!(P, e, cache, node) = _bin_kernel!(P, e, 2, cache)

const _VG_DUAL = ForwardDiff.Dual{Nothing,Float64,8}

_vg_widened(e, ::Type{T}) where {T} = Experiment(; trace=_widen_trace(e.trace, T), probe=e.probe,
    collection=e.collection, lambda_m=e.lambda, effects=e.effects, integration=e.integration,
    volume_gradient=e.volume_gradient)

@testset "VG7: allocations" begin
    for n in (1, 9)
        plain = _vg_case(_VG_CASES.C; samples=n, effects=(), integration=_vg_integration(4))
        for T in (Float64, _VG_DUAL)
            e = _vg_widened(plain, T)
            bin, window = _vg_allocated(_vg_bin!, e, T), _vg_allocated(_vg_window!, e, T)
            @info "VG7: Maxwellian, n = $n, $(T === Float64 ? "Float64" : "duals")" bin window
            @test bin == 0
            @test window == 0
        end
    end
    shaped(n) = _vg_case(_VG_CASES.C; samples=n, effects=(), template=_vg_template(f=SuperGaussian(2.5)))
    for n in (1, 9)
        bin = _vg_allocated(_vg_bin!, shaped(n), Float64)
        @info "VG7: SuperGaussian, Float64, n = $n" bin per_sample=bin / n
        @test bin <= 2048 * n
    end
    none = _vg_widened(_vg_expt(; effects=(), template=_vg_template(f=SuperGaussian(2.5))), _VG_DUAL)
    one = _vg_allocated(_vg_bin!, none, _VG_DUAL)
    nine = _vg_allocated(_vg_bin!, _vg_widened(shaped(9), _VG_DUAL), _VG_DUAL)
    @info "VG7: SuperGaussian, duals" no_spread=one n9=nine ratio=nine / one
    @test nine < 9 * one
end

@testset "VG8: the experiment carries it" begin
    e = _vg_case(_VG_CASES.C)
    @test ideal_streak(e) == ideal_streak(e; scheduler=:serial)
    @test occursin("  volume gradient: VolumeGradient(samples=9, 3 spreads)\n", sprint(show, MIME("text/plain"), e))
    @test !occursin("volume gradient", sprint(show, MIME("text/plain"), _vg_expt()))
    @test _vg_case(_VG_CASES.C; effects=(TemporalIRF(fwhm_ns=0.2),)).volume_gradient isa VolumeGradient

    # unflatten rebuilds the experiment, at plain numbers with a bound effect and at duals, and keeps the gradient
    pspec = ParameterSpec(e; variables=[FittedVariable("Te"; bounds=(100.0, 900.0), init=400.0, time_varying=true),
            FittedVariable("level"; bounds=(0.0, 50.0), init=5.0), FittedVariable("dn"; bounds=(0.0, 0.5), init=0.17)],
        bindings=["Te" => "electrons.e.T_eV", "level" => (4, :level), "dn" => "volume_gradient.relative.n_e"])
    w = Experiment(; trace=pspec.trace, probe=e.probe, collection=e.collection, lambda_m=e.lambda, effects=e.effects,
        volume_gradient=e.volume_gradient)
    u = unflatten(w, pspec, flatten(pspec))
    @test u.volume_gradient === w.volume_gradient
    @test unflatten(w, pspec, ForwardDiff.Dual.(flatten(pspec), 1.0)).volume_gradient === w.volume_gradient
    @test isapprox(u.trace.values[4, :], fill(0.17, 4); rtol=1e-12)

    bare = _vg_expt()
    @test_throws "give it a row of the trace" ParameterSpec(bare;
        variables=[FittedVariable("dn"; bounds=(0.0, 0.5), init=0.17)],
        bindings=["dn" => "volume_gradient.relative.n_e"])

    image = measure(u)
    data = StreakData(lambda_m=w.lambda, t_s=w.t, image=image, sigma=sigma(GaussianNoise(a=1.0, b=0.02), image))
    @test_throws "until Step 4.Q.2" TRUST.jacobian(FitProblem(w, pspec, data), flatten(pspec))
end
