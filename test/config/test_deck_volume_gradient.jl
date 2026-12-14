# Step 4.Q.3: [fit.volume_gradient], the warnings, the records and the recovery (Phase 4.Q; OQ-74). Gate "gradient
# deck", rows GD1 to GD10 (GS1 and GS2 are in the slow tier). Synthetic data only: examples/problems.jl's
# density_gradient_problem, cut down, and decks built from examples/density_gradient.toml.

using Test
using TRUST
using TRUST: build_problem, _stage_deck, _full_residuals, _volume_floor_entries
using JLD2: jldopen
using Random: Xoshiro

include(joinpath(@__DIR__, "..", "..", "examples", "density_gradient.jl"))

# BLAS on one thread for this file, as fit(deck) pins it (conventions.md 6.6); the count found is restored at the end.
const _GD_NBLAS = pin_blas_threads(1)

const _GD_DIR = mktempdir()
const _GD_EV = 1.602176634e-19

# The example's streak cut to 160 wavelengths and 8 bins, one source column a bin, and one more with four a bin for the
# decks that need regions.
function _gd_streak(name, nt)
    problem = density_gradient_problem(; nlambda=160, nt=nt)
    path = joinpath(_GD_DIR, name)
    write_streak(path, synthesize(build_experiment(problem), problem.noise; rng=Xoshiro(problem.seed)))
    return problem, path
end
const _GD_PROBLEM, _GD_STREAK = _gd_streak("streak.jld2", 8)
const _GD_WIDE = _gd_streak("wide.jld2", 32)[2]

const _GD_TEXT = read(joinpath(@__DIR__, "..", "..", "examples", "density_gradient.toml"), String)
const _GD_TABLE = r"\[fit\.volume_gradient\]\n(?:[a-z_0-9]+ = .*\n)*\n\[fit\.volume_gradient\.spread\]\n(?:[^\n]+\n)*"
const _GD_START = r"(?m)^\[fit\.start\]\n(?:[a-z]+ = .*\n)+"
const _GD_EXAMPLE_TABLE = match(_GD_TABLE, _GD_TEXT).match

# The example's deck without its table and its start file, on the cut streak.
const _GD_BASE = replace(_GD_TEXT, _GD_TABLE => "", _GD_START => "",
    "runs/density_gradient_streak.jld2" => _GD_STREAK, "dir = \"runs/density_gradient\"" => "dir = \"$(joinpath(_GD_DIR, "out"))\"")

_gd_text(table; base=_GD_BASE) = base * "\n" * table
# `text` with more fitted variables, more dependents, or the spread's own variable frozen.
_gd_variables(text, lines) = replace(text, "[fit.dependent]\n" => lines * "\n[fit.dependent]\n")
_gd_dependents(text, lines) = replace(text, "ne_cm3 = \"10^logn\"\n" => "ne_cm3 = \"10^logn\"\n" * lines)
_gd_frozen_dn(text) = replace(text, r"(?m)^(dn\s*=\s*\{)" => s"\1 vary = false,")
_gd_spread(lines) = "[fit.volume_gradient.spread]\n" * lines * "\n"

function _gd_deck(text)
    path, io = mktemp(_GD_DIR)
    write(io, text)
    close(io)
    return read_deck(path)
end
_gd_table(deck) = deck.sections["fit_volume_gradient"]
_gd_build(text) = build_problem(_gd_deck(text))

const _GD_REGIONS = "[[fit.regions]]\nt_range_ns = [0.0, 3.2]\nnbins = 8\n"

# The deck as a channel deck of two cameras that read one streak through two crops.
function _gd_two_channels(table)
    body = replace(_gd_text(table), r"\[data\][^\[]*" => "", r"\[geometry\][^\[]*" => "",
        r"\[instrument\]\n(?:.*\n)+?\n" => "",
        "deck_version = \"trust-deck-2\"" => "deck_version = \"trust-deck-2\"\nchannels = [\"red\", \"blue\"]")
    channel(name, range) = """

        [channel.$name.data]
        file = "$_GD_WIDE"
        lambda_range_nm = $range
        [channel.$name.geometry]
        lambda_probe_nm = 263.25
        theta_deg = 60.0
        k_model = "exact"
        [channel.$name.instrument]
        spectral_irf = { fwhm_nm = 0.5 }
        sensitivity = { scale = 1.0e-4 }
        background = [{ type = "Constant", level = 25.0 }]
        """
    return body * channel("red", "[240.0, 258.0]") * channel("blue", "[222.0, 240.0]") * "\n" * _GD_REGIONS
end

# Every kind of entry: a bare name, an inline table naming a variable, one with a number, one naming a dependent.
const _GD_KINDS_VARIABLES = """
    dT = { bounds = [0.0, 0.04], init = 0.03, time_varying = true }
    w = { bounds = [0.0, 0.5], init = 0.2 }
    """
const _GD_KINDS = """
    [fit.volume_gradient]
    samples = 4
    floor_T_eV = 2.5
    floor_n_e_cm3 = 2.0e17

    [fit.volume_gradient.spread]
    n_e_cm3 = "dn"
    "electrons.e.T_keV" = { value = "dT", relative = false }
    "ions.D.u_kms" = { value = 30, relative = false }
    "ions.D.T_eV" = { value = "dTi", relative = true }
    """
_gd_kinds(table) = _gd_dependents(_gd_variables(_gd_text(table), _GD_KINDS_VARIABLES), "dTi = \"0.1 + 0.5*w\"\n")

@testset "GD1: the table" begin
    plain = _gd_deck(_GD_BASE)
    @test _gd_table(plain) === nothing
    @test !occursin("volume_gradient", effective_deck(plain, build_problem(plain)[1:2]...))
    # the header and one bare number
    two = _gd_deck(_gd_text(_gd_spread("n_e_cm3 = 0.1")))
    @test _gd_table(two) == Dict("enabled" => true, "samples" => 9, "floor_T_eV" => 1.0, "floor_n_e_cm3" => 1.0e16,
        "spread" => Dict("n_e_cm3" => Dict("value" => 0.1, "relative" => true)))
    off = replace(_GD_KINDS, "samples = 4" => "enabled = false\nsamples = 4")
    for text in (_gd_text(_GD_EXAMPLE_TABLE), _gd_kinds(_GD_KINDS), _gd_kinds(off))
        deck = _gd_deck(text)
        written = effective_deck(deck, build_problem(deck)[1:2]...)
        @test occursin("[fit.volume_gradient", written)
        @test _gd_table(_gd_deck(written)) == _gd_table(deck)
    end
    # a stage's deck carries it
    joint = _gd_deck(_gd_two_channels(_GD_EXAMPLE_TABLE))
    @test _gd_table(_stage_deck(joint, 2, "lbfgs", String[])) == _gd_table(joint) !== nothing
end

@testset "GD2: the refusals" begin
    table(body) = _gd_text("[fit.volume_gradient]\n$body\n[fit.volume_gradient.spread]\nn_e_cm3 = 0.1\n")
    spread(lines) = _gd_text(_gd_spread(lines))
    named(key) = "\"$key\" in [fit.volume_gradient.spread]"

    @test_throws "\"fit.volume_gradient\" must be a table" _gd_deck(_gd_text("[fit]\nvolume_gradient = 3\n"))
    @test_throws "\"fit.volume_gradient.spread\" must be a table" _gd_deck(_gd_text("[fit.volume_gradient]\nspread = 3\n"))
    @test_throws "unknown key \"sample\" in section \"fit.volume_gradient\"" _gd_deck(table("sample = 3"))
    @test_throws "unknown key \"rel\" in section \"fit.volume_gradient.spread.n_e_cm3\"" _gd_deck(
        spread("n_e_cm3 = { value = 0.1, relative = true, rel = 1 }"))
    @test_throws "\"fit.volume_gradient.enabled\" must be true or false; got 1" _gd_deck(table("enabled = 1"))
    for bad in ("0", "-3", "2.5", "true", "\"many\"")
        @test_throws "\"fit.volume_gradient.samples\" must be an integer >= 1" _gd_deck(table("samples = $bad"))
    end
    for key in ("floor_T_eV", "floor_n_e_cm3"), bad in ("0", "-1.0", "inf", "nan", "true", "\"low\"")
        @test_throws "\"fit.volume_gradient.$key\" must be a finite number > 0" _gd_deck(table("$key = $bad"))
    end
    no_spread = "[fit.volume_gradient] is enabled but names no spread; add [fit.volume_gradient.spread]"
    @test_throws no_spread _gd_deck(_gd_text("[fit.volume_gradient]\n"))
    @test_throws no_spread _gd_deck(_gd_text(_gd_spread("")))
    for key in ("electrons", "ions")
        @test_throws "has the key \"$key\"; a leaf's whole key goes in quotes: \"electrons.e.T_eV\" = { value = ..., relative = ... }" _gd_deck(
            spread("$key.e.T_eV = { value = 0.1, relative = true }"))
    end
    for (key, what) in (("ions.D.fraction", "a fraction"), ("ions.D.charge", "a charge"),
        ("electrons.e.shape", "a shape parameter"), ("electrons.e.f.m", "a shape parameter"),
        ("electrons.e.shape.m", "a shape parameter"))
        @test_throws "$(named(key)): $what cannot be spread across the volume" _gd_deck(spread("\"$key\" = 0.1"))
    end
    for key in ("T_eV", "n_e", "electrons.e.T", "electrons.e.mass_amu")
        @test_throws "$(named(key)) is not a leaf's key; expected n_e_cm3, n_e_m3, or electrons.<name> or ions.<name> followed by T_eV, T_keV, u_kms or u_ms" _gd_deck(
            spread("\"$key\" = 0.1"))
    end
    @test_throws "$(named("electrons.zz.T_eV")) names no species of [plasma]" _gd_deck(spread("\"electrons.zz.T_eV\" = 0.1"))
    @test_throws "$(named("n_e_cm3")) needs \"value\" and \"relative\"" _gd_deck(spread("n_e_cm3 = { value = 0.1 }"))
    @test_throws "$(named("n_e_cm3")) needs \"value\" and \"relative\"" _gd_deck(spread("n_e_cm3 = { relative = true }"))
    @test_throws "$(named("n_e_cm3")): \"relative\" must be true or false; got 1" _gd_deck(
        spread("n_e_cm3 = { value = 0.1, relative = 1 }"))
    flow = "$(named("ions.D.u_kms")): a flow cannot have a relative spread, since its value can be zero; write { value = ..., relative = false }"
    @test_throws flow _gd_deck(spread("\"ions.D.u_kms\" = 30.0"))
    @test_throws flow _gd_deck(spread("\"ions.D.u_kms\" = { value = 30.0, relative = true }"))
    for bad in ("inf", "nan")
        @test_throws "$(named("n_e_cm3")): the spread must be finite" _gd_deck(spread("n_e_cm3 = $bad"))
    end
    for bad in ("1.0", "-1.5")
        @test_throws "$(named("n_e_cm3")): a relative spread must be inside (-1, 1); got $bad" _gd_deck(
            spread("n_e_cm3 = $bad"))
    end
    @test_throws "names one leaf twice, as \"electrons.e.T_eV\" and \"electrons.e.T_keV\"" _gd_deck(spread(
        "\"electrons.e.T_keV\" = 0.1\n\"electrons.e.T_eV\" = { value = 5.0, relative = false }"))
    @test_throws "refers to \"nope\", which is not a declared variable or dependent" _gd_deck(spread("n_e_cm3 = \"nope\""))

    # validated with enabled = false too, where an empty spread is accepted
    @test_throws "must be an integer >= 1" _gd_deck(table("enabled = false\nsamples = 0"))
    @test_throws "a flow cannot have a relative spread" _gd_deck(_gd_text(
        "[fit.volume_gradient]\nenabled = false\n[fit.volume_gradient.spread]\n\"ions.D.u_kms\" = 30.0\n"))
    @test_throws "is not a leaf's key" _gd_deck(_gd_text(
        "[fit.volume_gradient]\nenabled = false\n[fit.volume_gradient.spread]\nn_e = 0.1\n"))
    @test _gd_table(_gd_deck(_gd_text("[fit.volume_gradient]\nenabled = false\n")))["spread"] == Dict{String,Any}()

    # a variable on a relative spread is checked where the binding is resolved
    wide = replace(_gd_text(_GD_EXAMPLE_TABLE), "bounds = [0.0, 0.5]" => "bounds = [0.0, 1.5]")
    @test_throws "they must lie inside (-1, 1)" _gd_build(wide)
end

const _GD3_VARIABLES = """
    dT = { bounds = [0.0, 0.04], init = 0.03, time_varying = true, interval = "late" }
    w = { bounds = [0.0, 0.5], init = 0.2 }
    """
const _GD3_TABLE = """
    [fit.volume_gradient]
    samples = 5
    floor_T_eV = 2.0
    floor_n_e_cm3 = 3.0e17

    [fit.volume_gradient.spread]
    n_e_cm3 = 0.2
    "electrons.e.T_keV" = { value = "dT", relative = false }
    "ions.D.u_kms" = { value = 30.0, relative = false }
    "ions.D.T_eV" = { value = "dTi", relative = true }

    [fit.intervals]
    late = { t_range_ns = [1.2, 3.2] }
    """
_gd3_text(base=_GD_BASE) = _gd_dependents(_gd_variables(_gd_text(_GD3_TABLE; base), _GD3_VARIABLES),
    "dTi = \"0.1 + 0.5*w\"\n")

@testset "GD3: the problem" begin
    problem, _, start = _gd_build(_gd3_text())
    pspec = problem.pspec
    expt = unflatten(problem.experiment, pspec, start)
    row(e, path) = e.trace.values[findfirst(p -> string(p) == path, e.trace.paths), :]
    keV = 1000 * _GD_EV
    @test isapprox(row(expt, "volume_gradient.relative.n_e"), fill(0.2, 8); rtol=1e-13)
    @test isapprox(row(expt, "volume_gradient.absolute.electrons.e.T"), fill(0.03 * keV, 8); rtol=1e-13)
    @test isapprox(row(expt, "volume_gradient.absolute.ions.D.u"), fill(30.0e3, 8); rtol=1e-13)
    @test isapprox(row(expt, "volume_gradient.relative.ions.D.T"), fill(0.2, 8); rtol=1e-13)

    g = expt.volume_gradient
    @test g.samples == 5
    @test g.relative == (false, true, false, true)
    @test isapprox(g.floors[1], 2 * _GD_EV; rtol=1e-15) && g.floors[2:4] == (-Inf, -Inf, -Inf)
    @test isapprox(g.floor_T, 2 * _GD_EV; rtol=1e-15) && isapprox(g.floor_n_e, 3.0e23; rtol=1e-15)

    # the streak is the one of an experiment built through the API
    t = [3.2 * (k - 0.5) / 8 for k in 1:8]
    template = Plasma(; n_e_cm3=10^19.7, electrons=[electrons(T_eV=300.0, f=SuperGaussian(2.3))],
        ions=[ion(name="D", mass_amu=2.014, charge=1, T_eV=100.0)])
    trace = PlasmaTrace(template; t_ns=t, leaves=["volume_gradient.absolute.electrons.e.T_keV" => fill(0.03, 8),
        "volume_gradient.relative.ions.D.T_eV" => fill(0.2, 8), "volume_gradient.absolute.ions.D.u_kms" => fill(30.0, 8),
        "volume_gradient.relative.n_e_cm3" => fill(0.2, 8)])
    api = Experiment(; trace, probe=ProbeBeam(lambda_probe_nm=263.25), collection=Collection(theta_deg=60.0, k_model=:exact),
        lambda_m=collect(range(222.0e-9, 258.0e-9; length=160)),
        effects=(SpectralIRF(fwhm_nm=0.5), Sensitivity(scale=1.0e-4), ConstantBackground(level=25.0)),
        volume_gradient=VolumeGradient(trace; samples=5, floor_T_eV=2.0, floor_n_e_cm3=3.0e17))
    @test isapprox(measure(expt), measure(api); rtol=1e-13)

    # a bound value reaches its row inside the variable's interval, and the init stays outside it
    theta = flatten(pspec, Dict("dT" => [NaN, NaN, NaN, 0.01, 0.015, 0.02, 0.025, 0.035], "w" => 0.3))
    moved = unflatten(problem.experiment, pspec, theta)
    @test isapprox(row(moved, "volume_gradient.absolute.electrons.e.T"),
        [0.03, 0.03, 0.03, 0.01, 0.015, 0.02, 0.025, 0.035] .* keV; rtol=1e-13)
    @test isapprox(row(moved, "volume_gradient.relative.ions.D.T"), fill(0.25, 8); rtol=1e-13)

    # two channels carry one gradient
    joint, _, _ = _gd_build(_gd_two_channels(_GD_EXAMPLE_TABLE))
    @test joint isa JointFitProblem
    @test all(ch -> ch.experiment.volume_gradient === joint.channels[1].experiment.volume_gradient !== nothing,
        joint.channels)

    # beside a temporal response, and beside the time-bin integration
    irf, _, _ = _gd_build(replace(_gd_text(_GD_EXAMPLE_TABLE),
        "spectral_irf = { fwhm_nm = 0.5 }" => "spectral_irf = { fwhm_nm = 0.5 }\ntemporal_irf = { fwhm_ns = 0.1 }"))
    @test irf.experiment.volume_gradient !== nothing && any(e -> e isa TemporalIRF, irf.experiment.effects)
    both, _, _ = _gd_build(replace(_gd_text(_GD_EXAMPLE_TABLE), _GD_STREAK => _GD_WIDE) * _GD_REGIONS *
                           "[fit.time_bin_integration]\nsubsteps = 3\n")
    @test both.experiment.volume_gradient !== nothing && both.experiment.integration !== nothing
end

@testset "GD4: off is no table, bitwise" begin
    base = _gd_frozen_dn(_GD_BASE)
    off = _gd_text("[fit.volume_gradient]\nenabled = false\n[fit.volume_gradient.spread]\nn_e_cm3 = 0.1\n" *
                   "\"electrons.e.T_eV\" = { value = 10.0, relative = false }\n"; base)
    (a, oa, sa), (b, ob, sb) = _gd_build(base), _gd_build(off)
    @test a.experiment.volume_gradient === nothing && b.experiment.volume_gradient === nothing
    @test all(_full_residuals(a, sa) .=== _full_residuals(b, sa))
    ra, rb = solve(a, oa; start=sa), solve(b, ob; start=sb)
    @test all(ra.theta .=== rb.theta)
    @test ra.chi2 === rb.chi2
end

const _GD_DT = "dT = { bounds = [0.0, 800.0], init = 100.0, time_varying = true }\n"
const _GD_ABSOLUTE = _gd_spread("\"electrons.e.T_eV\" = { value = \"dT\", relative = false }")

_gd_message(leaf, spread, key, floor) =
    "read_deck: the bounds of \"$leaf\" and of its absolute spread \"$spread\" ($key) let the value less its spread " *
    "fall below the floor, $floor. There the model depends only on the sum of the two, and the fit cannot tell them " *
    "apart. A relative spread, with bounds inside (0, 1), has no such range."

# A [fit.start] for the decks of GD5, which fit a spread; read_deck does not open the file. It names logn, since GD5 holds
# T_e and dT in turn and a variable may not be both started and held.
const _GD_SEEDED = "[fit.start]\nfile = \"first.jld2\"\nvariables = [\"logn\"]\n"

@testset "GD5: the warning before the fit" begin
    text = _gd_variables(_gd_text(_GD_ABSOLUTE * _GD_SEEDED), _GD_DT)
    @test_logs (:warn, _gd_message("T_e", "dT", "electrons.e.T_eV", "floor_T_eV = 1.0")) min_level=Base.CoreLogging.Warn _gd_deck(text)
    # a directly fitted density
    density = replace(_gd_variables(_gd_text(_gd_spread("n_e_cm3 = { value = \"dne\", relative = false }") * _GD_SEEDED), """
        ne = { bounds = [1.0e19, 2.0e20], init = 5.0e19, time_varying = true }
        dne = { bounds = [0.0, 5.0e19], init = 1.0e19 }
        """), "n_e_cm3 = \"ne_cm3\"" => "n_e_cm3 = \"ne\"")
    @test_logs (:warn, _gd_message("ne", "dne", "n_e_cm3", "floor_n_e_cm3 = 1.0e16")) min_level=Base.CoreLogging.Warn _gd_deck(density)
    # each bound converted by its own key's factor: T_e in eV, its spread in keV
    units = replace(_gd_variables(_gd_text(_GD_ABSOLUTE * _GD_SEEDED), replace(_GD_DT, "800.0" => "0.8", "100.0" => "0.1")),
        "\"electrons.e.T_eV\" = { value = \"dT\"" => "\"electrons.e.T_keV\" = { value = \"dT\"")
    @test_logs (:warn, _gd_message("T_e", "dT", "electrons.e.T_keV", "floor_T_eV = 1.0")) min_level=Base.CoreLogging.Warn _gd_deck(units)

    hold(name) = "[fit.hold]\nfile = \"held.jld2\"\nvariables = [\"$name\"]\n"
    frozen(name) = replace(text, Regex("(?m)^($name\\s*=\\s*\\{)") => s"\1 vary = false,")
    silent = (
        replace(text, "relative = false" => "relative = true"),                        # a relative spread
        replace(text, "bounds = [50.0, 2000.0], init = 300.0" => "bounds = [900.0, 2000.0], init = 1000.0"),
        replace(text, "value = \"dT\"" => "value = 800.0"),                            # a fixed spread
        frozen("T_e"), frozen("dT"),
        text * hold("T_e"), text * hold("dT"),
        _gd_dependents(replace(text, "value = \"dT\"" => "value = \"dd\""), "dd = \"2*dT\"\n"),
        _gd_dependents(replace(text, "T_eV = \"T_e\"" => "T_eV = \"TT\""), "TT = \"1.0*T_e\"\n"),
        replace(text, "[fit.volume_gradient.spread]" => "[fit.volume_gradient]\nenabled = false\n[fit.volume_gradient.spread]"),
    )
    for quiet in silent
        @test quiet != text
        @test_logs min_level=Base.CoreLogging.Warn _gd_deck(quiet)
    end
end

_gd_no_start(names) =
    "read_deck: the spread across the scattering volume is fitted ($names) and the deck has no [fit.start]. Started " *
    "from the init values with the spread free, a fit can end far from the best one. Fit without the spread first " *
    "(enabled = false in [fit.volume_gradient], and vary = false on a variable only the spread uses), then start this " *
    "fit from that result with [fit.start]."

@testset "GD10: a free spread with no start" begin
    example = _gd_text(_GD_EXAMPLE_TABLE)
    spread(lines) = _gd_text(_gd_spread(lines))
    hold(name) = "[fit.hold]\nfile = \"held.jld2\"\nvariables = [\"$name\"]\n"

    @test_logs (:warn, _gd_no_start("\"dn\"")) min_level=Base.CoreLogging.Warn _gd_deck(example)
    flow = _gd_variables(spread("\"ions.D.u_kms\" = { value = \"du\", relative = false }"),
        "du = { bounds = [0.0, 100.0], init = 30.0 }\n")
    @test_logs (:warn, _gd_no_start("\"du\"")) min_level=Base.CoreLogging.Warn _gd_deck(flow)
    # two variables, in the order of the keys of the spread table
    two = _gd_variables(spread("n_e_cm3 = { value = \"dn\", relative = true }\n" *
                               "\"electrons.e.T_eV\" = { value = \"w\", relative = true }"),
        "w = { bounds = [0.0, 0.5], init = 0.2 }\n")
    @test_logs (:warn, _gd_no_start("\"w\", \"dn\"")) min_level=Base.CoreLogging.Warn _gd_deck(two)
    # one variable behind both leaves, named once
    both = spread("n_e_cm3 = { value = \"dn\", relative = true }\n" *
                  "\"electrons.e.T_eV\" = { value = \"dn\", relative = true }")
    @test_logs (:warn, _gd_no_start("\"dn\"")) min_level=Base.CoreLogging.Warn _gd_deck(both)
    # a hold is not a start
    @test_logs (:warn, _gd_no_start("\"dn\"")) min_level=Base.CoreLogging.Warn _gd_deck(example * hold("logn"))
    # beside the floor's warning, which comes first
    floor = _gd_variables(_gd_text(_GD_ABSOLUTE), _GD_DT)
    @test_logs((:warn, _gd_message("T_e", "dT", "electrons.e.T_eV", "floor_T_eV = 1.0")),
        (:warn, _gd_no_start("\"dT\"")), min_level=Base.CoreLogging.Warn, _gd_deck(floor))

    silent = (
        example * _GD_SEEDED,
        replace(example, "value = \"dn\"" => "value = 0.1"),                             # a fixed spread
        _gd_frozen_dn(example),
        example * hold("dn"),
        _gd_dependents(replace(example, "value = \"dn\"" => "value = \"dd\""), "dd = \"0.5*dn\"\n"),
        replace(example, "enabled = true" => "enabled = false"),
        _GD_BASE,                                                                     # no table
    )
    for quiet in silent
        @test quiet != example
        @test_logs min_level=Base.CoreLogging.Warn _gd_deck(quiet)
    end
end

const _GD_FLOOR_TABLE = """
    [fit.volume_gradient]
    samples = 4
    floor_T_eV = 2.0
    floor_n_e_cm3 = 3.0e17

    [fit.volume_gradient.spread]
    "electrons.e.T_eV" = { value = "dT", relative = false }
    """
const _GD_FLOOR = Ref{Any}()     # GD6's fit, read by GD8 and GD9
const _GD_FLOOR_DIR = joinpath(_GD_DIR, "floor")

function _gd_entries(text, values)
    problem, _, _ = Base.CoreLogging.with_logger(() -> _gd_build(text), Base.CoreLogging.NullLogger())
    expt = unflatten(problem.experiment, problem.pspec, flatten(problem.pspec, values))
    return _volume_floor_entries(problem.pspec, expt)
end
_gd_bins(bins) = [(leaf="electrons.e.T", bin=j) for j in bins]

@testset "GD6: the warning after the fit" begin
    dT = replace(_GD_DT, "init = 100.0" => "init = 500.0")
    base = _gd_frozen_dn(_GD_BASE)
    text = _gd_variables(_gd_text(_GD_FLOOR_TABLE; base), dT)
    T_e = [300.0, 350.0, 300.0, 600.0, 500.0, 120.0, 700.0, 200.0]
    # x - |d| = 200, -50, 1, 100, -1, 1, 100, 1 eV against a floor of 2 eV
    spread = [100.0, 400.0, 299.0, 500.0, 501.0, 119.0, 600.0, 199.0]
    @test _gd_entries(text, Dict("T_e" => T_e, "dT" => spread)) == _gd_bins([2, 3, 5, 6, 8])
    @test isempty(_gd_entries(text, Dict("T_e" => T_e, "dT" => fill(10.0, 8))))
    # one variable behind both, through a dependent
    one = _gd_dependents(_gd_text(replace(_GD_FLOOR_TABLE, "value = \"dT\"" => "value = \"dd\""); base), "dd = \"1.5*T_e\"\n")
    @test isempty(_gd_entries(one, Dict("T_e" => T_e)))
    # only the bins inside the spread's interval, though its init is on the floor outside it too
    inside = replace(text, "init = 500.0, time_varying = true }" => "init = 500.0, time_varying = true, interval = \"late\" }") *
             "[fit.intervals]\nlate = { t_range_ns = [1.2, 3.2] }\n"
    @test _gd_entries(inside, Dict("T_e" => fill(300.0, 8))) == _gd_bins(4:8)
    relative = _gd_variables(_gd_text(replace(_GD_FLOOR_TABLE, "relative = false" => "relative = true"); base),
        "dT = { bounds = [0.0, 0.9], init = 0.5, time_varying = true }\n")
    @test isempty(_gd_entries(relative, Dict("T_e" => T_e)))

    # fit(deck): every bin is on the floor whatever the one step does
    floor = replace(text, "bounds = [50.0, 2000.0], init = 300.0" => "bounds = [200.0, 400.0], init = 300.0",
        "bounds = [0.0, 800.0], init = 500.0" => "bounds = [500.0, 800.0], init = 600.0",
        "dir = \"$(joinpath(_GD_DIR, "out"))\"" => "dir = \"$_GD_FLOOR_DIR\"") *
            "[optimizer.levenberg_marquardt]\niterations = 1\n"
    deck = Base.CoreLogging.with_logger(() -> _gd_deck(floor), Base.CoreLogging.NullLogger())
    _GD_FLOOR[] = @test_logs (:warn, r"^fit: a fitted value less its absolute spread[\s\S]*\n  electrons\.e\.T: bins 1, 2, 3, 4, 5, 6, 7, 8$") match_mode=:any min_level=Base.CoreLogging.Warn fit(deck)
end

const _GD_FITS = Ref{Any}()      # GD7's two fits, read by GD8 and GD9
const _GD_FIRST = joinpath(_GD_DIR, "first.jld2")

@testset "GD7: the recovery, cut down" begin
    fits = density_gradient_fits(_GD_TEXT, _GD_PROBLEM; streak=_GD_STREAK, first_result=_GD_FIRST)
    _GD_FITS[] = fits
    summary(f) = (; f.e_T, f.e_n, f.chi2_per_n, f.dn, f.result.status, f.result.iterations, f.result.elapsed)
    @info "GD7" first = summary(fits.first) second = summary(fits.second)
    @test fits.first.e_T > 0.03
    @test fits.first.e_n > 0.012
    @test fits.first.chi2_per_n > 4
    @test fits.second.e_T < 0.004
    @test fits.second.e_n < 0.003
    @test fits.second.chi2_per_n < 1.15
    @test abs(fits.second.dn - 0.1) <= 0.005
end

# The five entries of the group, from a result file's NamedTuple or a readable file's datasets.
function _gd_check_group(v, samples, leaf, relative, floor_T_eV, floor_n_e_cm3)
    @test v.samples == samples
    @test v.leaves == [leaf]
    @test v.relative == UInt8[relative]
    @test isapprox(v.floor_T_eV, floor_T_eV; rtol=1e-15)
    @test isapprox(v.floor_n_e_cm3, floor_n_e_cm3; rtol=1e-15)
end

@testset "GD8: the result file" begin
    second = _GD_FITS[].second
    path = joinpath(_GD_DIR, "second.jld2")
    write_result(path, second.result; problem=second.problem)
    for (file, result, group) in ((path, second.result, (9, "n_e", 1, 1.0, 1.0e16)),
        (joinpath(_GD_FLOOR_DIR, "result.jld2"), _GD_FLOOR[], (4, "electrons.e.T", 0, 2.0, 3.0e17)))
        r = read_result(file)
        @test r.layout_version == "trust-result-3"
        _gd_check_group(r.volume_gradient, group...)
        @test r.channels[1].model == measure(result.experiments[1])
    end
    @test !jldopen(h -> haskey(h, "volume_gradient"), _GD_FIRST, "r")
    @test read_result(_GD_FIRST).volume_gradient === nothing
end

@testset "GD9: the readable file" begin
    fits = _GD_FITS[]
    path, plain = joinpath(_GD_DIR, "second.h5"), joinpath(_GD_DIR, "first.h5")
    write_readable(path, fits.second.result, fits.second.problem)
    write_readable(plain, fits.first.result, fits.first.problem)
    line = "volume_gradient/: samples, leaves, relative, floor_T_eV, floor_n_e_cm3."
    for (file, group) in ((path, (9, "n_e", 1, 1.0, 1.0e16)),
        (joinpath(_GD_FLOOR_DIR, "readable.h5"), (4, "electrons.e.T", 0, 2.0, 3.0e17)))
        jldopen(file, "r") do h
            @test h["layout_version"] == "trust-readable-2"
            @test occursin(line, h["README"]) && isascii(h["README"])
            v = (; (k => h["volume_gradient/$k"] for k in (:samples, :leaves, :relative, :floor_T_eV, :floor_n_e_cm3))...)
            _gd_check_group(v, group...)
        end
    end
    jldopen(plain, "r") do h
        @test !haskey(h, "volume_gradient")
        @test !occursin("volume_gradient", h["README"])
    end
end

pin_blas_threads(_GD_NBLAS)
