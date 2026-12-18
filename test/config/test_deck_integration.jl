# Step 4.P.3: [fit.time_bin_integration], the records and the recovery (Phase 4.P; OQ-73). Gate "integration deck",
# rows WR1 to WR7 (WR8 and WR9 are in the slow tier). Synthetic data only: examples/problems.jl's density_rise_problem, cut down, and a small two-camera
# deck of this file.

using Test
using TRUST
using TRUST: build_problem, _stage_deck, _full_residuals, READABLE_LAYOUT_VERSION
using JLD2: jldopen
using Random: Xoshiro

include(joinpath(@__DIR__, "..", "..", "examples", "density_rise.jl"))

const _WR_DIR = mktempdir()
const _WR_RISE_NS = 0.2
const _WR_PROBLEM = density_rise_problem(; nlambda=64, nt=288, rise_ns=_WR_RISE_NS)
const _WR_STREAK = joinpath(_WR_DIR, "streak.jld2")
write_streak(_WR_STREAK, synthesize(build_experiment(_WR_PROBLEM), _WR_PROBLEM.noise; rng=Xoshiro(_WR_PROBLEM.seed)))

const _WR_TABLE = r"\[fit\.time_bin_integration\]\n(?:[a-z]+ = .*\n)+"
const _WR_BASE = replace(read(joinpath(@__DIR__, "..", "..", "examples", "density_rise.toml"), String),
    "runs/density_rise_streak.jld2" => _WR_STREAK, "nbins = 24" => "nbins = 12", "runs/density_rise" => joinpath(_WR_DIR, "out"))

# The example's deck cut down, its integration table replaced by `table` ("" for none).
_wr_text(table) = replace(_WR_BASE, _WR_TABLE => table)
const _WR_ON = "[fit.time_bin_integration]\nsubsteps = 5\n"

function _wr_deck(text)
    path, io = mktemp(_WR_DIR)
    write(io, text)
    close(io)
    return read_deck(path)
end
_wr_table(deck) = deck.sections["fit_time_bin_integration"]

# The deck as a channel deck of two cameras that read one streak through two crops.
function _wr_two_channels(table; instrument="")
    body = replace(_wr_text(table), r"\[data\][^\[]*" => "", r"\[geometry\][^\[]*" => "", r"\[instrument\]\n(?:.*\n)+?\n" => "",
        "deck_version = \"trust-deck-2\"" => "deck_version = \"trust-deck-2\"\nchannels = [\"red\", \"blue\"]")
    channel(name, range) = """

        [channel.$name.data]
        file = "$_WR_STREAK"
        lambda_range_nm = $range
        [channel.$name.geometry]
        lambda_probe_nm = 263.25
        theta_deg = 60.0
        k_model = "exact"
        [channel.$name.instrument]
        spectral_irf = { fwhm_nm = 0.5 }
        sensitivity = { scale = 1.0e-4 }
        background = [{ type = "Constant", level = 25.0 }]
        $(name == "blue" ? instrument : "")
        """
    return body * channel("red", "[240.0, 256.0]") * channel("blue", "[225.0, 240.0]")
end

@testset "WR1: the table's defaults and its round trip" begin
    @test _wr_table(_wr_deck(_wr_text(""))) === nothing
    @test _wr_table(_wr_deck(_wr_text("[fit.time_bin_integration]\n"))) ==
          Dict("enabled" => true, "method" => "midpoint", "substeps" => 40)
    deck = _wr_deck(_wr_text(_WR_ON))
    @test _wr_table(deck)["substeps"] == 5
    problem, optimizer, _ = build_problem(deck)
    text = effective_deck(deck, problem, optimizer)
    @test occursin("[fit.time_bin_integration]", text)
    @test _wr_table(_wr_deck(text)) == _wr_table(deck)
    plain = _wr_deck(_wr_text(""))
    @test !occursin("time_bin_integration", effective_deck(plain, build_problem(plain)[1:2]...))
    # a stage's deck carries it
    joint = _wr_deck(_wr_two_channels(_WR_ON))
    @test _wr_table(_stage_deck(joint, 2, "lbfgs", String[])) == _wr_table(joint)
end

@testset "WR2: the refusals" begin
    table(body) = _wr_text("[fit.time_bin_integration]\n$body\n")
    @test_throws "\"fit.time_bin_integration.method\" = \"source_samples\" is not built; the accepted method is \"midpoint\"" _wr_deck(table("method = \"source_samples\""))
    @test_throws "\"fit.time_bin_integration.method\" must be \"midpoint\"; got \"trapezoid\"" _wr_deck(table("method = \"trapezoid\""))
    for bad in ("0", "-3", "2.5", "true", "\"many\"")
        @test_throws "\"fit.time_bin_integration.substeps\" must be an integer >= 1" _wr_deck(table("substeps = $bad"))
    end
    @test_throws "\"fit.time_bin_integration.enabled\" must be true or false" _wr_deck(table("enabled = 1"))
    @test_throws "substep" _wr_deck(table("substep = 4"))
    # the other keys are validated with enabled = false too
    @test_throws "must be an integer >= 1" _wr_deck(table("enabled = false\nsubsteps = 0"))

    no_regions(t) = replace(_wr_text(t), r"\[\[fit\.regions\]\]\n(?:.*\n)+?\n" => "")
    @test_throws "[fit.time_bin_integration] needs [[fit.regions]]" _wr_deck(no_regions(_WR_ON))
    irf(t) = replace(_wr_text(t), "spectral_irf = { fwhm_nm = 0.5 }" => "spectral_irf = { fwhm_nm = 0.5 }\ntemporal_irf = { fwhm_ns = 0.1 }")
    @test_throws "cannot stand beside \"instrument.temporal_irf\"" _wr_deck(irf(_WR_ON))
    @test_throws "cannot stand beside \"channel.blue.instrument.temporal_irf\"" _wr_deck(
        _wr_two_channels(_WR_ON; instrument="temporal_irf = { fwhm_ns = 0.1 }"))
    # turned off, it stands beside anything
    off = "[fit.time_bin_integration]\nenabled = false\n"
    @test _wr_table(_wr_deck(no_regions(off)))["enabled"] == false
    @test _wr_table(_wr_deck(irf(off)))["enabled"] == false
end

@testset "WR3: the windows are the averaging's" begin
    regions = """
        [[fit.regions]]
        t_range_ns = [0.0, 0.9]
        nbins = 3
        [[fit.regions]]
        t_range_ns = [0.9, 1.5]
        nbins = 4
        [[fit.regions]]
        t_range_ns = [1.7, 2.3]
        nbins = 2
        """
    text = replace(_wr_text(_WR_ON), r"\[\[fit\.regions\]\]\nt_range_ns = .*\nnbins = .*\n" => regions)
    problem, _, _ = build_problem(_wr_deck(text))
    b = problem.experiment.integration
    @test b.substeps == 5 && b.t == problem.pspec.axis
    # every source pixel lies in the window average_regions counted it in
    meta = problem.data.meta
    counts = [count(t -> b.starts[k] <= t < b.ends[k], meta["regions_source_t"]) for k in eachindex(b.t)]
    @test counts == meta["regions_window_counts"]
    @test b.starts[4] == b.ends[3] && b.starts[8] > b.ends[7]
    @test b.ends[9] == 2.3 * 1e-9 && b.starts[1] == 0.0
    @test b.fraction[1, 4] > 0 && b.left[1, 4] == 3      # the meeting edge is bridged
    @test b.left[5, 7] == 7 && b.fraction[5, 7] == 0.0   # the gap is not

    joint, _, _ = build_problem(_wr_deck(_wr_two_channels(_WR_ON)))
    @test joint isa JointFitProblem
    @test all(ch -> ch.experiment.integration === joint.channels[1].experiment.integration !== nothing, joint.channels)
end

_wr_fit(table) = ((problem, optimizer, start) = build_problem(_wr_deck(_wr_text(table)));
    (; problem, result=solve(problem, optimizer; start=start)))

const _WR_FITS = (plain=_wr_fit(""), off=_wr_fit("[fit.time_bin_integration]\nenabled = false\n"),
    on=_wr_fit("[fit.time_bin_integration]\nsubsteps = 10\n"))

@testset "WR4: turned off is no table, bitwise" begin
    a, b = _WR_FITS.plain, _WR_FITS.off
    @test a.problem.experiment.integration === nothing && b.problem.experiment.integration === nothing
    @test all(_full_residuals(a.problem, a.result.theta) .=== _full_residuals(b.problem, a.result.theta))
    @test a.result.theta == b.result.theta && a.result.chi2 === b.result.chi2
end

@testset "WR5: the recovery, cut down" begin
    off, on = (density_rise_errors(f.result, _WR_PROBLEM; rise_ns=_WR_RISE_NS) for f in (_WR_FITS.off, _WR_FITS.on))
    @info "WR5" off on
    # the data are source columns averaged by average_regions, not the midpoint model
    @test on.T_swept < 0.25 * off.T_swept
    @test on.T_rest < 0.6 * off.T_rest
    @test on.chi2_per_n < 1.25 && off.chi2_per_n > 10
end

@testset "WR6: the result file" begin
    for (f, on) in ((_WR_FITS.on, true), (_WR_FITS.off, false))
        path = joinpath(_WR_DIR, "result_$on.jld2")
        write_result(path, f.result; problem=f.problem)
        r = read_result(path)
        @test r.layout_version == "trust-result-3"
        @test jldopen(h -> haskey(h, "time_bin_integration"), path, "r") == on
        if on
            b = f.problem.experiment.integration
            @test r.time_bin_integration == (method="midpoint", substeps=10, starts=b.starts, ends=b.ends)
            # the model written is the integrated one
            @test r.channels[1].model == measure(f.result.experiments[1])
        else
            @test r.time_bin_integration === nothing
        end
    end
end

@testset "WR7: the readable file" begin
    for (f, on) in ((_WR_FITS.on, true), (_WR_FITS.off, false))
        path = joinpath(_WR_DIR, "readable_$on.jld2")
        write_readable(path, f.result, f.problem)
        jldopen(path, "r") do h
            @test h["layout_version"] == READABLE_LAYOUT_VERSION == "trust-readable-2"
            @test haskey(h, "time_bin_integration") == on
            @test occursin("time_bin_integration/: method and substeps", h["README"]) == on
            on && @test h["time_bin_integration/method"] == "midpoint" && h["time_bin_integration/substeps"] == 10
        end
    end
end

# WR9 (Phase O, Step O.5, Part 3; D21; OQ-75): a trial step that is not finite is a rejected step. OQ-75's own restart, built as
# dev/phase4P_scratch/nan.jl builds it: a deck without the integration, cut to two bins of 0.1 ns, with a fixed wavelength offset;
# the minimum polished, then 200 restarts within 3e-15 of it. At bcc92cb about one restart in thirteen throws from a NaN step.
@testset "WR9: restarts at a minimum end without an exception, with a finite objective" begin
    text = replace(_wr_text(""), "t_range_ns = [0.0, 2.4]\nnbins = 12" => "t_range_ns = [0.0, 0.1]\nnbins = 2",
        "[instrument]\n" => "[instrument]\nwavelength_calibration = { lambda_offset_nm = 0.0 }\n")
    problem, opt, start = build_problem(_wr_deck(text))
    theta_star = polish(problem, solve(problem, opt; start=start)).result.theta
    rng = Xoshiro(7)
    n = length(theta_star)
    failed = 0
    reached = 0
    for _ in 1:200
        x = theta_star .+ 1e-15 .* rand(rng, -3:3, n)
        passes = Int[]
        result = try
            solve(problem, opt; start=x, cgls_iterations=passes)
        catch
            failed += 1
            nothing
        end
        any(==(opt.cgls_maxiter), passes) && (reached += 1)
        result === nothing || @test isfinite(result.objective)
    end
    @info "WR9: restarts that reach the pass limit" reached failed
    @test failed == 0
end
