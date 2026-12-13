# Step 4.P.3, slow tier: the reports under the integration and the density-rise recovery at full size (Phase 4.P;
# OQ-73). Gate "integration recovery (slow)", rows WR8 and WR9: the scatter and the calibration scan on a small deck;
# examples/density_rise.jl's two fits, 256 wavelengths, 24 windows, 40 sub-nodes.

using Test
using TRUST
using Random: Xoshiro

include(joinpath(@__DIR__, "..", "..", "examples", "density_rise.jl"))

@testset "WR9: the recovery at full size" begin
    problem = density_rise_problem()
    mktempdir() do dir
        path = joinpath(dir, "streak.jld2")
        write_streak(path, synthesize(build_experiment(problem), problem.noise; rng=Xoshiro(problem.seed)))
        text = replace(read(joinpath(@__DIR__, "..", "..", "examples", "density_rise.toml"), String),
            "runs/density_rise_streak.jld2" => path)
        fits = density_rise_fits(text, problem)
        summary(f) = (; f.T_swept, f.T_rest, f.T_ends, f.n_swept, f.chi2_per_n, f.result.elapsed)
        @info "WR9" off = summary(fits.off) on = summary(fits.on)
        @test fits.off.result.converged && fits.on.result.converged
        @test fits.on.T_swept < 0.25 * fits.off.T_swept
        @test fits.on.T_rest < 0.5 * fits.off.T_rest
        @test fits.on.chi2_per_n < 1.1 && fits.off.chi2_per_n > 10
    end
end

@testset "WR8: the scatter never integrates, the calibration scan always does" begin
    problem = density_rise_problem(; nlambda=64, nt=288)
    mktempdir() do dir
        streak = joinpath(dir, "streak.jld2")
        write_streak(streak, synthesize(build_experiment(problem), problem.noise; rng=Xoshiro(problem.seed)))
        # two windows before the rise, six source columns each, so twelve one-column fits a scatter
        text = replace(read(joinpath(@__DIR__, "..", "..", "examples", "density_rise.toml"), String),
            "runs/density_rise_streak.jld2" => streak, "t_range_ns = [0.0, 2.4]\nnbins = 24" => "t_range_ns = [0.0, 0.1]\nnbins = 2",
            "substeps = 40" => "substeps = 5", "[instrument]\n" => "[instrument]\nwavelength_calibration = { lambda_offset_nm = 0.0 }\n")
        decks = map((true, false)) do enabled
            path = joinpath(dir, "$enabled.toml")
            write(path, replace(text, "enabled = true" => "enabled = $enabled"))
            read_deck(path)
        end
        fitted, optimizer, start = TRUST.build_problem(decks[1])
        result = polish(fitted, solve(fitted, optimizer; start=start)).result
        a, b = slice_scatter(decks[1], result), slice_scatter(decks[2], result)
        @test a.values == b.values && a.model == b.model && a.chi2 == b.chi2
        # LBFGS: restarted at a minimum met to round-off, LevenbergMarquardt can step to NaN, integrated or not
        scan = calibration_scan(fitted, result.theta, [0.0]; optimizer=LBFGS())
        @test scan.results[1].experiments[1].integration === fitted.experiment.integration !== nothing
    end
end
