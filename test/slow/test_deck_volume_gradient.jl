# Step 4.Q.3, slow tier: the example at full size, and the per-slice scatter under a spread across the scattering volume
# (Phase 4.Q; OQ-74). Gate "gradient deck (slow)", rows GS1 (examples/density_gradient.jl's two fits, 600 wavelengths,
# 32 bins) and GS2 (slice_scatter keeps the spread).

using Test
using TRUST
using Random: Xoshiro

include(joinpath(@__DIR__, "..", "..", "examples", "density_gradient.jl"))

# BLAS on one thread for these fits, as fit(deck) pins it (conventions.md 6.6); the count found is restored at the end.
const _GS_NBLAS = pin_blas_threads(1)

const _GS_TEXT = read(joinpath(@__DIR__, "..", "..", "examples", "density_gradient.toml"), String)

function _gs_streak(dir, problem)
    path = joinpath(dir, "streak.jld2")
    write_streak(path, synthesize(build_experiment(problem), problem.noise; rng=Xoshiro(problem.seed)))
    return path
end

@testset "GS1: the example at full size" begin
    problem = density_gradient_problem()
    mktempdir() do dir
        fits = density_gradient_fits(_GS_TEXT, problem; streak=_gs_streak(dir, problem),
            first_result=joinpath(dir, "first.jld2"))
        summary(f) = (; f.e_T, f.e_n, f.chi2_per_n, f.dn, f.result.status, f.result.iterations, f.result.elapsed)
        @info "GS1" first = summary(fits.first) second = summary(fits.second)
        @test fits.first.e_T > 0.03
        @test fits.first.e_n > 0.012
        @test fits.first.chi2_per_n > 4
        @test fits.second.e_T < 0.003
        @test fits.second.e_n < 0.002
        @test fits.second.chi2_per_n < 1.1
        @test abs(fits.second.dn - 0.1) <= 0.002
    end
end

# The model of one window, built through the API: one column, at the window's fitted values, with `dn` or (nothing)
# without a spread.
function _gs_window_model(t, lambda, logn, T_e, dn)
    template = Plasma(; n_e_cm3=10^logn, electrons=[electrons(T_eV=T_e, f=SuperGaussian(2.3))],
        ions=[ion(name="D", mass_amu=2.014, charge=1, T_eV=100.0)])
    rows = dn === nothing ? Pair{String,Vector{Float64}}[] : ["volume_gradient.relative.n_e" => [dn]]
    trace = PlasmaTrace(template; t_s=[t], leaves=rows)
    gradient = dn === nothing ? (;) : (; volume_gradient=VolumeGradient(trace; samples=9))
    return vec(measure(Experiment(; trace, probe=ProbeBeam(lambda_probe_nm=263.25),
        collection=Collection(theta_deg=60.0, k_model=:exact), lambda_m=lambda,
        effects=(SpectralIRF(fwhm_nm=0.5), Sensitivity(scale=1.0e-4), ConstantBackground(level=25.0)), gradient...)))
end

@testset "GS2: the scatter keeps the spread" begin
    problem = density_gradient_problem(; nlambda=160, nt=32)
    mktempdir() do dir
        # two bins of two source columns each, long before the density rises, started close to the truth
        text = replace(_GS_TEXT, "runs/density_gradient_streak.jld2" => _gs_streak(dir, problem),
            r"(?m)^\[fit\.start\]\n(?:[a-z]+ = .*\n)+" => "",
            "bounds = [19.0, 20.3], init = 19.7" => "bounds = [19.0, 20.3], init = 19.48",
            "bounds = [50.0, 2000.0], init = 300.0" => "bounds = [50.0, 2000.0], init = 255.0") *
               "\n[[fit.regions]]\nt_range_ns = [0.0, 0.4]\nnbins = 2\n"
        function fitted(variant, deck_text)
            path = joinpath(dir, "$variant.toml")
            write(path, deck_text)
            deck = read_deck(path)
            p, optimizer, start = TRUST.build_problem(deck)
            result = polish(p, solve(p, optimizer; start=start)).result
            return result, slice_scatter(deck, result)
        end

        result, s = fitted("scalar", text)
        dn = result.values["dn"][1]
        @info "GS2: a scalar spread" dn
        @test s.m == [2]
        @test !haskey(s.values, "dn")
        lambda = result.experiments[1].lambda
        for jj in eachindex(s.t_fine)
            args = (s.t_fine[jj], lambda, s.values["logn"][jj], s.values["T_e"][jj])
            expected, unspread = _gs_window_model(args..., dn), _gs_window_model(args..., nothing)
            kept = s.model[1][:, jj]
            change = maximum(abs, kept .- unspread) / maximum(kept)
            @info "GS2: window $jj" relative = maximum(abs, kept .- expected) / maximum(abs, expected) change
            @test isapprox(kept, expected; rtol=1e-12)
            @test change > 1e-2
        end

        per_bin, s2 = fitted("per_bin", replace(text, "dn   = { bounds = [0.0, 0.5], init = 0.2 }" =>
            "dn   = { bounds = [0.0, 0.5], init = 0.2, time_varying = true }"))
        @info "GS2: a spread per bin" fitted_bins = per_bin.values["dn"] windows = get(s2.values, "dn", nothing)
        @test haskey(s2.values, "dn")
        @test all(isfinite, s2.values["dn"])
        @test all(x -> 0 < x < 0.5, s2.values["dn"])
    end
end

pin_blas_threads(_GS_NBLAS)
