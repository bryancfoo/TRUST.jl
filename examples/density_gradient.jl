# Phase 4.Q: a streak of a plasma with a density spread across the scattering volume, fitted without the spread and then,
# from that result, with it, from one deck.
# Run: julia --project=. examples/density_gradient.jl

using TRUST
using Random: Xoshiro

include(joinpath(@__DIR__, "problems.jl"))

# The fitted T_e and n_e against the truth at each bin's time, the root mean square over the bins of fitted/true - 1,
# with chi2 per pixel and the fitted (or, in the first fit, unused) density spread.
function density_gradient_errors(result, problem)
    t = result.pspec.axis .* 1e9
    truth = Dict(problem.leaves)
    rms(a, b) = sqrt(sum(abs2, a ./ b .- 1) / length(b))
    return (; e_T=rms(result.values["T_e"], truth["electrons.e.T_eV"].(t)),
        e_n=rms(result.values["ne_cm3"], truth["n_e_cm3"].(t)), chi2_per_n=result.chi2 / result.npixels,
        dn=result.values["dn"][1])
end

# The deck's text for the first fit: no spread, the spread's variable frozen since nothing then uses it, no start file.
density_gradient_first_text(text) = replace(text, "enabled = true" => "enabled = false",
    r"(?m)^(dn\s*=\s*\{)" => s"\1 vary = false,", r"(?m)^\[fit\.start\]\n(?:[a-z]+ = .*\n)+" => "")

function _density_gradient_fit(text, problem)
    mktemp() do path, io
        write(io, text)
        close(io)
        fitted, optimizer, start = TRUST.build_problem(read_deck(path))
        result = solve(fitted, optimizer; start=start)
        (; problem=fitted, result, density_gradient_errors(result, problem)...)
    end
end

# The two fits of the deck's text: `streak` the file it reads, `first_result` where the first fit's result is written
# and from where the second starts.
function density_gradient_fits(deck_text::AbstractString, problem; streak, first_result)
    text = replace(deck_text, "runs/density_gradient_streak.jld2" => streak,
        "runs/density_gradient_first.jld2" => first_result)
    first_fit = _density_gradient_fit(density_gradient_first_text(text), problem)
    write_result(first_result, first_fit.result; problem=first_fit.problem)
    return (; first=first_fit, second=_density_gradient_fit(text, problem))
end

function main()
    problem = density_gradient_problem()
    data = synthesize(build_experiment(problem), problem.noise; rng=Xoshiro(problem.seed))
    root = dirname(@__DIR__)
    mkpath(joinpath(root, "runs"))
    cd(root) do
        streak = joinpath("runs", "density_gradient_streak.jld2")
        write_streak(streak, data; source="density_gradient", probe=problem.probe, collection=problem.collection)
        pin_blas_threads()
        fits = density_gradient_fits(read(joinpath("examples", "density_gradient.toml"), String), problem; streak,
            first_result=joinpath("runs", "density_gradient_first.jld2"))
        for (name, f) in (("without the spread", fits.first), ("with it", fits.second))
            @info "density_gradient: $name" T_e_rms_percent = 100 * f.e_T n_e_rms_percent = 100 * f.e_n f.chi2_per_n f.dn f.result.status f.result.iterations f.result.elapsed
        end
    end
    return nothing
end

abspath(PROGRAM_FILE) == @__FILE__() && main()
