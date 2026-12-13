# Phase 4.P: the density-rise streak fitted with and without the time-bin integration, from one deck.
# Run: julia --project=. examples/density_rise.jl

using TRUST
using Random: Xoshiro

include(joinpath(@__DIR__, "problems.jl"))

# The fitted T_e and n_e against the truth at each bin's time: the worst error in the bins the rise crosses, in the
# other bins between the first and the last, and in those two.
function density_rise_errors(result, problem; rise_ns=0.1)
    t = result.pspec.axis .* 1e9
    truth = Dict(problem.leaves)
    T_error = abs.(result.values["T_e"] .- truth["electrons.e.T_eV"].(t))
    n_error = abs.(result.values["ne_cm3"] ./ truth["n_e_cm3"].(t) .- 1)
    swept = findall(x -> abs(x - 1.2) < 1.5 * rise_ns, t)
    rest = setdiff(2:length(t)-1, swept)
    return (; T_swept=maximum(T_error[swept]), T_rest=maximum(T_error[rest]), T_ends=max(T_error[1], T_error[end]),
        n_swept=maximum(n_error[swept]), chi2_per_n=result.chi2 / result.npixels)
end

function density_rise_fits(deck_text::AbstractString, problem; rise_ns=0.1)
    fits = map((false, true)) do enabled
        text = replace(deck_text, "enabled = true" => "enabled = $enabled")
        mktemp() do path, io
            write(io, text)
            close(io)
            fitted, optimizer, start = TRUST.build_problem(read_deck(path))
            result = solve(fitted, optimizer; start=start)
            (; result, density_rise_errors(result, problem; rise_ns)...)
        end
    end
    return (; off=fits[1], on=fits[2])
end

function main()
    problem = density_rise_problem()
    streak = synthesize(build_experiment(problem), problem.noise; rng=Xoshiro(problem.seed))
    root = dirname(@__DIR__)
    mkpath(joinpath(root, "runs"))
    cd(root) do
        write_streak(joinpath("runs", "density_rise_streak.jld2"), streak; source="density_rise", probe=problem.probe,
            collection=problem.collection)
        pin_blas_threads()
        fits = density_rise_fits(read(joinpath("examples", "density_rise.toml"), String), problem)
        for (name, f) in (("off", fits.off), ("on", fits.on))
            @info "density_rise: integration $name" f.chi2_per_n T_e_error_swept_eV = f.T_swept T_e_error_rest_eV = f.T_rest T_e_error_ends_eV = f.T_ends n_e_error_swept = f.n_swept f.result.status f.result.elapsed
        end
    end
    return nothing
end

abspath(PROGRAM_FILE) == @__FILE__() && main()
