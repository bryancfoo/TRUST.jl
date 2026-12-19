using Test
using TRUST

# Step O.8's rows (Phase O spec Section 11), gated "precompile example": the fit that saves compiled code with the package.
# PE1 the example and its runner, PE2 a failing example, PE3 the switch. The example runs two iterations of
# Levenberg--Marquardt on a synthetic streak, so its own warnings (the minimum check, the iteration cap) are expected and are
# discarded, as the runner discards them. `fit` sets BLAS to one thread: the file restores the count it found.

const _PE_NBLAS = pin_blas_threads(1)

@testset "PE1: the example fits, prints nothing, and its runner leaves nothing behind" begin
    dir = mktempdir()
    printed = joinpath(dir, "printed.txt")
    result = Ref{Any}(nothing)
    redirect_stdio(; stdout=printed, stderr=printed) do
        result[] = Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
            TRUST._precompile_example(dir)
        end
    end
    @test filesize(printed) == 0
    r = result[]
    @test r.iterations == 2
    @test isfinite(r.chi2) && r.chi2 < 0.1 * r.trajectory[1].chi2
    @test length(r.pspec.bin_entries[1]) == 8
    @test isfile(joinpath(dir, "out", "result.jld2")) && isfile(joinpath(dir, "out", "readable.h5"))

    noted = Ref("")
    @test TRUST._run_precompile_example(d -> (noted[] = d; nothing)) === nothing
    @test !isempty(noted[]) && !ispath(noted[])
end

@testset "PE2: a failing example gives one warning, to the caller's logger, and leaves nothing behind" begin
    noted = Ref("")
    function failing(d)
        noted[] = d
        write(joinpath(d, "x.txt"), "x")
        error("boom")
    end
    logger = Test.TestLogger()
    value = Base.CoreLogging.with_logger(logger) do
        TRUST._run_precompile_example(failing)
    end
    @test value === nothing
    @test length(logger.logs) == 1
    entry = only(logger.logs)
    @test entry.level == Base.CoreLogging.Warn
    @test entry.message == "TRUST: the fit that saves compiled code failed; the package works, but a first fit compiles for longer"
    @test first(entry.kwargs[:exception]) isa ErrorException && first(entry.kwargs[:exception]).msg == "boom"
    @test !isempty(noted[]) && !ispath(noted[])
end

@testset "PE3: TRUST_PRECOMPILE_WORKLOAD=0 leaves the example out" begin
    @test !TRUST._precompile_example_wanted(Dict("TRUST_PRECOMPILE_WORKLOAD" => "0"))
    @test TRUST._precompile_example_wanted(Dict("TRUST_PRECOMPILE_WORKLOAD" => "1"))
    @test TRUST._precompile_example_wanted(Dict{String,String}())
    @test TRUST._precompile_example_now() === false
end

pin_blas_threads(_PE_NBLAS)
