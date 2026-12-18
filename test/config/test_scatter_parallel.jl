using Test
using TRUST
using TRUST: foreach_window!, _slice_scatter, _window_sections, _window_scheduler

# Step O.6's rows (Phase O spec Section 9), gated "parallel windows": SW1 the loop over windows, SW2 every field of
# a scatter `===` between the serial loop and the tasks, SW3 the window sections' copies, SW4 the scheduler where
# the optimizer prints progress. The fixture is test_scatter_real.jl's (the readable fixture's SX deck: two regions,
# one with four windows a bin and one with a single window, camera b's first two wavelength rows masked), whose
# problem type the "uncertainty" and "scatter real deck" gates have compiled. **On one thread the tasks take turns,
# so these rows cannot see a race**; Step O.6's own check runs this gate at eight threads.

include(joinpath(@__DIR__, "..", "fixtures", "readable_fixture.jl"))

const _SW_NBLAS = pin_blas_threads(1)

# ------------------------------------------------------------------------------------------
# SW1: the loop over windows
# ------------------------------------------------------------------------------------------

@testset "SW1: foreach_window! visits every index once, refuses another scheduler, throws the lowest window's own error" begin
    for n in (0, 1, 7), sch in (:auto, :serial, :tasks)
        seen = zeros(Int, n)
        @test foreach_window!(j -> (seen[j] += 1), n; scheduler=sch) === nothing
        @test seen == ones(Int, n)
    end
    @test_throws ArgumentError("foreach_window!: scheduler must be :auto, :serial or :tasks; got :threads") foreach_window!(
        j -> nothing, 3; scheduler=:threads)
    for sch in (:serial, :tasks)
        ran = Threads.Atomic{Int}(0)
        flags = zeros(Int, 7)
        kernel!(j) = (flags[j] = 1; j in (3, 5) && throw(ArgumentError("window $j")); Threads.atomic_add!(ran, 1); nothing)
        err = try
            foreach_window!(kernel!, 7; scheduler=sch)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError           # not a TaskFailedException, not a CompositeException
        @test err.msg == "window 3"
        @test flags[1] == 1 && flags[2] == 1   # the windows below the lowest failed one have run
    end
end

# ------------------------------------------------------------------------------------------
# The decks: the SX deck, and the same with u_D on an interval [0.8, 1.2] ns with the regularizer on T_D alone
# ------------------------------------------------------------------------------------------

const _SW_DIR = mktempdir()
const _SW_SA = _rd_streak_a(joinpath(_SW_DIR, "a.jld2"); seed=41)
const _SW_SB = _rd_streak_b(joinpath(_SW_DIR, "b.jld2"); seed=42, masked=2)
const _SW_REGIONS = "[[fit.regions]]\nt_range_ns = [0.0, 0.8]\nnbins = 2\n\n[[fit.regions]]\nt_range_ns = [0.8, 1.2]\nnbins = 4"
const _SW_TEXT = _rd_sx_text(_SW_SA, _SW_SB, joinpath(_SW_DIR, "out"); regions=_SW_REGIONS)
const _SW_TEXT_LATE = replace(_SW_TEXT,
    "u_D = { bounds = [-200.0, 200.0], init = 10.0, time_varying = true }" =>
        "u_D = { bounds = [-200.0, 200.0], init = 10.0, time_varying = true, interval = \"late\" }\n\n" *
        "[fit.intervals.late]\nt_range_ns = [0.8, 1.2]",
    _RD_REGULARIZER => "[regularizer]\nweight = 1.0\nterms = [\n  { select = [\"T_D\"], operator = \"D2\", normalization = \"relative\" },\n]")

function _sw_fit(name, text)
    deck = read_deck(_rd_write(_SW_DIR, name, text))
    problem, opt, start = TRUST.build_problem(deck)
    result = polish(problem, solve(problem, opt; start=start)).result
    return deck, result
end

const _SW_DECK, _SW_RESULT = _sw_fit("sw.toml", _SW_TEXT)
const _SW_DECK_LATE, _SW_RESULT_LATE = _sw_fit("late.toml", _SW_TEXT_LATE)

# every field, element by element with ===, dictionaries key by key
_sw_same(a::AbstractDict, b) = keys(a) == keys(b) && all(_sw_same(a[k], b[k]) for k in keys(a))
_sw_same(a::AbstractVector{<:AbstractArray}, b) = length(a) == length(b) && all(_sw_same(x, y) for (x, y) in zip(a, b))
_sw_same(a::AbstractArray, b) = size(a) == size(b) && all(x === y for (x, y) in zip(a, b))
_sw_same(a, b) = a === b

@testset "SW2: slice_scatter's twenty fields are === with the windows in a loop and in tasks" begin
    @test length(fieldnames(ScatterResult)) == 20
    for (deck, result, label) in ((_SW_DECK, _SW_RESULT, "the SX deck"), (_SW_DECK_LATE, _SW_RESULT_LATE, "u_D on an interval"))
        a = _slice_scatter(deck, result, LevenbergMarquardt(), 1e-6, :serial)
        b = _slice_scatter(deck, result, LevenbergMarquardt(), 1e-6, :tasks)
        for f in fieldnames(ScatterResult)
            @test _sw_same(getfield(a, f), getfield(b, f))
        end
        @test length(a.status) == 12
        @test all(isfinite, a.chi2)
        # the public function is the :auto one
        c = slice_scatter(deck, result)
        @test _sw_same(c.values, a.values) && _sw_same(c.model, a.model)
    end
    # the second deck's windows differ in what they fit: u_D is NaN in the eight windows of the first region
    sc = _slice_scatter(_SW_DECK_LATE, _SW_RESULT_LATE, LevenbergMarquardt(), 1e-6, :tasks)
    @test isnan.(sc.values["u_D"]) == (sc.coarse_bin .<= 2)
    @test count(isnan, sc.values["u_D"]) == 8
    @test all(isfinite, sc.values["T_D"])
end

# ------------------------------------------------------------------------------------------
# SW3: the window sections are the window's own
# ------------------------------------------------------------------------------------------

@testset "SW3: _window_sections copies, sets the flags, and never writes into the sections it is given" begin
    sw = deepcopy(_SW_DECK_LATE.sections)
    snapshot = deepcopy(sw)
    member = Dict{String,BitVector}("u_D" => BitVector([false, false, true, true, true, true]),
        "T_D" => trues(6))
    @test sw["fit_variables"]["u_D"]["vary"] == true
    for (k, inside) in ((4, true), (1, false))
        mine = TRUST._window_sections(sw, ["u_D"], member, k)
        @test mine["fit_variables"]["u_D"]["vary"] == inside
        @test isequal(sw, snapshot)
        @test mine !== sw && mine["fit_variables"] !== sw["fit_variables"]
        mine["fit_variables"]["T_D"]["init"] = -1.0
        mine["fit_variables"]["u_D"]["bounds"][1] = -1.0
        mine["plasma"]["n_e_cm3"] = -1.0
        @test isequal(sw, snapshot)
    end
    # a variable not in `toggled` keeps the sections' flag
    mine = TRUST._window_sections(sw, String[], member, 1)
    @test mine["fit_variables"]["u_D"]["vary"] == true
    @test isequal(sw, snapshot)
end

# ------------------------------------------------------------------------------------------
# SW4: where the optimizer prints, the windows run in order
# ------------------------------------------------------------------------------------------

@testset "SW4: _window_scheduler is :serial where a member prints progress, and the scheduler's own otherwise" begin
    for sch in (:auto, :tasks)
        @test _window_scheduler(LevenbergMarquardt(progress=5), sch) === :serial
        @test _window_scheduler(OptimizerSequence(NoisyGradientDescent(steps=2), LevenbergMarquardt(progress=3)), sch) === :serial
        @test _window_scheduler(LevenbergMarquardt(), sch) === sch
        @test _window_scheduler(OptimizerSequence(NoisyGradientDescent(steps=2), LBFGS()), sch) === sch
    end
end

pin_blas_threads(_SW_NBLAS)
