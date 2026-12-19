# The fit that saves compiled code with the package (Phase O, Step O.8). Included last in module TRUST.
#
# Julia saves what a package compiles while it is precompiled, so one small fit made at that moment saves the part of a
# first fit's compilation that does not depend on the deck. No new dependency (not PrecompileTools); everything is inside
# functions, so that the package gains no global. The example runs only while Julia writes the package's compiled file
# (`jl_generating_output`, at the end of this file) and never when the package is loaded; the environment variable
# TRUST_PRECOMPILE_WORKLOAD=0, set while the package is precompiled, leaves it out. Julia does not track the variable:
# changing it alone changes nothing until the package is precompiled again.
# The test sits in a function (`_precompile_example_now`) because a top-level `ccall` is inferred whole, the branch not taken included.

"""
    _precompile_example(dir::AbstractString) -> FitResult

The fit that saves compiled code (Phase O D19): writes a synthetic streak and a deck into `dir` and returns
`fit(<that deck>)`, its output going into `dir/out`. General, and nothing in it comes from a real shot: 48 wavelengths
about a 532 nm probe at 90 degrees, three times (0, 0.5 and 1 ns), electrons at 1000 eV with `SuperGaussian(2.5)` and two
ions, H and N (`fraction` 0.6 and 0.4); the effects are a spectral response, a sensitivity and a constant background; the
image is `measure` of it without noise and sigma is `sqrt(image + 1)`.

**Eight fitted entries a bin, on purpose**: `T_e`, `u_e`, `T_H`, `T_N`, `u_H`, `u_N`, `x_N` and the sensitivity `a`, with
the exponent `m` and the background `b` scalars. The derivatives then travel in dual numbers of width eight, the width of
every deck with eight or more entries a bin; with fewer, a real deck would find none of that code saved. Two iterations of
Levenberg--Marquardt, with a regularizer.
"""
function _precompile_example(dir::AbstractString)
    lambda = collect(range(529.5e-9, 534.5e-9; length=48))
    t_ns = [0.0, 0.5, 1.0]
    template = Plasma(; n_e_cm3=1.0e20, electrons=[electrons(T_eV=1000.0, f=SuperGaussian(2.5))],
        ions=[ion(name="H", mass_amu=1.008, charge=1, T_eV=300.0, u_kms=0.0, fraction=0.6),
              ion(name="N", mass_amu=14.007, charge=7, T_eV=500.0, u_kms=50.0, fraction=0.4)])
    expt = Experiment(; trace=PlasmaTrace(template; t_ns=t_ns), probe=ProbeBeam(lambda_probe_nm=532.0),
        collection=Collection(theta_deg=90.0, k_model=:exact), lambda_m=lambda,
        effects=(SpectralIRF(fwhm_nm=0.1), Sensitivity(scale=1.0e-6), ConstantBackground(level=5.0)))
    image = measure(expt)
    path(name) = replace(joinpath(dir, name), "\\" => "/")
    write_streak(joinpath(dir, "streak.jld2"),
        StreakData(; lambda_m=lambda, t_s=t_ns .* 1e-9, image=image, sigma=sqrt.(image .+ 1)); source="precompile example")
    text = """
    deck_version = "trust-deck-2"

    [data]
    file = "$(path("streak.jld2"))"

    [geometry]
    lambda_probe_nm = 532.0
    theta_deg = 90.0
    k_model = "exact"

    [fit.variables]
    T_e = { bounds = [100.0, 4000.0], init = 900.0, time_varying = true }
    u_e = { bounds = [-2000.0, 2000.0], init = 10.0, time_varying = true }
    T_H = { bounds = [20.0, 2000.0], init = 280.0, time_varying = true }
    T_N = { bounds = [20.0, 2000.0], init = 450.0, time_varying = true }
    u_H = { bounds = [-500.0, 500.0], init = 5.0, time_varying = true }
    u_N = { bounds = [-500.0, 500.0], init = 40.0, time_varying = true }
    x_N = { bounds = [0.01, 0.99], init = 0.35, time_varying = true }
    a = { bounds = [1.0e-7, 1.0e-5], init = 1.1e-6, time_varying = true }
    b = { bounds = [0.0, 50.0], init = 6.0 }
    m = { bounds = [2.0, 5.0], init = 2.6 }

    [fit.dependent]
    f_H = "1 - x_N"

    [plasma]
    n_e_cm3 = 1.0e20

    [plasma.electrons.e]
    fraction = 1.0
    T_eV = "T_e"
    u_kms = "u_e"
    shape = { type = "SuperGaussian", m = "m" }

    [plasma.ions.H]
    mass_amu = 1.008
    charge = 1
    fraction = "f_H"
    T_eV = "T_H"
    u_kms = "u_H"

    [plasma.ions.N]
    mass_amu = 14.007
    charge = 7
    fraction = "x_N"
    T_eV = "T_N"
    u_kms = "u_N"

    [instrument]
    spectral_irf = { fwhm_nm = 0.1 }
    sensitivity = { scale = "a" }
    background = [{ type = "Constant", level = "b" }]

    [fit]
    sigma = "supplied"

    [regularizer]
    weight = 1.0e-2
    terms = [
      { select = ["T_e", "T_H", "T_N"], operator = "D2", normalization = "relative" },
      { select = ["u_H", "u_N"], operator = "D2", normalization = "absolute", scale = 100.0 },
    ]

    [optimizer]
    procedure = "levenberg_marquardt"
    levenberg_marquardt = { iterations = 2 }

    [output]
    dir = "$(path("out"))"
    """
    deck = joinpath(dir, "deck.toml")
    write(deck, text)
    return fit(deck)
end

"""
    _run_precompile_example(example = _precompile_example) -> nothing

Makes a temporary folder, calls `example(folder)` with every log message discarded, and deletes the folder whatever
happens. If the example throws (anything but an `InterruptException`, which is passed on), it gives one warning,
`TRUST: the fit that saves compiled code failed; the package works, but a first fit compiles for longer`, with the
exception, to the logger the caller had and not to the one that discards. It prints nothing else and never throws.
"""
function _run_precompile_example(example=_precompile_example)
    dir = mktempdir()
    failure = nothing
    try
        Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
            example(dir)
        end
    catch e
        e isa InterruptException && rethrow()
        failure = (e, catch_backtrace())
    finally
        rm(dir; recursive=true, force=true)
    end
    failure === nothing || @warn "TRUST: the fit that saves compiled code failed; the package works, but a first fit compiles for longer" exception = failure
    return nothing
end

"""
    _precompile_example_wanted(env = ENV) -> Bool

False where `TRUST_PRECOMPILE_WORKLOAD` is `"0"` in `env`, true otherwise.
"""
_precompile_example_wanted(env=ENV) = get(env, "TRUST_PRECOMPILE_WORKLOAD", "1") != "0"

"""
    _precompile_example_now() -> Bool

True while Julia writes the package's compiled file and the example is wanted (`_precompile_example_wanted()`). It is a
function because Julia compiles a top-level statement that contains a `ccall`, rather than interpreting it, and infers it whole,
the branch not taken included: tested at the top level, it would save the example's code even with
`TRUST_PRECOMPILE_WORKLOAD=0`. In an ordinary session it is false.
"""
_precompile_example_now() = ccall(:jl_generating_output, Cint, ()) == 1 && _precompile_example_wanted()

# Only while Julia writes the package's compiled file, never when the package is loaded.
if _precompile_example_now()
    _run_precompile_example()
end
