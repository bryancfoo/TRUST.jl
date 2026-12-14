# Step 4.Q.2, slow tier: the recovery of a density spread at full size (Phase 4.Q; OQ-74). Gate "volume gradient
# recovery (slow)", row VR1: VF9's two fits (test/inversion/test_volume_gradient_fit.jl) with 600 wavelengths and 32
# bins, and the same bounds on the results.

using Test
using TRUST
using Random: Xoshiro

const _VR_NLAMBDA = 600
const _VR_NT = 32

# BLAS on one thread for these fits, as fit(deck) pins it (conventions.md 6.6); the count found is restored at the end.
const _VR_NBLAS = pin_blas_threads(1)

include(joinpath(@__DIR__, "..", "fixtures", "volume_gradient_fixture.jl"))

@testset "VR1: the recovery at full size" begin
    truth = _vg_data(_VR_NLAMBDA, _VR_NT)
    a = _vg_summary(truth, _vg_fit(truth; spread=true))
    b = _vg_summary(truth, _vg_fit(truth; spread=false))
    @info "VR1: with the spread" a
    @info "VR1: without it" b

    @test a.e_T < 0.005
    @test a.e_n < 0.004
    @test a.chi2_dof < 1.15
    @test abs(a.d - 0.1) <= 0.005
    @test b.e_T > 0.03
    @test b.e_n > 0.015
    @test b.chi2_dof > 3
end

pin_blas_threads(_VR_NBLAS)
