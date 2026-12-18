using Test
using TRUST
using TRUST: FitJacobian, _folded, _add_channel_normal!, _add_regularizer_normal!
using LinearAlgebra: dot
using Random: Xoshiro

include(joinpath(@__DIR__, "..", "fixtures", "folded_fixture.jl"))

# FJ1 and FJ2 (Phase O, Step O.5, spec Section 8): JᵀJ assembled by bins, on FitJacobians made from random numbers with no
# problem behind them, which covers every combination of features for little compilation. The reference is the dense J of the
# fitted pixels, written column by column from the fields in the order `jvp!` applies them, and DᵀD. The bound, 1e-13 of
# sqrt(DᵀD[i,i] DᵀD[j,j]), is tight on purpose: Level 2 read 1.1e-15 (FJ1) and 9.2e-16 (FJ2), and the sums are reordered by
# rounding alone.

const _FJ_NL = 14
const _FJ_NT = 5
const _FJ_NTHETA = 15
const _FJ_BIN_ENTRIES = [[1], [2, 6], [3, 7], [4, 8], [5]]

# One random FitJacobian and what a problem would hold beside it. `kt`: K_t present; `neighbours`: previous/next blocks (none at
# the gaps); `chain`: per-bin chain blocks on entries 9 to 13; `klambda`: K_λ present; `rmatrix`: the response a matrix.
function _fj_make(rng, nl::Int; kt::Bool, neighbours::Bool, chain::Bool, klambda::Bool, rmatrix::Bool, fraction::Float64)
    nt = _FJ_NT
    be = _FJ_BIN_ENTRIES
    blocks = [randn(rng, nl, length(be[c])) for c in 1:nt]
    previous = neighbours ? [randn(rng, nl, c in (1, 4) ? 0 : length(be[c-1])) for c in 1:nt] : Matrix{Float64}[]
    next = neighbours ? [randn(rng, nl, c in (3, 5) ? 0 : length(be[c+1])) for c in 1:nt] : Matrix{Float64}[]
    kernel_globals = randn(rng, nl, nt, 2)
    chain_globals = [randn(rng, nl, nt), randn(rng, nl, nt)]
    chain_blocks = chain ? [randn(rng, nl, 1) for _ in 1:nt] : Matrix{Float64}[]
    chain_block_idx = chain ? [[8 + c] for c in 1:nt] : Vector{Int}[]
    response = rmatrix ? rand(rng, nl, nt) : rand(rng, nl)
    Klambda = klambda ? randn(rng, nl, nl) : nothing
    Kt = kt ? randn(rng, nt, nt) : nothing
    Jac = FitJacobian{Float64}(blocks, kernel_globals, chain_globals, [14, 15], [15, 14], chain_blocks, chain_block_idx,
        response, Klambda, Kt, Int[], Int[], Float64[], previous, next)
    mask = rand(rng, nl, nt) .< fraction
    pixel_index = findall(vec(mask))
    sigma = 0.5 .+ rand(rng, nl, nt)
    sigma[.!mask] .= NaN                       # trap 1: σ at an unused pixel may be anything
    return Jac, pixel_index, sigma
end

# The dense J of the fitted pixels (rows in `pixel_index`'s order, one column a θ entry), column by column, from the fields, in
# the order of `jvp!`: blocks, neighbours and kernel globals into one streak; K_λ; K_tᵀ; the response; the chain globals and the
# chain blocks; 1/σ; the mask.
function _fj_dense(Jac, pixel_index, sigma)
    nl, nt, G = size(Jac.kernel_globals)
    be = _FJ_BIN_ENTRIES
    D = zeros(Float64, length(pixel_index), _FJ_NTHETA)
    for e in 1:_FJ_NTHETA
        v = zeros(_FJ_NTHETA)
        v[e] = 1.0
        Q = zeros(nl, nt)
        for j in 1:nt
            Q[:, j] .+= Jac.blocks[j] * v[be[j]]
        end
        for k in eachindex(Jac.previous_blocks)
            size(Jac.previous_blocks[k], 2) == 0 || (Q[:, k] .+= Jac.previous_blocks[k] * v[be[k-1]])
            size(Jac.next_blocks[k], 2) == 0 || (Q[:, k] .+= Jac.next_blocks[k] * v[be[k+1]])
        end
        for (k, idx) in enumerate(Jac.kernel_global_idx)
            Q .+= v[idx] .* Jac.kernel_globals[:, :, k]
        end
        Wl = Jac.Klambda === nothing ? Q : Jac.Klambda * Q
        W = Jac.Kt === nothing ? Wl : Wl * transpose(Jac.Kt)
        W = W .* Jac.response
        for (m, idx) in enumerate(Jac.chain_global_idx)
            W .+= v[idx] .* Jac.chain_globals[m]
        end
        for (j, bidx) in enumerate(Jac.chain_block_idx)
            W[:, j] .+= Jac.chain_blocks[j] * v[bidx]
        end
        for (k, i) in enumerate(pixel_index)
            D[k, e] = W[i] / sigma[i]
        end
    end
    return D
end

@testset "FJ1: one channel's share of JtJ, 32 Jacobians against the dense DtD" begin
    rng = Xoshiro(17)
    worst = 0.0
    ncases = 0
    for (kt, neighbours, chain) in ((false, false, false), (false, false, true), (false, true, true), (true, false, false)),
        klambda in (false, true), rmatrix in (false, true), fraction in (1.0, 0.8)

        Jac, pixel_index, sigma = _fj_make(rng, _FJ_NL; kt, neighbours, chain, klambda, rmatrix, fraction)
        D = _fj_dense(Jac, pixel_index, sigma)
        A = _add_channel_normal!(zeros(_FJ_NTHETA, _FJ_NTHETA), Jac, _FJ_BIN_ENTRIES, pixel_index, sigma, 1.0, :auto)
        As = _add_channel_normal!(zeros(_FJ_NTHETA, _FJ_NTHETA), Jac, _FJ_BIN_ENTRIES, pixel_index, sigma, 1.0, :serial)
        m = _ff_measure((A + A') / 2, transpose(D) * D)
        worst = max(worst, m)
        ncases += 1
        @test m <= 1e-13
        @test As == A
    end
    @test ncases == 32
    @info "FJ1 worst measure" worst

    # K_t beside the neighbours' blocks, and beside chain blocks, is not a form `Experiment` allows
    Jn, pi_n, sg_n = _fj_make(rng, _FJ_NL; kt=false, neighbours=true, chain=false, klambda=false, rmatrix=false, fraction=1.0)
    Jk, _, _ = _fj_make(rng, _FJ_NL; kt=true, neighbours=false, chain=false, klambda=false, rmatrix=false, fraction=1.0)
    Jnk = FitJacobian{Float64}(Jn.blocks, Jn.kernel_globals, Jn.chain_globals, Jn.kernel_global_idx, Jn.chain_global_idx,
        Jn.chain_blocks, Jn.chain_block_idx, Jn.response, nothing, Jk.Kt, Int[], Int[], Float64[], Jn.previous_blocks,
        Jn.next_blocks)
    Jc, pi_c, sg_c = _fj_make(rng, _FJ_NL; kt=false, neighbours=false, chain=true, klambda=false, rmatrix=false, fraction=1.0)
    Jck = FitJacobian{Float64}(Jc.blocks, Jc.kernel_globals, Jc.chain_globals, Jc.kernel_global_idx, Jc.chain_global_idx,
        Jc.chain_blocks, Jc.chain_block_idx, Jc.response, nothing, Jk.Kt, Int[], Int[], Float64[], Jc.previous_blocks,
        Jc.next_blocks)
    @test_throws ArgumentError _add_channel_normal!(zeros(_FJ_NTHETA, _FJ_NTHETA), Jnk, _FJ_BIN_ENTRIES, pi_n, sg_n, 1.0, :auto)
    @test_throws ArgumentError _add_channel_normal!(zeros(_FJ_NTHETA, _FJ_NTHETA), Jck, _FJ_BIN_ENTRIES, pi_c, sg_c, 1.0, :auto)
end

@testset "FJ2: two channels and a regularizer; a row with one column twice" begin
    rng = Xoshiro(18)
    worst = 0.0
    for kt in (false, true)
        J1, pi1, sg1 = _fj_make(rng, 14; kt, neighbours=false, chain=false, klambda=true, rmatrix=false, fraction=0.8)
        J2, pi2, sg2 = _fj_make(rng, 9; kt, neighbours=false, chain=false, klambda=false, rmatrix=false, fraction=0.8)
        A = zeros(_FJ_NTHETA, _FJ_NTHETA)
        _add_channel_normal!(A, J1, _FJ_BIN_ENTRIES, pi1, sg1, 1.0, :auto)
        _add_channel_normal!(A, J2, _FJ_BIN_ENTRIES, pi2, sg2, 0.3, :auto)
        # three rows: row r has triples at columns r, r+1, r+2, 14 and 14 again
        rows = Int[]
        cols = Int[]
        coeffs = Float64[]
        R = zeros(3, _FJ_NTHETA)
        for r in 1:3, c in (r, r + 1, r + 2, 14, 14)
            x = randn(rng)
            push!(rows, r)
            push!(cols, c)
            push!(coeffs, x)
            R[r, c] += x
        end
        _add_regularizer_normal!(A, rows, cols, coeffs)
        D1 = _fj_dense(J1, pi1, sg1)
        D2 = _fj_dense(J2, pi2, sg2)
        B = transpose(D1) * D1 .+ 0.3 .* (transpose(D2) * D2) .+ transpose(R) * R
        m = _ff_measure((A + A') / 2, B)
        worst = max(worst, m)
        @test m <= 1e-13
    end
    @info "FJ2 worst measure" worst
end
