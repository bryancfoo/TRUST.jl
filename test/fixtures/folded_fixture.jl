# The references of Phase O, Step O.5 (spec D22), shared by test_folded_jacobian.jl (the gate "folded Jacobian"),
# test_jacobian.jl (JT24 to JT26), test_jacobian_integrated.jl (WJ9, WJ12), test_joint.jl (MC15), test_optimizers.jl
# (OP23) and test_uncertainty.jl (UN10), included by each as readable_fixture.jl is.
#
# **Every function here is written from Step O.4's code (commit bf90a73) and `bcc92cb`'s Levenberg-Marquardt, never from Step
# O.5's own**: `_ff_matrices` is the construction on unit vectors that `normal_matrices` was before Step O.5, and
# `_ff_unfolded_solve` is `solve(problem, ::LevenbergMarquardt)` of `bcc92cb` with the Jacobian never folded. If one of them
# called `normal_matrices` or the new `solve`, the rows would compare the new code with itself and could not fail.
#
# The test environment has no `Logging` package: a solver is silenced with `Base.CoreLogging`.

using TRUST
using TRUST: _folded, _cgls, _gauss_newton_diagonal, _gauss_newton_floor, _full_residuals, _free_entries, jvp!, jtvp!
using LinearAlgebra: Symmetric, cholesky, diag, dot, norm
using Random: Xoshiro
using Base.CoreLogging: NullLogger, with_logger

_ff_nrows(p) = p.npixels + (p.regularizer === nothing ? 0 : p.regularizer.nrows)

"""
    _ff_matrices(p, J) -> (JtJ, JdtJd)

Step O.4's construction on unit vectors, with `J` as it is given: for each `k`, `col = jvp!(..., e_k)`,
`JtJ[:, k] = jtvp!(..., col)`, then the regularizer's rows of `col` set to 0 and `JdtJd[:, k] = jtvp!(..., col)`; both symmetrized,
`(A + Aᵀ)/2`.
"""
function _ff_matrices(p, J)
    n = p.pspec.ntheta
    m = _ff_nrows(p)
    JtJ = zeros(Float64, n, n)
    JdtJd = zeros(Float64, n, n)
    v = zeros(Float64, n)
    col = Vector{Float64}(undef, m)
    out = Vector{Float64}(undef, n)
    for k in 1:n
        v[k] = 1.0
        jvp!(col, p, J, v)
        jtvp!(out, p, J, col)
        JtJ[:, k] .= out
        if p.regularizer !== nothing
            view(col, (p.npixels+1):m) .= 0.0
        end
        jtvp!(out, p, J, col)
        JdtJd[:, k] .= out
        v[k] = 0.0
    end
    return (JtJ + JtJ') / 2, (JdtJd + JdtJd') / 2
end

"""
    _ff_measure(A, B) -> Float64

FJ1's measure: the largest `abs(A[i,j] - B[i,j]) / sqrt(B[i,i] B[j,j])`. Where `B[i,i] B[j,j]` is zero (an entry whose column is
zero) the difference itself is taken, so that a pair of zero columns does not read `NaN`.
"""
function _ff_measure(A::AbstractMatrix, B::AbstractMatrix)
    worst = 0.0
    for j in axes(B, 2), i in axes(B, 1)
        den = sqrt(B[i, i] * B[j, j])
        x = abs(A[i, j] - B[i, j])
        worst = max(worst, den > 0 ? x / den : x)
    end
    return worst
end

"""
    _ff_products(p, theta) -> (; forward, adjoint, same_diagonal, all_rows, data_rows)

With `J = jacobian(p, θ)`, `F = _folded(J)`, `d = _gauss_newton_diagonal(p, J)` and three pairs of random vectors from `Xoshiro(24)`,
`v` over θ and `w` over all rows: `forward` the largest `maximum(abs, jvp!(F, v) - jvp!(J, v)) / maximum(abs, jvp!(J, v))`;
`adjoint` the largest `maximum(abs.(jtvp!(F, w) - jtvp!(J, w)) ./ sqrt.(d)) / norm(w)`; `same_diagonal` whether
`_gauss_newton_diagonal(p, F) .=== d`; `all_rows` and `data_rows` FJ1's measure between `normal_matrices(p, θ)` and
`_ff_matrices(p, J)`, first and second matrix.
"""
function _ff_products(p, theta)
    J = TRUST.jacobian(p, theta)
    F = _folded(J)
    d = _gauss_newton_diagonal(p, J)
    n = length(theta)
    m = _ff_nrows(p)
    rng = Xoshiro(24)
    forward = 0.0
    adjoint = 0.0
    for _ in 1:3
        v = randn(rng, n)
        w = randn(rng, m)
        a = jvp!(zeros(m), p, F, v)
        b = jvp!(zeros(m), p, J, v)
        forward = max(forward, maximum(abs, a .- b) / maximum(abs, b))
        a = jtvp!(zeros(n), p, F, w)
        b = jtvp!(zeros(n), p, J, w)
        adjoint = max(adjoint, maximum(abs.(a .- b) ./ sqrt.(d)) / norm(w))
    end
    same_diagonal = all(_gauss_newton_diagonal(p, F) .=== d)
    A, Ad = TRUST.normal_matrices(p, theta)
    B, Bd = _ff_matrices(p, J)
    return (; forward, adjoint, same_diagonal, all_rows=_ff_measure(A, B), data_rows=_ff_measure(Ad, Bd))
end

"""
    _ff_step(p, theta) -> Float64

One inner solve from θ, folded and not. `J`, `F` as above; `r = _full_residuals(p, θ)`; `g = jtvp!(J, r)`;
`d = _gauss_newton_floor(_gauss_newton_diagonal(p, J))`; the scale of μ as `solve` forms it, `dot(q, q) / dot(u, u)` with
`u = randn(Xoshiro(1), n)` and `q = jvp!(J, u)`. For μ that scale times 1e-3, 1e-6 and 1e-9, `a` is `_cgls` on `F` and `b` the same
on `J`, both solved to `1e-13`; the largest `maximum(abs, a - b) / maximum(abs, b)`.
"""
function _ff_step(p, theta)
    J = TRUST.jacobian(p, theta)
    F = _folded(J)
    n = length(theta)
    m = _ff_nrows(p)
    r = _full_residuals(p, theta)
    g = jtvp!(zeros(n), p, J, r)
    d = _gauss_newton_floor(_gauss_newton_diagonal(p, J))
    u = randn(Xoshiro(1), n)
    q = jvp!(zeros(m), p, J, u)
    scale = dot(q, q) / dot(u, u)
    worst = 0.0
    for factor in (1e-3, 1e-6, 1e-9)
        mu = scale * factor
        a, _ = _cgls(p, F, r, g, mu, 1e-13, 2000; precond=d .+ mu)
        b, _ = _cgls(p, J, r, g, mu, 1e-13, 2000; precond=d .+ mu)
        worst = max(worst, maximum(abs, a .- b) / maximum(abs, b))
    end
    return worst
end

"""
    _ff_unfolded_solve(p, start; iterations = 100) -> (; theta, objective, first_objective)

Levenberg-Marquardt as `solve` runs it at `bcc92cb`, with `LevenbergMarquardt()`'s defaults and the Jacobian never folded: the same
μ seed, the same `_cgls` call with `J`, the same acceptance, μ update and three stopping rules (gradient, step size, no predicted
decrease). The objective is `sum(abs2, r)`.
"""
function _ff_unfolded_solve(p, start; iterations::Int=100)
    opt = LevenbergMarquardt(; iterations=iterations)
    y = Vector{Float64}(start)
    n = length(y)
    r = _full_residuals(p, y)
    Jac = TRUST.jacobian(p, y)
    F = 0.5 * sum(abs2, r)
    first_objective = 2 * F
    gvec = zeros(Float64, n)
    jtvp!(gvec, p, Jac, r)
    dg = opt.precondition ? _gauss_newton_floor(_gauss_newton_diagonal(p, Jac)) : nothing

    rng = Xoshiro(opt.seed)
    u = randn(rng, n)
    q0 = Vector{Float64}(undef, length(r))
    jvp!(q0, p, Jac, u)
    s_est = dot(q0, q0) / dot(u, u)
    mu = s_est == 0 ? opt.mu_init : opt.mu_init * s_est
    nu = 2.0

    for k in 1:opt.iterations
        maximum(abs, gvec) * 2 <= opt.g_abstol && break
        precond = dg === nothing ? nothing : dg .+ mu
        delta, _ = _cgls(p, Jac, r, gvec, mu, opt.cgls_tol, opt.cgls_maxiter; precond=precond)
        y_new = y .+ delta
        r_new = _full_residuals(p, y_new)
        Fnew = 0.5 * sum(abs2, r_new)
        pred = 0.5 * dot(delta, mu .* delta .- gvec)
        rho = (F - Fnew) / pred
        if rho > 0
            xtol_ok = norm(delta) <= opt.x_reltol * (norm(y_new) + opt.x_reltol)
            y = y_new
            r = r_new
            F = Fnew
            Jac = TRUST.jacobian(p, y)
            jtvp!(gvec, p, Jac, r)
            dg = opt.precondition ? _gauss_newton_floor(_gauss_newton_diagonal(p, Jac)) : nothing
            mu *= max(1 / 3, 1 - (2 * rho - 1)^3)
            nu = 2.0
            xtol_ok && break
        else
            2 * pred <= 1e-12 * max(2 * F, 1.0) && break
            mu *= nu
            nu *= 2.0
        end
    end
    return (; theta=y, objective=2 * F, first_objective)
end

"""
    _ff_fits(p, theta; starts = 3) -> (; sigma, of_start, of_end)

From θ and from `θ .+ 0.02 .* randn(Xoshiro(s), n)` for `s = 2, 3`: `a = _ff_unfolded_solve(p, x)` and
`b = solve(p, LevenbergMarquardt(; iterations = 100); start = x)` with the logger silenced. With `f = _free_entries(p.pspec, a.theta)`
and `C = inv(cholesky(Symmetric(_ff_matrices(p, jacobian(p, a.theta))[1][f, f])))`: `sigma` the largest
`abs(b.theta[f] - a.theta[f]) ./ sqrt.(diag(C))`, `of_start` the largest `abs(b.objective - a.objective) / a.first_objective`,
`of_end` the same over `a.objective`.
"""
function _ff_fits(p, theta; starts::Int=3)
    n = length(theta)
    sigma = 0.0
    of_start = 0.0
    of_end = 0.0
    for s in 1:starts
        x = s == 1 ? Vector{Float64}(theta) : theta .+ 0.02 .* randn(Xoshiro(s), n)
        a = _ff_unfolded_solve(p, x)
        b = with_logger(NullLogger()) do
            TRUST.solve(p, LevenbergMarquardt(; iterations=100); start=x)
        end
        f = _free_entries(p.pspec, a.theta)
        C = inv(cholesky(Symmetric(_ff_matrices(p, TRUST.jacobian(p, a.theta))[1][f, f])))
        sigma = max(sigma, maximum(abs.(b.theta[f] .- a.theta[f]) ./ sqrt.(diag(C))))
        of_start = max(of_start, abs(b.objective - a.objective) / a.first_objective)
        of_end = max(of_end, abs(b.objective - a.objective) / a.objective)
    end
    return (; sigma, of_start, of_end)
end
