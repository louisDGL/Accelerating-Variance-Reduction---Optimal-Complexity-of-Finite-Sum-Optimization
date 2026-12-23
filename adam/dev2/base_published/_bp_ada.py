"""Engine of the lineage base_published: Ada Newton (Mokhtari, Daneshmand, Lucchi, Hofmann, Ribeiro, "Adaptive Newton
Method for Empirical Risk Minimization to Statistical Accuracy", NeurIPS 2016, arXiv:1605.07659v1), followed by
Newton's method with backtracking on the full objective (no SPEC: not a method file).

As read on the rendered pages of arXiv:1605.07659v1:
  * eq. (4), page 2: R_n(w) = L_n(w) + (c V_n/2) ||w||^2 on the first n samples, V_n the statistical accuracy;
    page 2: "without loss of generality, we have assumed S_n = {z_1, ..., z_n} contains the first n elements of T".
  * eqs. (5)-(7), page 3: gradient and Hessian of R_n at w_m, one Newton step with unit step size.
  * Algorithm 1, page 4: parameters alpha_0 > 1 and 0 < beta < 1; input m_0 and w_{m_0} with
    ||grad R_n(w_n)|| < sqrt(2c) V_n; main loop: w_m = w_n, m = n, alpha = alpha_0; repeat {n = max{alpha m, N};
    gradient (5) and Hessian (6) at w_m; Newton update (7); gradient at w_n (step 10); alpha = beta alpha} until
    ||grad R_n(w_n)|| > sqrt(2c) V_n. Read as printed, "max" and ">" make the loop meaningless; the text of page 4
    says what is meant ("backtracking the increase in the sample size until we guarantee that w_n minimizes the
    empirical risk R_n(w_n) to within its statistical accuracy", with eq. (12): R_n(w_n) - R_n(w_n*) <=
    ||grad R_n(w_n)||^2/(2 c V_n)): implemented as n = min{alpha m, N} and "until ||grad R_n(w_n)|| <= sqrt(2c) V_n".
  * Experiments, page 7: logistic loss, V_n = 1/n, c = 200, alpha = 2 ("the condition ... is always satisfied and
    there is no need for reducing the factor alpha"), m_0 = 124 for p = 74 features, a warm-up by gradient descent
    on the m_0 samples; page 8: "other algorithms such as Newton's method ... can also be used for the warm up";
    page 8: once n = N "the convergence path of Ada Newton becomes quadratic" (Newton on R_N continues).

Adaptation to the benchmark (ours). The final problem R_N must be the benchmark's objective, so c V_N = lam with
V_n = 1/n (the paper's experimental law): c = lam N (c = 1 at lam = 1/n, against 200 in the paper's experiment, a
problem 200 times less regularized; the sufficient condition of Proposition 2, page 3, c > 64 (sqrt(M) + 2)^2 for
alpha = 2, is NOT met: the backtracking of alpha is what is left to guard the iteration). Intermediate problems:
regularization c/n = lam N/n. The order of the samples is a random permutation of the rows (seeded). Warm-up: Newton
with Armijo backtracking on R_{m_0} (the paper allows Newton for the warm-up), at most 50 iterations, until the
statistical-accuracy test holds. Backtracking guard (ours): when alpha m < m + 1 (no growth left) or after 8
reductions, the last Newton step is accepted and the next stage starts. Final phase: once n = N and its test holds,
Newton's method with Armijo backtracking on the full objective (the loop of newton_exact.py / _bp_ssn.py with the
exact Hessian) until the harness stops the run at the target or the budget.

Charges (the accounting of the roster): residuals of a row at a point are charged once (prob.residuals, one
component gradient per row); the residuals of the first m rows at w_m, computed by the test of the previous stage,
are reused for the gradient (5) (the paper's remark, page 4: "That computation can be reused"); the Hessian on n rows
is K (K - 1)/2 weighted Gram matrices (n/N matrix passes each, prob.weighted_gram); the trial values of the line
searches (warm-up on m_0 rows, final phase on all rows) are charged one component gradient per row and trial
(_value_residuals below, the pattern of newton_cg.full_value_residuals, which reads prob._X like that helper of the
roster and charges like prob.residuals); Cholesky in seconds only.

Resource rule (as _bp_ssn.py): K d > KD_MAX = 4096 is not attempted (MNIST). Dense data only."""
import os
import sys

import numpy as np
import scipy.linalg as sla

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core  # noqa: E402
import newton_cg  # noqa: E402

C1, SHRINK, MAX_TRIALS = newton_cg.C1, newton_cg.SHRINK, newton_cg.MAX_TRIALS
KD_MAX = 4096
LAST = {}


def _value_residuals(prob, W, idx, reg):
    """(mean loss on rows idx + reg/2 ||W||^2, residuals of the rows idx); charges len(idx) component gradients."""
    X = prob._X[idx]
    y = prob._y[idx]
    prob.grads += len(idx)
    Z = X @ W.T
    mx = Z.max(axis=1)
    lse = np.log(np.exp(Z - mx[:, None]).sum(axis=1)) + mx
    F = float((lse - Z[np.arange(len(idx)), y]).mean() + 0.5 * reg * np.vdot(W, W))
    return F, core.residual_rows(Z, y)


def _hessian(prob, R, idx, reg):
    """reg I + (1/|idx|) sum_{i in idx} (diag(p_i) - p_i p_i^T) (x) x_i x_i^T; R the residuals of the rows idx.
    Charges K (K - 1)/2 len(idx)/N matrix passes."""
    K, d = prob.K, prob.d
    P = prob.probabilities(R, idx)
    w = 1.0 / len(idx)
    H = np.zeros((K, d, K, d))
    for k in range(K):
        for j in range(k + 1, K):
            B = prob.weighted_gram(idx, -w * P[:, k] * P[:, j])
            H[k, :, j, :] = B
            H[j, :, k, :] = B
            H[k, :, k, :] -= B
            H[j, :, j, :] -= B
    H = H.reshape(K * d, K * d)
    H[np.diag_indices_from(H)] += reg
    return H


def _newton_dir(H, G):
    cf = sla.cho_factor(H, lower=True, overwrite_a=True, check_finite=True)
    return -sla.cho_solve(cf, G.ravel(), check_finite=False).reshape(G.shape)


def ada_loop(prob, rec, seed, c0, alpha0, beta=0.5):
    N, K, d, lam = prob.n, prob.K, prob.d, prob.lam
    LAST.clear()
    LAST.update({"stages": [], "warmup": 0, "final": 0, "declined": False, "guards": 0})
    if K * d > KD_MAX:
        LAST["declined"] = True
        rec.note_memory(0)
        return np.zeros((K, d))
    c = lam * N                                           # c V_N = lam, V_n = 1/n
    perm = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1]).permutation(N)
    rec.note_memory(N * K + (K * d) ** 2 + 5 * K * d + N)
    W = np.zeros((K, d))
    m = int(min(N, max(K * d, np.ceil(c0 * (K - 1) * d))))   # at least K d rows (our guard)

    # --- warm-up on R_{m}: Newton with Armijo backtracking (paper, page 8: Newton may be used for the warm-up)
    idx = np.sort(perm[:m])
    reg = c / m
    F, R = _value_residuals(prob, W, idx, reg)
    for _ in range(50):
        G = prob.backproject(R, idx) / m + reg * W
        if np.linalg.norm(G) <= np.sqrt(2 * c) / m or rec.stop:
            break
        p = _newton_dir(_hessian(prob, R, idx, reg), G)
        slope = float(np.vdot(G, p))
        if not slope < 0:
            break
        a, ok = 1.0, False
        for _ in range(MAX_TRIALS):
            if not rec.room(m):
                return W
            Ft, Rt = _value_residuals(prob, W + a * p, idx, reg)
            if Ft <= F + C1 * a * slope:
                ok = True
                break
            a *= SHRINK
        if not ok:
            break
        W, F, R = W + a * p, Ft, Rt
        LAST["warmup"] += 1
        rec.after_update(W)
    if rec.stop:
        return W

    # --- main loop of Algorithm 1: grow the sample, one Newton step per stage
    Rm = R                                               # residuals of rows idx_m = sort(perm[:m]) at W
    while m < N and not rec.stop:
        alpha, tries = alpha0, 0
        cache_new = None                                 # residuals at W of rows perm[m:n_max] (computed once)
        while True:
            n = int(min(N, np.floor(alpha * m)))
            guard = n <= m or tries >= 8
            if n <= m:
                n = min(N, m + 1)
            new = perm[m:n]
            if cache_new is None or len(cache_new[0]) < len(new):
                if not rec.room(len(new)):
                    return W
                cache_new = (new, prob.residuals(W, np.sort(new)), np.sort(new))
            # residuals at W of the rows of perm[:n], in the order of sort(perm[:n])
            idx_n = np.sort(perm[:n])
            Rn = _gather(prob, Rm, np.sort(perm[:m]), cache_new, new, idx_n)
            reg = c / n
            G = prob.backproject(Rn, idx_n) / n + reg * W
            p = _newton_dir(_hessian(prob, Rn, idx_n, reg), G)
            Wn = W + p
            if not rec.room(n):
                return W
            Ft, Rt = _value_residuals(prob, Wn, idx_n, reg)    # value: needed by the final phase when n = N
            Gt = prob.backproject(Rt, idx_n) / n + reg * Wn
            ok = np.linalg.norm(Gt) <= np.sqrt(2 * c) / n
            tries += 1
            if ok or guard:
                if not ok:
                    LAST["guards"] += 1
                break
            alpha = beta * alpha
        LAST["stages"].append((int(n), int(tries), bool(ok)))
        W, m, Rm, F = Wn, n, Rt, Ft
        rec.after_update(W)

    # --- final phase: Newton with Armijo backtracking on the full objective
    if rec.stop:
        return W
    R = Rm                                              # residuals of all rows (sort(perm[:N]) = arange(N)) at W
    if m < N or not np.isfinite(F):                     # (cannot happen: the main loop ends with m = N)
        return W
    while not rec.stop:                                 # F = full objective at W (stage test with reg = c/N = lam)
        G = prob.full_backproject(R) / N + lam * W
        p = _newton_dir(_hessian(prob, R, np.arange(N), lam), G)
        slope = float(np.vdot(G, p))
        if not slope < 0:
            break
        a, ok = 1.0, False
        for _ in range(MAX_TRIALS):
            if not rec.room(N):
                return W
            Ft, Rt = newton_cg.full_value_residuals(prob, W + a * p)
            if Ft <= F + C1 * a * slope:
                ok = True
                break
            a *= SHRINK
        if not ok:
            break
        W, F, R = W + a * p, Ft, Rt
        LAST["final"] += 1
        rec.after_update(W)
    return W


def _gather(prob, Rm, idx_m, cache_new, new, idx_n):
    """Residual rows of idx_n (sorted) from those of idx_m (sorted) and of the cached new rows (sorted)."""
    _, Rnew_all, idx_new_all = cache_new
    keep = np.isin(idx_new_all, new, assume_unique=True)
    rows = np.concatenate([idx_m, idx_new_all[keep]])
    vals = np.concatenate([Rm, Rnew_all[keep]], axis=0)
    order = np.argsort(rows, kind="stable")
    assert np.array_equal(rows[order], idx_n)
    return vals[order]
