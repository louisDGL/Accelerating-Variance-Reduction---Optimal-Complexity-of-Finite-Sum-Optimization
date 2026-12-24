"""Engine of bp_dss_ncg: the Newton-CG method with dynamic sampling of Byrd, Chin, Nocedal and Wu (2012), lineage
base_published.

SOURCE (rendered pages of the authors' PDF, users.iems.northwestern.edu/~nocedal/PDFfiles/dss.pdf): Byrd, Chin,
Nocedal, Wu, "Sample size selection in optimization methods for machine learning", Mathematical Programming 134
(2012) 127-155. Section 3, page 4 (at every iteration a NEW sample of the same size is selected while the test holds,
otherwise a larger one); the variance estimate (3.6), the test (3.9) ||Var_{i in S}(grad l(w; i))||_1 / |S| <=
theta^2 ||grad J_S(w)||_2^2 and the new size (3.12) |S^| = ||Var_{i in S}(grad l(w; i))||_1 / (theta^2 ||grad
J_S(w)||^2), page 5; Algorithm 3.1, page 6; Section 5, pages 15-16 (system (5.1) grad^2 J_H(w) d = -grad J_S(w), constant
ratio R = |H_k|/|S_k| (5.2), the CG stop from the variance of the sampled Hessian-vector products (5.6), computed once
at the start of CG); Algorithm 5.1 (modified CG: d_0 = 0, Psi = 0, r_0 = grad J_S, p_0 = -r_0, while ||r_j||^2 > Psi:
s_j = grad^2 J_H p_j, at j = 0 gamma = ||Var_{i in H}(grad^2 l(w; i) p_0)||_1 / (|H| ||p_0||^2), CG update, Psi = gamma
||d_j||^2), page 17; Algorithm 5.2 (Wolfe conditions on J_S with 0 < c1 < c2 < 1, steps 5-7: new sample of the same
size, augment by (3.12) if (3.9) fails, H_k subset of S_k with |H_k| = R |S_k|), page 18; the settings of the
experiment, page 19: R = 0.1, initial sample S_0 of 1 % of the training set, theta = 0.5.

NOT GIVEN BY THE PAPER (my choices, fixed before any run): the Wolfe constants c1 = 1e-4, c2 = 0.9 (the usual values)
and the line search procedure (unit trial step; bisection between the last step that failed the sufficient decrease
and the last that failed the curvature condition, doubling while no upper bracket exists; at most 40 trials; if none
satisfies both conditions the last step satisfying the sufficient decrease is taken, else no step and the next
iteration redraws the sample); samples drawn uniformly without replacement, an augmentation adds rows not yet in the
sample; a cap of 2 K d CG iterations (CG on a K d system; never reached in my runs, LAST["cg_cap_hits"]); W_0 = 0.

THE BENCHMARK OBJECTIVE. J_S(W) = (1/|S|) sum_{i in S} l_i(W) + (lam/2) ||W||_F^2 (the regularizer in every sampled
objective, so that J_S = F when S is all rows). Per-sample gradient l_i' = r_i x_i^T (r_i the residual row), so
sum_i ||grad l_i - mean||_F^2 = sum_i ||r_i||^2 ||x_i||^2 - |S| ||mean||_F^2, read from the residuals and the row norms
(prob.feature_stats) at no charge; the same for the per-sample Hessian-vector products u_i x_i^T (u_i the rows of
prob.hess_vec_residuals).

CHARGES. Evaluating J_S and its gradient on a sample: |S| component gradients (value_residuals_rows below: the
sampled version of newton_cg.full_value_residuals, the helper that newton_cg.py, newton_exact and bp_ssn_* use for
function values, reading the rows of the data directly as that helper does, and charging exactly as
prob.residuals). One Hessian-vector product on H: |H| component gradients (prob.hess_vec_residuals). Every line search
trial: |S|. When S is all the rows the accepted trial's residuals give the next gradient at no charge (as in
newton_cg.py); otherwise the next iteration draws a new sample and pays for it. No matrix pass.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

C1, C2, MAX_TRIALS = 1e-4, 0.9, 40
S0_FRAC = 0.01           # initial sample: 1 % of the rows (page 19)

LAST = {}


def value_residuals_rows(prob, W, idx):
    """(J_S(W), residuals of the rows idx) for len(idx) component gradients: the sampled form of
    newton_cg.full_value_residuals (same arithmetic as the harness objective)."""
    X = prob._X if idx is None else prob._X[idx]
    y = prob._y if idx is None else prob._y[idx]
    m = prob.n if idx is None else len(idx)
    prob.grads += m
    Z = np.asarray(X @ W.T)
    zmax = Z.max(axis=1)
    lse = np.log(np.exp(Z - zmax[:, None]).sum(axis=1)) + zmax
    F = float((lse - Z[np.arange(m), y]).mean() + 0.5 * prob.lam * np.vdot(W, W))
    return F, core.residual_rows(Z, y)


def dss_loop(prob, rec, seed, R_ratio, theta):
    n, K, d, lam = prob.n, prob.K, prob.d, prob.lam
    W = np.zeros((K, d))
    sq = np.asarray(prob.feature_stats()[0], dtype=np.float64)
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
    R_ratio = min(float(R_ratio), 1.0)
    theta = min(float(theta), 0.999999)
    LAST.clear()
    LAST.update({"sizes": [], "cg": [], "alphas": [], "trials": [], "cg_cap_hits": 0, "no_step": 0})
    rec.note_memory(n + 6 * K * d)
    size = max(2, int(math.ceil(S0_FRAC * n)))

    def draw(m, exclude=None):
        if m >= n:
            return None
        if exclude is None:
            return np.sort(rng.choice(n, m, replace=False))
        mask = np.ones(n, dtype=bool)
        mask[exclude] = False
        pool = np.flatnonzero(mask)
        return np.sort(rng.choice(pool, m, replace=False))

    def stats(R, idx):
        rows = sq if idx is None else sq[idx]
        m = n if idx is None else len(idx)
        gl = (prob.full_backproject(R) if idx is None else prob.backproject(R, idx)) / m
        dev = float(np.dot((R * R).sum(axis=1), rows)) - m * float(np.vdot(gl, gl))
        return gl, max(dev, 0.0) / max(m - 1, 1)

    S = draw(size)
    if not rec.room(size):
        return W
    F, R = value_residuals_rows(prob, W, S)
    try:
        while not rec.stop:
            m = n if S is None else len(S)
            gl, var = stats(R, S)
            G = gl + lam * W
            gn2 = float(np.vdot(G, G))
            # test (3.9) and augmentation (3.12)
            if m < n and var / m > theta * theta * gn2:
                new = n if theta <= 0.0 or gn2 == 0.0 else int(math.ceil(var / (theta * theta * gn2)))
                new = min(max(new, m + 1), n)
                if not rec.room(new - m):
                    break
                if new >= n:
                    add = np.setdiff1d(np.arange(n), S)
                else:
                    add = draw(new - m, exclude=S)
                Fa, Ra = value_residuals_rows(prob, W, add)
                # J_S on the union: losses of the two parts weighted by their sizes (regularizer once)
                reg = 0.5 * lam * float(np.vdot(W, W))
                F = ((F - reg) * m + (Fa - reg) * len(add)) / (m + len(add)) + reg
                Su = np.concatenate([S, add])
                order = np.argsort(Su, kind="stable")
                R = np.concatenate([R, Ra])[order]
                S = None if len(Su) >= n else Su[order]
                m = n if S is None else len(S)
                gl, var = stats(R, S)
                G = gl + lam * W
                gn2 = float(np.vdot(G, G))
            LAST["sizes"].append(m)
            if gn2 == 0.0:
                break
            # Hessian sample H subset of S, |H| = R |S|
            h = max(1, int(round(R_ratio * m)))
            if S is None:
                H = None if h >= n else np.sort(rng.choice(n, h, replace=False))
            else:
                H = S if h >= m else np.sort(rng.choice(S, h, replace=False))
            hm = n if H is None else len(H)
            if H is None:
                RH = R
            elif S is None:
                RH = R[H]
            else:
                RH = R[np.searchsorted(S, H)]
            # Algorithm 5.1
            dd = np.zeros_like(W)
            r = G.copy()
            p = -r
            psi = 0.0
            rr = gn2
            j = 0
            gamma = 0.0
            while rr > psi:
                if j >= 2 * K * d:
                    LAST["cg_cap_hits"] += 1
                    break
                if not rec.room(hm):
                    raise StopIteration
                U = prob.hess_vec_residuals(W, p, H, R=RH)
                Hp = (prob.full_backproject(U) if H is None else prob.backproject(U, H)) / hm + lam * p
                if j == 0:
                    rows = sq if H is None else sq[H]
                    ul = (Hp - lam * p)
                    dev = float(np.dot((U * U).sum(axis=1), rows)) - hm * float(np.vdot(ul, ul))
                    gamma = max(dev, 0.0) / max(hm - 1, 1) / (hm * float(np.vdot(p, p)))
                curv = float(np.vdot(p, Hp))
                if curv <= 0.0:
                    break
                a = rr / curv
                dd = dd + a * p
                r = r + a * Hp
                rr_new = float(np.vdot(r, r))
                p = -r + (rr_new / rr) * p
                rr = rr_new
                j += 1
                psi = gamma * float(np.vdot(dd, dd))
            LAST["cg"].append(j)
            if j == 0:
                dd = -G
            # Wolfe line search on J_S
            slope = float(np.vdot(G, dd))
            if slope >= 0.0:
                dd, slope = -G, -gn2
            alpha, lo, hi = 1.0, 0.0, math.inf
            best = None
            trials = 0
            accepted = None
            while trials < MAX_TRIALS:
                if not rec.room(m):
                    raise StopIteration
                Wt = W + alpha * dd
                Ft, Rt = value_residuals_rows(prob, Wt, S)
                trials += 1
                if Ft > F + C1 * alpha * slope:
                    hi = alpha
                    alpha = 0.5 * (lo + hi)
                    continue
                glt = (prob.full_backproject(Rt) if S is None else prob.backproject(Rt, S)) / m
                Gt = glt + lam * Wt
                best = (alpha, Wt, Ft, Rt)
                if float(np.vdot(Gt, dd)) < C2 * slope:
                    lo = alpha
                    alpha = 2.0 * alpha if hi == math.inf else 0.5 * (lo + hi)
                    continue
                accepted = best
                break
            if accepted is None:
                accepted = best
            LAST["trials"].append(trials)
            if accepted is None:
                LAST["no_step"] += 1
                LAST["alphas"].append(0.0)
            else:
                alpha, W, F, R = accepted
                LAST["alphas"].append(alpha)
                rec.after_update(W)
            if rec.stop:
                break
            # step 5: a new sample of the same size (all rows: nothing to draw, the gradient is free)
            if S is not None:
                if not rec.room(m):
                    break
                S = draw(m)
                F, R = value_residuals_rows(prob, W, S)
    except StopIteration:
        pass
    return W
