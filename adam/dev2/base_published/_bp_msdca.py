"""Engine of the mini-batch SDCA experiment (lineage base_published, DEVELOPMENT ONLY, not submitted): Algorithm 1
(mSDCA) of Takac, Richtarik, Srebro, "Distributed mini-batch SDCA", arXiv:1507.08322v1 (2015), at the protocol's
batch size, for binary problems, with the exact one-dimensional solver of LIBLINEAR's dual CD (_bp_dcd.py).

Source, rendered pages 3 to 5 of the arXiv PDF: the update (2), page 3: Delta alpha_i = argmax_delta
-phi_i^*(-alpha_i - delta) - (1/(2 lam n)) v_i delta^2 - w_alpha^T x_i delta, all i of the batch S_t from the same
w_alpha, summed (Algorithm 1, page 4); "Standard mini-batch SDCA": S_t uniform over the subsets of size b (page 3);
ESO weights, page 5: v_i = (1 + (b - 1)(n sigma^2 - 1)/max(1, n - 1)) ||x_i||^2 with sigma^2 = max_{||a|| = 1}
(1/n) ||X^T D^{-1/2} a||^2, D = diag(X X^T), "we can estimate it using e.g. power method". With v_i = ||x_i||^2 the
update is the exact coordinate maximisation (page 3), i.e. LIBLINEAR's sub-problem; with v_i = beta ||x_i||^2 it is
the same sub-problem with a = beta Q_ii, solved by the same Algorithm 4 (Yu, Huang, Lin 2011, page 13).

DEVELOPMENT CHOICES (this file is an experiment, not a baseline): beta from n sigma^2 computed by an ORACLE (power
iteration on the row-normalised data, read from prob._X, NOT CHARGED: favourable to the method), or beta given in
cfg; the inner tolerance is fixed (the paper's argmax is exact; eps' = 1e-8 by default, or LIBLINEAR's schedule
per n/b iterations with cfg["schedule"]); cfg["perm"]: batches are consecutive chunks of a fresh permutation
per epoch instead of the paper's independent uniform subsets (variant, the analogue of SDCA-Perm); the initial point and the charges are those of _bp_dcd.py (lazy
alpha_init, margins from the residuals of the batch, b component gradients per iteration, fallbacks by
prob.project charged 1/4 per row, update by prob.backproject at no charge)."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402,F401

XI = 0.1
MAX_INNER = 100
EPS1, EPS2 = 1e-3, 1e-8
PY_FLOOR = 1e-6
ZFLOOR = 1e-300
LAST = {}


def oracle_nsigma2(prob, iters=300):
    """n sigma^2 = largest eigenvalue of Xn^T Xn, Xn = D^{-1/2} X (rows of unit norm). Power iteration on the data
    itself: an oracle, NOT charged (development only)."""
    X = prob._X
    sq = np.asarray(prob.feature_stats()[0], dtype=np.float64)
    s = 1.0 / np.sqrt(np.maximum(sq, 1e-300))
    rng = np.random.default_rng(0)
    v = rng.standard_normal(prob.d)
    v /= np.linalg.norm(v)
    lam_est = 0.0
    for _ in range(iters):
        u = s * np.asarray(X @ v).ravel()
        v2 = np.asarray(X.T @ (s * u)).ravel()
        lam_new = float(np.linalg.norm(v2))
        v = v2 / lam_new
        if abs(lam_new - lam_est) <= 1e-6 * lam_new:
            lam_est = lam_new
            break
        lam_est = lam_new
    return lam_est


def msdca_loop(prob, rec, seed, beta=None, inner_eps=1e-8, schedule=False, perm=False):
    n, K, d = prob.n, prob.K, prob.d
    W = np.zeros((K, d))
    LAST.clear()
    LAST.update({"declined": False, "iters": 0, "newton": 0, "fallbacks": 0, "beta": None, "nsigma2": None})
    if K != 2:
        LAST["declined"] = True
        return W
    b = int(prob.b)
    if beta is None:
        ns2 = oracle_nsigma2(prob)
        LAST["nsigma2"] = ns2
        beta = 1.0 + (b - 1) * (ns2 - 1.0) / max(1, n - 1)
    LAST["beta"] = beta
    C = 2.0 / (prob.lam * n)
    sq = np.asarray(prob.feature_stats()[0], dtype=np.float64)
    a_init = min(EPS1 * C, EPS2)
    alpha = np.full(n, a_init)
    calpha = np.full(n, C - a_init)
    visited = np.zeros(n, dtype=bool)
    ylab = np.zeros(n, dtype=np.int8)
    rec.note_memory(4 * n)
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
    eps = 1e-2 if schedule else inner_eps
    per_epoch = max(1, n // b)
    newton_epoch = 0
    order, pos_in = None, n
    while not rec.stop:
        if not rec.room(b * (1.0 + 1.0 / (2.0 * K))):
            break
        if perm:                                   # variant (not the paper's sampling): consecutive chunks of a
            if pos_in + b > n:                     # fresh permutation per epoch (the last partial chunk dropped)
                order, pos_in = rng.permutation(n), 0
            idx = np.sort(order[pos_in:pos_in + b])
            pos_in += b
        else:
            idx = np.sort(rng.choice(n, size=b, replace=False))
        R = prob.residuals(W, idx)
        first = ~visited[idx]
        if first.any():
            P = prob.probabilities(R[first], idx[first])
            ylab[idx[first]] = np.where((P[:, 1] - R[first, 1]) > 0.5, 1, -1)
        y = ylab[idx].astype(np.float64)
        pos = y > 0
        p_o = np.where(pos, R[:, 0], R[:, 1])
        r_y = np.where(pos, R[:, 1], R[:, 0])
        p_y = r_y + 1.0
        with np.errstate(divide="ignore", invalid="ignore"):
            m1 = np.log1p(-p_o) - np.log(p_o)
            m2 = np.log(p_y) - np.log1p(-p_y)
        ywtx = np.where(p_o <= 0.5, m1, m2)
        bad = ((p_o <= 0.5) & (p_o <= 0.0)) | ((p_o > 0.5) & (p_y < PY_FLOOR)) | ~np.isfinite(ywtx)
        if bad.any():
            ib = idx[bad]
            m = np.asarray(prob.project((W[1] - W[0])[:, None], ib))[:, 0]
            ywtx[bad] = y[bad] * m
            LAST["fallbacks"] += int(bad.sum())
        a = beta * sq[idx]
        bb = ywtx + np.where(first, a_init * sq[idx], 0.0)     # (Q alpha)_i; the alpha_init w lacks uses Q_ii
        al, cal = alpha[idx], calpha[idx]
        sign = np.where(0.5 * a * (cal - al) + bb < 0.0, -1.0, 1.0)
        aold = np.where(sign < 0, cal, al)
        z = np.where(C - aold < 0.5 * C, 0.1 * aold, aold)
        z = np.maximum(z, ZFLOOR)
        gp = a * (z - aold) + sign * bb + np.log(z / (C - z))
        moved = np.zeros(b, dtype=bool)
        for _ in range(MAX_INNER + 1):
            act = np.abs(gp) >= eps
            if not act.any():
                break
            moved |= act
            gpp = a + C / (C - z) / z
            tmp = z - gp / gpp
            znew = np.where(tmp <= 0.0, XI * z, tmp)
            z = np.where(act, np.maximum(znew, ZFLOOR), z)
            gp = a * (z - aold) + sign * bb + np.log(z / (C - z))
            newton_epoch += int(act.sum())
        coef = np.where(moved, sign * (z - aold) * y, 0.0)
        newa = np.where(sign > 0, z, C - z)
        alpha[idx] = np.where(moved, newa, al)
        calpha[idx] = np.where(moved, C - newa, cal)
        coef = coef + np.where(first, a_init * y, 0.0)
        visited[idx] = True
        W += prob.backproject(np.stack([-0.5 * coef, 0.5 * coef], axis=1), idx)
        rec.after_update(W)
        LAST["iters"] += 1
        if LAST["iters"] % per_epoch == 0:
            LAST["newton"] += newton_epoch
            if schedule and newton_epoch <= n // 10:
                eps = max(1e-8, 0.1 * eps)
            newton_epoch = 0
    return W
