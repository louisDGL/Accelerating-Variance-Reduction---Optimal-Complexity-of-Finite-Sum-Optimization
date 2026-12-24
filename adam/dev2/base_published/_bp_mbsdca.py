"""Engine of bp_mbsdca (lineage base_published, role published): mini-batch stochastic dual coordinate ascent for
L2-regularised logistic regression at the protocol's batch size, binary problems (K = 2).

SOURCE (rendered pages 3 to 5 of the arXiv PDF read): Takac, Richtarik, Srebro, "Distributed mini-batch SDCA",
arXiv:1507.08322v1 (2015). Page 3: the dual (D) of (P), the update (2)
    Delta alpha_i = argmax_delta  -phi_i^*(-alpha_i - delta) - (1/(2 lam n)) v_i delta^2 - w_alpha^T x_i delta,
"when v_i = ||x_i||^2 the update exactly agrees with the dual-optimizing update (1)", weights "proportional to the
squared magnitudes, v_i ~ ||x_i||^2"; "standard mini-batch SDCA": S_t a uniform subset of size b. Page 4: Algorithm 1
(all i of S_t from the same w_alpha, updates summed). Page 5: the safe (ESO) weights of standard mini-batch SDCA,
    v_i = (1 + (b - 1)(n sigma^2 - 1)/max(1, n - 1)) ||x_i||^2,
sigma^2 = max_{||a|| = 1} (1/n) ||X^T D^{-1/2} a||^2, D = diag(X X^T), "we can estimate it using e.g. power method".

THE ONE-DIMENSIONAL PROBLEM. With v_i = beta ||x_i||^2, (2) for the log loss is the sub-problem (18) of Yu, Huang,
Lin, Machine Learning 85 (2011) 41-75, page 7, with a = beta Q_ii instead of Q_ii (LIBLINEAR's scaling: alpha in
[0, C], C = 2/(lam n), w = sum y_i alpha_i x_i, W = (-w/2, w/2); derivation in _bp_dcd.py), solved exactly (to
|g'| < 1e-8, the paper's argmax) by Algorithm 4 of that paper, page 13, with LIBLINEAR's start and safeguards
(the code of _bp_dcd.py, vectorised over the batch).

WHAT IS TUNED, WHAT IS FIXED. beta (one hyperparameter, kind log) is tuned on the box of the protocol centred on the
paper's safe value beta_ESO = 1 + (b - 1)(n sigma^2 - 1)/max(1, n - 1); the default track is beta_ESO itself. This
replaces the paper's worst-case rule by a tuned constant of the same form (as the roster tunes the step size of SAGA
around 1/(3L)); the update (2) and Algorithm 1 are unchanged. n sigma^2 is estimated by 10 power iterations on the
row-normalised Gram matrix of a fixed uniform subsample of min(n, 2048) rows (seed 12345), started at the column
root mean squares, times n/m: the recipe of the roster's saga.smoothness ("gower"), here on D^{-1/2} X; each
iteration is prob.project of the subsample on one vector (charged m/(2K) component gradients) and prob.backproject
(no charge). Charged to the run on the default track (setup of run.execute); the centre of the tuning box is
computed the same way outside the runs.

ONE DEVIATION FROM THE PAPER: THE SAMPLING. The batches are the harness's random reshuffling, core.batches(prob,
seed, b, "rr") (a fresh permutation per pass cut into consecutive blocks of b; the last block of a pass is shorter
when b does not divide n), as for the roster's sketchysaga methods, instead of independent uniform subsets. It is
the batch counterpart of SDCA-Perm (Shalev-Shwartz and Zhang, JMLR 14 (2013), journal page 576, read), and the
choice that LIBLINEAR's sequential solver makes (a permutation per outer iteration). Measured (development, seed 0,
beta_ESO given by an uncharged oracle): rcv1 8.0 passes with reshuffling against 14.0 with independent subsets.

INITIAL POINT AND CHARGES (as _bp_dcd.py). The harness starts at W_0 = 0; a row not yet visited holds alpha_i = 0 in
w and alpha_init = min(1e-3 C, 1e-8) in the dual (LIBLINEAR's initial value), its first sub-problem adds the term w
lacks (alpha_init Q_ii) to b and w then receives the whole new alpha_i. Per iteration: prob.residuals of the batch
(b component gradients), from which the margins y_i w^T x_i = log(p_{y_i}/p_other) are read; rows where these digits
are lost (p_{y_i} < 1e-6 or p_other = 0) are read by prob.project (1/(2K) of a gradient more each, LAST["fallbacks"]);
the update of w by prob.backproject of the batch (no charge). Q_ii from prob.feature_stats (no charge). No matrix
pass. K > 2: declined (no update; the paper's losses are scalar)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

XI = 0.1                 # Algorithm 4 (Yu, Huang, Lin, page 21; linear.cpp)
MAX_INNER = 100          # Newton steps per one-dimensional problem (linear.cpp)
INNER_EPS = 1e-8         # |g'| tolerance: the argmax of (2) solved to LIBLINEAR's finest tolerance
EPS1, EPS2 = 1e-3, 1e-8  # alpha_init = min(eps1 C, eps2) (Yu, Huang, Lin (36), page 14)
PY_FLOOR = 1e-6
ZFLOOR = 1e-300          # floating-point guard (as _bp_dcd.py)
POWER_ROWS, POWER_ITERS, POWER_SEED = 2048, 10, 12345

LAST = {}


def nsigma2_estimate(prob):
    """n sigma^2 (page 5) by 10 power iterations on X_S^T D_S^{-1} X_S, S a fixed uniform subsample of m rows, times
    n/m. Charged m/(2K) component gradients per iteration (prob.project on one vector)."""
    n, K = prob.n, prob.K
    rows, cols = prob.feature_stats()
    m = min(n, POWER_ROWS)
    idx = np.sort(np.random.default_rng(POWER_SEED).choice(n, m, replace=False)) if m < n else np.arange(n)
    dinv = 1.0 / np.maximum(np.asarray(rows, dtype=np.float64)[idx], 1e-300)
    v = np.asarray(cols, dtype=np.float64)
    v = v / np.linalg.norm(v)
    top = 0.0
    Rb = np.zeros((m, K))
    for _ in range(POWER_ITERS):
        u = np.asarray(prob.project(v[:, None], idx))[:, 0] * dinv
        Rb[:, 0] = u
        g = np.asarray(prob.backproject(Rb, idx))[0]
        top = float(np.linalg.norm(g))
        if top == 0.0:
            break
        v = g / top
    return top * n / m


def beta_eso(prob):
    """The safe factor of page 5 for standard mini-batch SDCA, with the estimate above (b = the cell's batch size)."""
    n, b = prob.n, int(prob.b)
    return 1.0 + (b - 1) * (nsigma2_estimate(prob) - 1.0) / max(1, n - 1)


def mbsdca_loop(prob, rec, seed, beta):
    n, K = prob.n, prob.K
    W = np.zeros((K, prob.d))
    LAST.clear()
    LAST.update({"declined": False, "iters": 0, "newton": 0, "fallbacks": 0, "beta": beta})
    if K != 2:
        LAST["declined"] = True
        rec.note_memory(0)
        return W
    b = int(prob.b)
    C = 2.0 / (prob.lam * n)
    sq = np.asarray(prob.feature_stats()[0], dtype=np.float64)
    a_init = min(EPS1 * C, EPS2)
    alpha = np.full(n, a_init)
    calpha = np.full(n, C - a_init)
    visited = np.zeros(n, dtype=bool)
    ylab = np.zeros(n, dtype=np.int8)
    rec.note_memory(4 * n)
    stream = core.batches(prob, seed, b, "rr")
    while not rec.stop:
        idx = np.sort(next(stream))
        m = len(idx)
        if not rec.room(m * (1.0 + 1.0 / (2.0 * K))):
            break
        R = prob.residuals(W, idx)
        first = ~visited[idx]
        if first.any():
            P = prob.probabilities(R[first], idx[first])
            ylab[idx[first]] = np.where((P[:, 1] - R[first, 1]) > 0.5, 1, -1)
        y = ylab[idx].astype(np.float64)
        pos = y > 0
        p_o = np.where(pos, R[:, 0], R[:, 1])
        p_y = np.where(pos, R[:, 1], R[:, 0]) + 1.0
        with np.errstate(divide="ignore", invalid="ignore"):
            ywtx = np.where(p_o <= 0.5, np.log1p(-p_o) - np.log(p_o), np.log(p_y) - np.log1p(-p_y))
        bad = np.where(p_o <= 0.5, p_o <= 0.0, p_y < PY_FLOOR) | ~np.isfinite(ywtx)
        if bad.any():
            mg = np.asarray(prob.project((W[1] - W[0])[:, None], idx[bad]))[:, 0]
            ywtx[bad] = y[bad] * mg
            LAST["fallbacks"] += int(bad.sum())
        q = sq[idx]
        a = beta * q
        bb = ywtx + np.where(first, a_init * q, 0.0)          # (Q alpha)_i; the alpha_init that w lacks
        al, cal = alpha[idx], calpha[idx]
        sign = np.where(0.5 * a * (cal - al) + bb < 0.0, -1.0, 1.0)
        aold = np.where(sign < 0, cal, al)
        z = np.where(C - aold < 0.5 * C, 0.1 * aold, aold)
        z = np.maximum(z, ZFLOOR)
        gp = a * (z - aold) + sign * bb + np.log(z / (C - z))
        moved = np.zeros(m, dtype=bool)
        for _ in range(MAX_INNER + 1):
            act = np.abs(gp) >= INNER_EPS
            if not act.any():
                break
            moved |= act
            gpp = a + C / (C - z) / z
            tmp = z - gp / gpp
            z = np.where(act, np.maximum(np.where(tmp <= 0.0, XI * z, tmp), ZFLOOR), z)
            gp = a * (z - aold) + sign * bb + np.log(z / (C - z))
            LAST["newton"] += int(act.sum())
        newa = np.where(sign > 0, z, C - z)
        coef = np.where(moved, sign * (z - aold) * y, 0.0) + np.where(first, a_init * y, 0.0)
        alpha[idx] = np.where(moved, newa, al)
        calpha[idx] = np.where(moved, C - newa, cal)
        visited[idx] = True
        W += prob.backproject(np.stack([-0.5 * coef, 0.5 * coef], axis=1), idx)
        rec.after_update(W)
        LAST["iters"] += 1
    return W
