"""Engine of bp_dcd_me: the two-level dual coordinate descent method for maximum entropy (multinomial logistic
regression) of Yu, Huang and Lin (2011), lineage base_published. Runs on every K (binary problems included).

SOURCE (rendered pages of the authors' PDF, www.csie.ntu.edu.tw/~cjlin/papers/maxent_dual.pdf): Yu, Huang, Lin,
"Dual coordinate descent methods for logistic regression and maximum entropy models", Machine Learning 85 (2011)
41-75. Primal (5), page 3; dual (38)-(40), page 15 (min (1/(2 sigma^2)) w(alpha)^T w(alpha) + sum alpha_iy log
alpha_iy, sum_y alpha_iy = P(x_i), alpha_iy >= 0, w(alpha) = sigma^2 (f~ - sum alpha_iy f(x_i, y))); sub-problem (42)-(43)
and the two-variable problem (44), page 16; Algorithm 6 (maximal violating pair, coefficients (47), gradient update),
page 17; property (48) and gradient (49), page 18; Algorithm 7 and the update (50), pages 18-19; the initial point
(51), page 19, with eps = 1e-10 (page 24); the one-variable problems are solved by Algorithm 4, page 13, with
xi = 0.1 and the start (35) (xi_0 = 0.1, as in LIBLINEAR's linear.cpp), and the inner tolerance eps' of page 21
(1e-2 at first, reduced to 1e-8; schedule of linear.cpp: divided by 10 after an epoch with at most n/10 inner Newton
steps, as in _bp_dcd.py).

THE BENCHMARK AS AN ME PROBLEM (derived). Features f(x, y) = e_y (x) x (one block of d features per class), so that
w^T f(x_i, y) = (W x_i)_y, f(x, y)^T f(x, y') = 0 for y != y' (property (48)) and K^i_yy = ||x_i||^2; every row is
its own context with P(x_i) = 1/n and P(x_i, y) = 1/n for the label, 0 otherwise; sigma^2 = 1/lam. Then (5) is
exactly the benchmark objective F(W) = (1/n) sum_i [logsumexp(W x_i) - (W x_i)_{y_i}] + (lam/2) ||W||_F^2, and
W(alpha)_y = (1/lam) sum_i (P(x_i, y) - alpha_iy) x_i. At W = 0 the dual point is alpha_i = onehot(y_i)/n.

DETAILS NOT GIVEN BY THE PAPER (my choices, fixed before any run): Algorithm 6 prints "if max_y G_y = min_y G_y,
break"; in floating point the loop stops when max G - min G <= eps' (the same eps' as Algorithm 4) or after
MAX_PAIRS = 100 pair updates. The paper does not give a schedule for its ME experiments; the one of the LR solver
(page 21 and linear.cpp) is used.

THE ONLY DEVIATION: THE INITIAL POINT (as in _bp_dcd.py). The harness starts at W_0 = 0; the point (51) would make
W(alpha) = (eps/(lam n)) sum_i (...) x_i, one pass to build. A row not visited yet holds alpha_i = onehot/n (its
contribution to W is zero); at its first visit alpha_i is set to (51) (alpha_{i y_i} = (1 - eps)/n, the others
eps/(n (K - 1))), the logits are corrected by the term W lacks (v_y -= sigma^2 ||x_i||^2 (alpha_iy - onehot_y/n)),
the sub-problem is solved as Algorithm 7 would solve it, and W receives the whole change from onehot/n. After the
first epoch W = W(alpha) exactly.

CHARGES. Per row: prob.residuals (one component gradient); the logits up to a constant are log p_y (the residual of a
class other than the label is its probability exactly; the label's probability is R + 1); when the label's
probability is below 1e-6 or some probability is 0 the logits are read by prob.project of the row on W^T, charged
K/(2K) = 1/2 gradient more (LAST["fallbacks"]); the update (50) by prob.backproject on the same row (no charge).
||x_i||^2 from prob.feature_stats (no charge). One epoch = one pass; no matrix pass. Memory: alpha (n K), ||x_i||^2,
the labels (n K + 2 n floats).

BATCH SIZE: sequential, one row (one block of K dual variables) per update, as published; b is not used.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402,F401

XI = 0.1                 # xi of Algorithm 4 (page 21)
XI0 = 0.1                # xi_0 of the start (35) (page 11 requires 0 < xi_0 <= 0.5; 0.1 in linear.cpp)
MAX_INNER = 100          # Newton steps of Algorithm 4 per one-variable problem (linear.cpp)
MAX_PAIRS = 100          # pair updates of Algorithm 6 per row (not in the paper)
INNEREPS0, INNEREPS_MIN = 1e-2, 1e-8
EPS_INIT = 1e-10         # eps of (51) in the ME experiments (page 24)
PY_FLOOR = 1e-6
ZFLOOR = 1e-300           # floating-point guard: a variable of Algorithm 4 is kept above 1e-300 (else log(0), 1/0)

LAST = {}


def alg4(a, b, c1, c2, eps):
    """Algorithm 4 (page 13) for min (c1+z)log(c1+z) + (c2-z)log(c2-z) + a z^2/2 + b z on [-c1, c2].
    Returns (Z1, Z2, Newton steps) with Z1 = c1 + z*, Z2 = c2 - z*."""
    s = c1 + c2
    log = math.log
    t1 = 0.5 * a * (c2 - c1) + b >= 0.0         # z_m >= -b/a: t = 1 (test (34))
    if t1:
        ct, bt = c1, b
    else:                                        # t = 2
        ct, bt = c2, -b
    Z = XI0 * ct if ct >= 0.5 * s else ct        # start (35)
    Z = max(Z, ZFLOOR)
    gp = log(Z / (s - Z)) + a * (Z - ct) + bt
    k = 0
    while k <= MAX_INNER:
        if abs(gp) < eps:
            break
        gpp = a + s / Z / (s - Z)
        dz = -gp / gpp
        Z = XI * Z if Z + dz <= 0.0 else Z + dz
        Z = max(Z, ZFLOOR)
        gp = log(Z / (s - Z)) + a * (Z - ct) + bt
        k += 1
    if t1:
        return Z, s - Z, k
    return s - Z, Z, k


def me_loop(prob, rec, seed):
    n, K, d, lam = prob.n, prob.K, prob.d, prob.lam
    W = np.zeros((K, d))
    LAST.clear()
    LAST.update({"epochs": 0, "newton": 0, "pairs": 0, "fallbacks": 0, "innereps": []})
    sig2 = 1.0 / lam
    pt = 1.0 / n
    sq = np.asarray(prob.feature_stats()[0], dtype=np.float64)
    alpha = np.zeros((n, K))
    visited = np.zeros(n, dtype=bool)
    lab = np.zeros(n, dtype=np.int64)
    rec.note_memory(n * K + 2 * n)
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
    idx1 = np.zeros(1, dtype=np.int64)
    innereps = INNEREPS0
    log = math.log
    e_other = EPS_INIT * pt / (K - 1)
    while not rec.stop:
        perm = rng.permutation(n)
        newton_iter = 0
        for i in perm:
            if rec.stop or not rec.room(1.5):
                break
            i = int(i)
            idx1[0] = i
            R = prob.residuals(W, idx1)
            first = not visited[i]
            if first:
                P = prob.probabilities(R, idx1)
                lab[i] = int(np.argmax(P[0] - R[0]))
                alpha[i, lab[i]] = pt                   # the dual point of W_0 = 0 for this row
            y = lab[i]
            p = R[0].copy()
            p[y] += 1.0
            if p[y] < PY_FLOOR or np.any(p <= 0.0):
                v = np.asarray(prob.project(W.T, idx1))[0].astype(np.float64)   # exact logits, 1/2 gradient
                LAST["fallbacks"] += 1
            else:
                v = np.log(p)                           # logits up to a constant
            xx = float(sq[i])
            a_old = alpha[i].copy()                     # alpha_i that W holds
            if first:                                   # (51), and the term W lacks
                a_init = np.full(K, e_other)
                a_init[y] = (1.0 - EPS_INIT) * pt
                v = v - sig2 * xx * (a_init - a_old)
                ai = a_init
            else:
                ai = a_old
            # Algorithm 6
            zh = ai.copy()
            G = np.log(zh) + 1.0 - v
            for _ in range(MAX_PAIRS):
                y1 = int(np.argmax(G))
                y2 = int(np.argmin(G))
                if G[y1] - G[y2] <= innereps:
                    break
                a = sig2 * (xx + xx)
                b = sig2 * ((zh[y1] - ai[y1]) * xx - (zh[y2] - ai[y2]) * xx) - v[y1] + v[y2]
                Z1, Z2, k = alg4(a, b, float(zh[y1]), float(zh[y2]), innereps)
                newton_iter += k
                LAST["pairs"] += 1
                zh[y1], zh[y2] = Z1, Z2
                G[y1] = log(Z1) + 1.0 + sig2 * xx * (Z1 - ai[y1]) - v[y1]
                G[y2] = log(Z2) + 1.0 + sig2 * xx * (Z2 - ai[y2]) - v[y2]
            delta = zh - a_old
            visited[i] = True
            if np.any(delta != 0.0):
                alpha[i] = zh
                W += prob.backproject((-sig2 * delta)[None, :], idx1)        # (50)
                rec.after_update(W)
        else:
            LAST["epochs"] += 1
            LAST["newton"] += newton_iter
            LAST["innereps"].append(innereps)
            if newton_iter <= n // 10:
                innereps = max(INNEREPS_MIN, 0.1 * innereps)
            continue
        break
    return W
