"""Engine of bp_dcd_lr: the dual coordinate descent method of LIBLINEAR for L2-regularized logistic regression
(binary problems), lineage base_published.

SOURCE (read on the rendered pages of the authors' PDF, www.csie.ntu.edu.tw/~cjlin/papers/maxent_dual.pdf):
Yu, Huang, Lin, "Dual coordinate descent methods for logistic regression and maximum entropy models", Machine
Learning 85 (2011) 41-75. Primal (1) and dual (2)-(3), page 2 (Q_ij = y_i y_j x_i^T x_j, 0 <= alpha_i <= C);
sub-problem (18), page 7 (c1 = alpha_i, c2 = C - alpha_i, a = Q_ii, b = (Q alpha)_i); w(alpha) = sum y_i alpha_i x_i,
(22)-(24), page 8; the modified Newton method without line search, Algorithm 3 and (30), page 11; the
reformulation on the distance to the nearer bound, (31)-(34), page 12, Algorithm 4, page 13; the overall procedure,
Algorithm 5 and the initial point (36), page 14; the settings of the experiments, page 21 (random permutation of
the indices at every outer iteration, xi = 0.1, initial alpha by (36) with eps1 = 1e-3 and eps2 = 1e-8, inner
stopping |g_t'(Z_t)| <= eps' with eps' = 1e-2 at first and reduced gradually to 1e-8). The schedule of eps' and
the remaining details are those of the public implementation, function solve_l2r_lr_dual of linear.cpp of
LIBLINEAR (github.com/cjlin1/liblinear, master branch, read as text, never executed): initial alpha_i =
min(1e-3 C, 1e-8); choice of g_1 or g_2 by the sign of 0.5 a (alpha'_i - alpha_i) + b (the test (34)); start of the
inner Newton at z = alpha_old, multiplied by 0.1 when C - z < C/2 (the start (35)); at most 100 inner Newton
steps; eps' divided by 10 after every outer iteration that made at most l/10 inner Newton steps, floor
min(1e-8, eps).

THE PROBLEM OF THE BENCHMARK AS LIBLINEAR'S PROBLEM (derived). For K = 2 the softmax loss of W = (W_0, W_1)
depends on w = W_1 - W_0 only, and the regularizer is smallest on the gauge W_0 = -W_1, where
||W||_F^2 = ||w||^2/2. With W = (-w/2, w/2) the benchmark objective is
    F(W) = (1/n) sum_i log(1 + exp(-y_i w^T x_i)) + (lam/4) ||w||^2,    y_i = +1 for class 1, -1 for class 0,
and (2/lam) F = C sum_i log(1 + exp(-y_i w^T x_i)) + (1/2) ||w||^2 with C = 2/(lam n): LIBLINEAR's primal (1)
(C = 2 on the main track, lam = 1/n; C = 200 on the ill track). The iterate W = (-w/2, w/2) is kept exactly
antisymmetric (both rows receive the same update with opposite signs).

THE ONLY DEVIATION: THE INITIAL POINT. The harness starts at W_0 = 0, LIBLINEAR at w = sum_i y_i alpha_i x_i with
alpha_i = min(1e-3 C, 1e-8), which would cost one pass to build. Here a row that has not been visited yet holds
alpha_i = 0 in w; at its first visit its sub-problem is solved exactly as LIBLINEAR's would be with alpha_i =
alpha_init (b corrected by alpha_init Q_ii, the term w lacks) and w then receives the whole new alpha_i y_i x_i. After
the first outer iteration every alpha_i is in (0, C) and w = w(alpha) exactly. The difference with LIBLINEAR is
1e-8 y_j x_j per unvisited row during the first epoch, and one pass not spent (the deviation favours the baseline).

CHARGES (counted primitives only). Per coordinate step: prob.residuals on the row (one component gradient), from
which the margin y_i w^T x_i = log(p_{y_i}/p_{other}) is read (the residual of the other class is its probability
exactly; when p_{y_i} < 1e-6 or p_{other} = 0 that ratio has lost digits and the margin is read instead by
prob.project of the row on w, charged 1/(2K) of a gradient more, counted in LAST["fallbacks"]); the update of w by
prob.backproject on the same row (the second half of the same gradient, no charge). Q_ii = ||x_i||^2 from
prob.feature_stats (no charge, its seconds count). One outer iteration (epoch) is therefore one pass. No matrix
pass. Memory: alpha and C - alpha, Q_ii, the labels read at the first visit (4 n floats).

BATCH SIZE. The method is sequential, one coordinate at a time, as published (LIBLINEAR has no minibatch form of this
solver). The benchmark cell's b is not used. The count (passes) does not depend on it; the seconds of a Python loop
over single rows are not comparable with those of the minibatch methods, nor with LIBLINEAR's compiled code.

Binary problems only (K = 2): for K > 2 the run makes no update and records the start (the method "cannot run"), as
the maximum-entropy solver of the same paper (Section 4, Algorithms 6 and 7) is not implemented here.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402,F401

XI = 0.1                 # "xi" of Algorithm 4 (page 21; eta = 0.1 in linear.cpp)
MAX_INNER = 100          # inner Newton steps per sub-problem (linear.cpp)
INNEREPS0 = 1e-2         # eps' at the start (page 21, linear.cpp)
INNEREPS_MIN = 1e-8      # floor of eps' (page 21; min(1e-8, eps) in linear.cpp, eps = 0.1 by default)
EPS1, EPS2 = 1e-3, 1e-8  # initial alpha_i = min(eps1 C, eps2), (36) page 14 and page 21
PY_FLOOR = 1e-6          # below this probability of the label the margin is read by prob.project (see docstring)
ZFLOOR = 1e-300          # floating-point guard (not in linear.cpp): z kept above 1e-300 (else log(0) and 1/0)

LAST = {}                # diagnostics of the last run (read by scripts, not by the harness)


def dcd_loop(prob, rec, seed):
    n, K, d = prob.n, prob.K, prob.d
    W = np.zeros((K, d))
    LAST.clear()
    LAST.update({"declined": False, "epochs": 0, "newton": 0, "fallbacks": 0, "innereps": []})
    if K != 2:
        LAST["declined"] = True
        rec.note_memory(0)
        return W
    C = 2.0 / (prob.lam * n)
    sq = np.asarray(prob.feature_stats()[0], dtype=np.float64)      # Q_ii = ||x_i||^2
    a_init = min(EPS1 * C, EPS2)
    alpha = np.full(n, a_init)                                      # alpha_i
    calpha = np.full(n, C - a_init)                                 # C - alpha_i
    visited = np.zeros(n, dtype=bool)
    ylab = np.zeros(n, dtype=np.int8)                               # +1 / -1, read at the first visit
    rec.note_memory(4 * n)
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
    idx1 = np.zeros(1, dtype=np.int64)
    rb = np.zeros((1, 2))
    innereps = INNEREPS0
    log, log1p = math.log, math.log1p
    while not rec.stop:
        perm = rng.permutation(n)
        newton_iter = 0
        for i in perm:
            if rec.stop or not rec.room(1.0 + 1.0 / (2.0 * K)):
                break
            i = int(i)
            idx1[0] = i
            R = prob.residuals(W, idx1)
            first = not visited[i]
            if first:
                P = prob.probabilities(R, idx1)
                ylab[i] = 1 if (P[0, 1] - R[0, 1]) > 0.5 else -1     # onehot of the label (no feature access)
            y = int(ylab[i])
            if y > 0:
                p_o, r_y = float(R[0, 0]), float(R[0, 1])
            else:
                p_o, r_y = float(R[0, 1]), float(R[0, 0])
            ywtx = None
            if p_o <= 0.5:
                if p_o > 0.0:
                    ywtx = log1p(-p_o) - log(p_o)
            else:
                p_y = r_y + 1.0
                if p_y >= PY_FLOOR:
                    ywtx = log(p_y) - log1p(-p_y)
            if ywtx is None:                                        # digits lost in the ratio: read the margin
                m = float(prob.project((W[1] - W[0])[:, None], idx1)[0, 0])
                ywtx = y * m
                LAST["fallbacks"] += 1
            a = float(sq[i])
            b = ywtx + (a_init * a if first else 0.0)              # b = (Q alpha)_i = y_i w(alpha)^T x_i
            # Algorithm 4 / linear.cpp: minimize g_1 (distance to 0) or g_2 (distance to C)
            if 0.5 * a * (calpha[i] - alpha[i]) + b < 0.0:
                sign = -1
                alpha_old = float(calpha[i])
            else:
                sign = 1
                alpha_old = float(alpha[i])
            z = alpha_old
            if C - z < 0.5 * C:
                z = 0.1 * z
            z = max(z, ZFLOOR)
            gp = a * (z - alpha_old) + sign * b + log(z / (C - z))
            inner = 0
            while inner <= MAX_INNER:
                if abs(gp) < innereps:
                    break
                gpp = a + C / (C - z) / z
                tmpz = z - gp / gpp
                if tmpz <= 0.0:
                    z *= XI
                else:
                    z = tmpz
                z = max(z, ZFLOOR)
                gp = a * (z - alpha_old) + sign * b + log(z / (C - z))
                newton_iter += 1
                inner += 1
            coef = 0.0
            if inner > 0:
                if sign > 0:
                    alpha[i], calpha[i] = z, C - z
                else:
                    calpha[i], alpha[i] = z, C - z
                coef = sign * (z - alpha_old) * y
            if first:
                coef += a_init * y                                  # the alpha_init that w did not hold yet
                visited[i] = True
            if coef != 0.0:
                rb[0, 0], rb[0, 1] = -0.5 * coef, 0.5 * coef
                W += prob.backproject(rb, idx1)                    # w += coef x_i, kept as W = (-w/2, w/2)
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
