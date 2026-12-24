"""Engine of the lineage merge_simple (second round, development), version 2: `_msi_one.py` with ONE addition, the
shape "blocks" of V (see `shape`); with the shapes "full" and "diag" the code path is that of `_msi_one.py`
(checked: same iterates). It is not a method file (no SPEC). One loop, three recurrences, each with the few switches
its ablation ladder needs.

    g_t      = Gbar + lam W_t + (u_t / n) (1/|B_t|) sum_{i in B_t} (r_i(W_t) - R_i) x_i^T        visit-weighted table
    m_t      = beta1 m_{t-1} + (1 - beta1) g_t                                                   first moment
    V_k      = beta2 V_{k-1} + (1 - beta2) S_k                                                   second moment
    W_{t+1}  = W_t - lr (V_hat_k + lam I)^(-p) m_hat_t                                           the step

The pieces, and whose they are:

  estimator  "visit" (the estimator shared by the lineages design_adam_sparse, engine `_tas.py`, and
             design_adam_curv, engine `_curv.py`, option rrw): a table R of the n residuals r_i = p_i - e_{y_i}
             that starts at ZERO (no initial pass), with its mean Gbar = R^T X / n; the batches B_t are the
             consecutive blocks of a fresh permutation per pass; u_t is the number of rows not yet visited in the
             running pass before the batch (the batch is a uniform sample of those rows, so u_t/n is the weight of
             its correction: SAGA's estimator at the first batch of a pass, SAG's at the last). After the batch:
             R_i <- r_i(W_t), Gbar updated.
             "minibatch": the minibatch gradient of F on the common independent batches (plain Adam).
  second     what S is. "curv": the second moment of the per-sample gradient WITH THE LABEL DRAWN FROM THE MODEL,
             E_{c ~ p_i}[(p_i - e_c)(p_i - e_c)^T] (x) x_i x_i^T = (diag(p_i) - p_i p_i^T) (x) x_i x_i^T (the Fisher
             matrix of the sample; for softmax regression it is the Hessian of its loss: lineage design_adam_curv).
             "grad2": the entrywise square of g_t (Adam).
  shape      the shape in which V holds S. "full": the D x D matrix, D = (K-1) d, in an orthonormal basis Q of the
             gauge subspace (softmax does not see W + 1 v^T). "blocks": its K class-diagonal blocks, each d x d
             (block k = sum_i w_i p_ik (1 - p_ik) x_i x_i^T; the features of one class are coupled, the classes
             are not; the choice of the lineage design_adam_matrix, engine `_amat.py`). "diag": its diagonal,
             K x d. The three are nested: V keeps the Hessian on blocks of coordinates of size D, d or 1.
             "auto": the largest block that fits: "full" when the data are dense and D <= full_max, else
             "blocks" when the data are dense and d <= full_max, else "diag".
             blocks: sampled, fed and floored as the full shape, on s = min(n, max(rows, rows_mult d)) rows; in
                   the edge form the Gram matrix of the pair (a, c) is added to the blocks a and c (lineage
                   cheapcurv); the step of class k is (V_hat_k + lam I)^(-p) m_hat_k, then the gauge projection.
             full: S_k is SAMPLED: s = min(n, max(rows, rows_mult D)) draws from q_i = 1/(2n) + a_i/(2 sum a),
                   a_i = (kappa_i + law_lip mean(kappa)) |x_i|^2, kappa_i = 1 - |p_i|^2 at the table point of row i
                   (trace of the curvature of the row), weights 1/(s n q_i); the residuals of the drawn rows are
                   computed at the current iterate (one gradient per distinct row, charged) and written in the table
                   as well. The class factor is built in the EDGE FORM of the lineage cheapcurv (proved identity:
                   diag(p) - p p^T = sum_{a<c} p_a p_c (e_a - e_c)(e_a - e_c)^T), each row keeping at most `pairs`
                   pairs in expectation by thresholded sampling (unbiased, positive weights), so that a feed costs
                   at most pairs * s / n matrix passes (prob.weighted_gram on the rows that kept the pair; nothing
                   is charged by hand). At update 0 every p_i is 1/K: S_0 = (I/K) (x) Sigma_s exactly, one Gram
                   matrix on rows0_mult * s rows. V is fed at updates 0, first, 2 first, 4 first, ... (the distance
                   is multiplied by `growth` until it reaches `cap` passes, or cost_mult times the matrix passes
                   of one feed if that is more: cost-aware clock of the lineage merge_free) and does not move in
                   between; beta2 is per feed.
             diag: S_t is EXACT and free: the diagonal of the curvature at the table points,
                   (1/n) sum_i p_ik (1 - p_ik) x_ij^2 (a row not yet written counts at W_0: p = 1/K), kept up to
                   date with every row written by a squared back-projection of the rows already loaded (no charge
                   in the harness, its time is counted); V is fed at every update.
  floor      full shape: the diagonal of V_hat is raised to `floor` times that same exact table diagonal (in the
             basis Q) before each factorization: it covers the coordinates that the sampled rows do not see.
  expo       p of the step (V_hat + lam I)^(-p) m_hat (lam I: the exact curvature of the ridge term). 1/2 is Adam's.
  beta1, beta2, bias, eps, schedule ("const" lr | "inv" lr/(1 + t b/n), the schedule of adam.py), gauge.
  clip       None, or a radius: the step is shortened to that root-mean-square change of the logits (full shape).
  imp        share of the batch replaced by importance REFRESHES (0: none): round(imp b) rows drawn from
             imp_law * a_i/sum(a) + (1 - imp_law)/n (law recomputed every n/(20 b) updates) have their table
             entries recomputed at W_t before the estimator is
             formed (charged); the permutation part of the batch then has b - round(imp b) rows. "psi": the share
             psi/2 of the lineage design_adam_curv, psi = 1 - (mean |x|^2)^2 / mean |x|^4.

Added by the lineage thinned (every switch off = `_msi_two.py`: checked, same iterates); note v3_thinned.md:
  thin, thin_*  the order of the rounds after the first. thin = 0: a permutation of all rows. thin > 0: row i has a visit
             rate pi_i, from a_i = kappa_i |x_i|^2 at the table point (thin_src "table"; "oracle": a test only) and
             thin_law: "log" pi_i = 1/(1 + max(0, log(mean a/(thin a_i)))/thin_floor); "lin" max(thin_floor, thin a_i/
             mean a); "mix", "one": visit rates above 1 (refuted). thin_draw "credit": visited when the running sum of
             pi_i passes an integer (age at most ceil(1/pi_i)); "poisson": independently. thin_w "none": the correction
             of a visited row is not divided by pi_i; "ht": divided. u_t counts the rows of the round not yet visited.
  gate       matrix shapes: the gate of the lineage accel (`_acc_ms_gate.py`): g_t at Y_t = W_t - beta1 S_{t-1}, and
             m_{t-1} <- 0 when <g_t, S_{t-1}> < 0; no bias correction after the first reset.
  expo "psi" 1 - psi/2 in the matrix shapes (lineage design_adam_curv), 1/2 in the diagonal shape.
  lr_max     matrix shapes: lr is cut to this value (1: never longer than a Newton step when the exponent is 1).
  halve      matrix shapes: c > 0: at the end of a round, nu = <G, P(V) G> with G = Gbar + lam W (read off the table,
             no charge); if nu > c x (smallest nu so far) and nu > half the nu of the round before, lr <- lr/2.
  rows_frac, rows_lo   curvature rows: min(rows_mult D, max(rows_lo D, n/rows_frac)).
  block_max  largest d of the shape "blocks" (None: full_max).
  Tested and not kept: curv_src "table", rescale, shrink, match, floor0, vis_pow, vis_mult, thin_a "res", thin_lip.

Plain minibatch Adam is the setting PLAIN_ADAM below (checked against adam/bench/methods/adam.py: same iterates).

Random streams: batches from core.batches (the common stream of the harness); curvature rows, pairs and importance
refreshes from np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1]). Deterministic given the seed.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

DEFAULTS = {
    "estimator": "visit", "second": "curv", "shape": "auto", "full_max": 512, "block_max": None, "expo": 0.5,
    "beta1": 0.9, "beta2": 0.5, "bias": True, "eps": 0.0, "schedule": "const", "gauge": True,
    "rows": 1024, "rows_mult": 8.0, "rows0_mult": 4.0, "pairs": 2, "law_lip": 1.0,
    "first": 8, "growth": 2.0, "cap": 0.5, "cost_mult": 0.0, "floor": 0.5, "clip": None, "imp": 0.0,
    "imp_law": 0.9,
    "thin": 0.0, "thin_pow": 1.0, "thin_floor": 0.1, "thin_w": "ht", "thin_draw": "poisson", "thin_src": "table",
    "thin_from": 1, "gate": False, "halve": 0.0, "shrink": 0.0, "match": False, "floor0": False, "vis_pow": 1.0, "vis_mult": 1.0, "thin_a": "kap", "thin_lip": 0.0, "lr_max": None, "rescale": None, "curv_src": "fresh", "rows_frac": None, "rows_lo": 2.0, "row_share": 0.5, "thin_law": "lin", "thin_cap": 1.0,
}
PLAIN_ADAM = {"estimator": "minibatch", "second": "grad2", "shape": "diag", "expo": 0.5, "beta1": 0.9,
              "beta2": 0.999, "bias": True, "eps": 1e-8, "schedule": "inv", "gauge": False}
ORACLE = {}                                            # dataset -> weights a_i at the solution (test only)
LAST = {}                                              # diagnostics of the last run of this process


def options(fixed, cfg):
    """DEFAULTS, overridden by the method's fixed options, overridden by the cfg keys starting with "_"."""
    o = dict(DEFAULTS)
    for k, v in fixed.items():
        if k not in DEFAULTS:
            raise KeyError(f"_th_three: unknown option {k!r}")
        o[k] = v
    for k, v in cfg.items():
        if k.startswith("_"):
            if k[1:] not in DEFAULTS:
                raise KeyError(f"_th_three: unknown override {k!r}")
            o[k[1:]] = v
    if o["estimator"] not in ("visit", "minibatch") or o["second"] not in ("curv", "grad2"):
        raise KeyError("_th_three: estimator or second not known")
    if o["shape"] not in ("auto", "full", "blocks", "diag") or o["schedule"] not in ("const", "inv"):
        raise KeyError("_th_three: shape or schedule not known")
    if o["second"] == "grad2" and o["shape"] != "diag":
        raise KeyError("_th_three: second 'grad2' is the diagonal second moment of Adam (shape 'diag')")
    if o["second"] == "curv" and o["estimator"] != "visit":
        raise KeyError("_th_three: second 'curv' reads the table (estimator 'visit')")
    return o


def edge_matrix(prob, rows, P, w, pairs, rng, Q):
    """One sampled term S = sum_i w_i [Q^T (diag(p_i) - p_i p_i^T) Q] (x) x_i x_i^T, D x D with D = (K-1) d, built in
    the edge form (lineage cheapcurv, `_cc_curv.curvature_term`): diag(p) - p p^T = sum_{a<c} p_a p_c (e_a - e_c)
    (e_a - e_c)^T. With u = w_i p_ia p_ic and theta_i = (sum of the u of the row)/pairs, the pair (a, c) of row i is
    kept with probability min(1, u/theta_i) and enters with the weight max(u, theta_i) (unbiased; every weight is
    positive, so S stays positive semi-definite). One prob.weighted_gram per pair on the rows that kept it:
    (number of kept items)/n matrix passes, charged by the harness. K = 2 has one pair, kept exactly."""
    K, d = P.shape[1], prob.d
    ia, ic = np.triu_indices(K, 1)
    U = (P[:, ia] * P[:, ic]) * w[:, None]
    if 0 < pairs < len(ia):
        theta = U.sum(axis=1) / float(pairs)
        keep = rng.random(U.shape) * theta[:, None] < U
        U = np.maximum(U, theta[:, None])
    else:
        keep = U > 0
    T = np.zeros((K - 1, K - 1, d, d))
    for l in range(len(ia)):
        sel = np.flatnonzero(keep[:, l])
        if len(sel):
            G = prob.weighted_gram(rows[sel], U[sel, l])           # len(sel)/n matrix passes, charged
            q = Q[ia[l]] - Q[ic[l]]                                # Q^T (e_a - e_c)
            T += np.multiply.outer(np.outer(q, q), G)
    return np.ascontiguousarray(T.transpose(0, 2, 1, 3)).reshape((K - 1) * d, (K - 1) * d)


def edge_blocks(prob, rows, P, w, pairs, rng):
    """The K class-diagonal blocks of the same sampled term, (K, d, d): block k = sum_i w_i p_ik (1 - p_ik) x_i x_i^T
    = sum over the pairs that contain k of their Gram matrices (p_k (1 - p_k) = sum_{c != k} p_k p_c). Same
    thresholded sampling of the pairs and same charge as `edge_matrix`."""
    K, d = P.shape[1], prob.d
    ia, ic = np.triu_indices(K, 1)
    U = (P[:, ia] * P[:, ic]) * w[:, None]
    if 0 < pairs < len(ia):
        theta = U.sum(axis=1) / float(pairs)
        keep = rng.random(U.shape) * theta[:, None] < U
        U = np.maximum(U, theta[:, None])
    else:
        keep = U > 0
    T = np.zeros((K, d, d))
    for l in range(len(ia)):
        sel = np.flatnonzero(keep[:, l])
        if len(sel):
            G = prob.weighted_gram(rows[sel], U[sel, l])           # len(sel)/n matrix passes, charged
            T[ia[l]] += G
            T[ic[l]] += G
    return T


def run_msi(prob, cfg, seed, rec, opts):
    """One run with the fixed options `opts` and the tuned value cfg["lr"]. Returns the final iterate."""
    o = options(opts, cfg)
    n, K, d, lam, b = prob.n, prob.K, prob.d, prob.lam, prob.b
    lr = float(cfg["lr"])
    b1, b2, eps, bias, p = float(o["beta1"]), float(o["beta2"]), float(o["eps"]), bool(o["bias"]), o["expo"]
    table, curv = o["estimator"] == "visit", o["second"] == "curv"
    shape = o["shape"]
    if shape == "auto":
        if not prob.sparse and (K - 1) * d <= int(o["full_max"]):
            shape = "full"
        elif not prob.sparse and d <= int(o["block_max"] or o["full_max"]):
            shape = "blocks"
        else:
            shape = "diag"
    full, mat = shape == "full", shape in ("full", "blocks")
    if mat and o["lr_max"]:                            # matrix shapes: never longer than lr_max (1: the Newton step
        lr = min(lr, float(o["lr_max"]))               # when the exponent is 1)
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
    period = max(1, round(n / b))
    imp = o["imp"]
    if imp == "psi":                                   # share psi/2, psi = 1 - (mean |x|^2)^2 / mean |x|^4 in [0, 1):
        r2 = prob.feature_stats()[0]                   # the dispersion of the squared row norms (design_adam_curv)
        m1, m2 = float(r2.mean()), float((r2 * r2).mean())
        imp = 0.5 * (1.0 - m1 * m1 / m2) if m2 > 0 else 0.0
    b_imp = int(round(float(imp) * b)) if table else 0
    if p == "psi":                                     # exponent 1 - psi/2 (lineage design_adam_curv)
        r2 = prob.feature_stats()[0]
        p = 1.0 - 0.5 * (1.0 - float(r2.mean()) ** 2 / float((r2 * r2).mean())) if mat else 0.5
    p = float(p)
    thin = float(o["thin"]) if table else 0.0
    share = []                                         # |S|/n of each round, for the diagnostics
    stream = core.batches(prob, seed, b - b_imp, "iid") if not table else None

    W, m = np.zeros((K, d)), np.zeros((K, d))
    mem = 2 * K * d
    R = Gbar = Cd = Dg = kap = rows2 = None
    if table:
        R, Gbar = np.zeros((n, K)), np.zeros((K, d))               # the empty table: no pass
        written = np.zeros(n, dtype=bool)
        mem += n * K + K * d
    if curv:
        # exact diagonal of the curvature at the table points (a row not yet written counts at W_0, p = 1/K), in the
        # class basis (diag shape) or in the gauge basis Q (full shape); kept up to date with every row written
        rows2, colrms = prob.feature_stats()                       # |x_i|^2, column rms (no charge; time counted)
        Q = core.gauge_basis(K)
        kap = np.full(n, 1.0 - 1.0 / K)                            # kappa_i = 1 - |p_i|^2 at the table point
        if full:
            Cd, Dg = np.full((n, K - 1), 1.0 / K), np.tile(colrms ** 2 / K, (K - 1, 1))
        else:
            c0 = (K - 1.0) / (K * K)
            Cd, Dg = np.full((n, K), c0), np.tile(colrms ** 2 * c0, (K, 1))
        mem += Cd.size + Dg.size + 2 * n

    def write_rows(rows, cur):
        """Rows `rows` enter the table with the residuals `cur` (computed at the current iterate): table mean,
        kappa and the exact curvature diagonal follow. Returns the back-projected correction (new - old)^T X."""
        dl = prob.backproject(cur - R[rows], rows)
        Gbar[...] += dl / n
        R[rows] = cur
        written[rows] = True
        if curv:
            Pr = prob.probabilities(cur, rows)                     # no charge
            if full:
                PQ = Pr @ Q
                cn = Pr @ (Q * Q) - PQ * PQ
            else:
                cn = Pr * (1.0 - Pr)
            Dg[...] += prob.backproject(cn - Cd[rows], rows, squared=True) / n
            Cd[rows] = cn
            kap[rows] = np.maximum(1.0 - np.einsum("ij,ij->i", Pr, Pr), 0.0)
        return dl

    V = op = Sigma = v = None
    s_rows, kfeed = 0, 0
    if mat:
        D = (K - 1) * d if full else d                             # side of the matrices that the rows estimate
        V = np.zeros((D, D)) if full else np.zeros((K, d, d))
        per = float(o["rows_mult"]) * D                            # rows of one feed: rows_mult per dimension, but no
        if o["rows_frac"]:                                         # more than n/rows_frac unless that is below rows_lo
            per = min(per, max(float(o["rows_lo"]) * D, n / float(o["rows_frac"])))         # per dimension
        s_rows = int(min(n, max(int(o["rows"]), round(per))))
        pairs_eff = min(int(o["pairs"]), K * (K - 1) // 2) if int(o["pairs"]) > 0 else K * (K - 1) // 2
        cost = pairs_eff * s_rows / n                              # matrix passes of one feed (upper bound)
        first, growth = max(1, int(o["first"])), float(o["growth"])
        cap = max(1, int(round(max(float(o["cap"]), float(o["cost_mult"]) * cost) * period)))
        next_feed, gap_feed = 0, first
        mem += 2 * V.size + d * d
    else:
        v = np.zeros((K, d))
        mem += K * d
    rec.note_memory(mem)
    diag = {"shape": shape, "rows": s_rows, "feeds": 0, "clipped": 0, "b_imp": b_imp}

    def law(share):
        a = (kap + float(o["law_lip"]) * kap.mean()) * rows2
        sa = float(a.sum())
        return np.full(n, 1.0 / n) if not sa > 0 else (1.0 - share) / n + a * (share / sa)

    draw = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[0])     # the permutations of core.batches
    rng_t = np.random.default_rng(np.random.SeedSequence(seed).spawn(3)[2])    # the thinning
    credit = None

    def new_round(k):
        """The rows of round k in their order of visit and the probabilities pi (None: all rows)."""
        nonlocal credit
        perm = draw.permutation(n)
        if not thin or k < int(o["thin_from"]):
            return perm, None, None
        a = ORACLE[prob.name] if o["thin_src"] == "oracle" else (
            (0.5 * (kap + np.einsum("ij,ij->i", R, R)) if o["thin_a"] == "res" else kap)       # "res": 1 - p_{i, y_i}
            + float(o["thin_lip"]) * kap.mean()) * rows2
        a = a / a.mean()
        if o["thin_law"] != "one":
            a = a ** float(o["thin_pow"])
        fl = float(o["thin_floor"])
        if o["thin_law"] == "lin":                     # max(floor, theta a / mean a)
            pi = np.maximum(fl, thin * a)
        elif o["thin_law"] == "mix":                   # floor + (1 - floor) a / mean a (mean 1)
            pi = fl + (1.0 - fl) * a
        elif o["thin_law"] == "one":                   # below the mean: age 1 + log(mean a / a) / L; above: a / mean a
            pi = np.where(a > 1.0, np.maximum(a, 1.0) ** float(o["thin_pow"]) * thin,
                          1.0 / (1.0 + np.maximum(0.0, -np.log(np.maximum(a, 1e-300))) / fl))
        else:                                          # "log": age 1 + log(mean a / (theta a)) / L, L = thin_floor
            pi = 1.0 / (1.0 + np.maximum(0.0, -np.log(np.maximum(thin * a, 1e-300))) / fl)
        pi = np.minimum(float(o["thin_cap"]), pi)
        if o["thin_draw"] == "poisson":
            keep = rng_t.random(n) < pi
        else:                                          # "credit": visited each time the running sum of pi passes
            if credit is None:                         # an integer (random phase): age at most ceil(1/floor)
                credit = rng_t.random(n)
            credit += pi
            mult = np.floor(credit).astype(np.int64)
            credit -= mult
            if float(o["thin_cap"]) > 1.0:             # several visits per round, spread over the round; the first
                rows = np.repeat(np.arange(n), mult)   # one carries the visit weight, the others are refreshes
                start = np.repeat(np.cumsum(mult) - mult, mult)
                j = np.arange(len(rows)) - start
                key = (j + rng_t.random(len(rows))) / mult[rows]
                so = np.argsort(key, kind="stable")
                return rows[so], pi, (pi[rows] <= 1.0 if o["thin_law"] == "one" else j == 0)[so]
            keep = mult >= 1
        return perm[keep[perm]], pi, None

    gate = bool(o["gate"]) and mat                     # the gate of the lineage accel (acc_ms_gate): matrix shapes
    last, unb = None, bias                             # the last step; bias correction until the first reset
    ngate, numin, nulast, nhalve = 0, math.inf, 0.0, 0
    order, pi, fst, nround = None, None, None, 0
    t, pos = 0, 0                                      # pos: rows of the running permutation already visited
    Cimp = None
    while not rec.stop and rec.room(b):
        # ---- second moment, full shape: fed on the clock, from sampled rows
        if mat and t >= next_feed:
            qlaw = law(float(o["row_share"]))
            C = np.cumsum(qlaw)
            s_now = s_rows if t else int(min(n, round(float(o["rows0_mult"]) * s_rows)))
            draws = np.minimum(np.searchsorted(C, rng.random(s_now) * C[-1], side="right"), n - 1)
            rows, cnt = np.unique(draws, return_counts=True)
            wts = cnt / (s_now * n * qlaw[rows])
            S = None
            if t == 0:                                 # W_0 = 0: p_i = 1/K, S_0 = (I/K) (x) Sigma_s, one Gram matrix
                Sigma = prob.weighted_gram(rows, wts)
                if full:
                    S = np.zeros((K - 1, d, K - 1, d))
                    for a in range(K - 1):
                        S[a, :, a, :] = Sigma / K
                    S = S.reshape(D, D)
                else:                                  # p_k (1 - p_k) = (K - 1)/K^2 for every class
                    S = np.tile(Sigma * ((K - 1.0) / (K * K)), (K, 1, 1))
            elif o["curv_src"] == "table":             # probabilities at the table points: no gradient (a row not yet
                Pr = prob.probabilities(R[rows], rows)              # written counts at W_0: p = 1/K)
                Pr[~written[rows]] = 1.0 / K
                S = (edge_matrix(prob, rows, Pr, wts, int(o["pairs"]), rng, Q) if full
                     else edge_blocks(prob, rows, Pr, wts, int(o["pairs"]), rng))
            elif rec.room(len(rows) + b):              # residuals at the current iterate: len(rows) gradients
                cur = prob.residuals(W, rows)
                write_rows(rows, cur)                  # the rows computed are written in the table as well
                if full:
                    S = edge_matrix(prob, rows, prob.probabilities(cur, rows), wts, int(o["pairs"]), rng, Q)
                else:
                    S = edge_blocks(prob, rows, prob.probabilities(cur, rows), wts, int(o["pairs"]), rng)
            if S is not None:
                V *= b2
                V += (1.0 - b2) * S
                kfeed += 1
                Dg0 = Dg.copy()                        # the table diagonal at this feed (rescaling between feeds)
                Vd = V * (1.0 / (1.0 - b2 ** kfeed) if (bias and b2 > 0) else 1.0)
                al = o["shrink"]
                if al == "auto":
                    al = D / (D + 3.0 * s_rows)
                for Vk, dk in ([(Vd, Dg.ravel())] if full else [(Vd[k], Dg[k]) for k in range(K)]):
                    if o["match"]:                     # the diagonal of V_hat is set to the exact table diagonal
                        q = np.sqrt((dk + lam) / (Vk.diagonal() + lam))
                        q = np.clip(q, 0.5, 4.0)
                        Vk *= q[:, None]
                        Vk *= q
                    if al > 0:                         # shrinkage towards the exact table diagonal
                        Vk *= 1.0 - al
                        Vk[np.diag_indices_from(Vk)] += al * dk
                if full:
                    if (t or o["floor0"]) and float(o["floor"]) > 0:
                        di = np.diag_indices_from(Vd)
                        Vd[di] = np.maximum(Vd[di], float(o["floor"]) * Dg.ravel())
                    h, E = np.linalg.eigh(Vd)
                    op = (E * (np.maximum(h, 0.0) + lam) ** -p) @ E.T
                else:
                    op = np.empty_like(Vd)
                    di = np.diag_indices(d)
                    for k in range(K):
                        if (t or o["floor0"]) and float(o["floor"]) > 0:
                            Vd[k][di] = np.maximum(Vd[k][di], float(o["floor"]) * Dg[k])
                        h, E = np.linalg.eigh(Vd[k])
                        op[k] = (E * (np.maximum(h, 0.0) + lam) ** -p) @ E.T
            diag["feeds"] += 1
            next_feed = t + gap_feed if t else first
            if t:
                gap_feed = min(cap, max(gap_feed + 1, int(round(gap_feed * growth))))
        Y = W if last is None else W - b1 * last       # look-ahead (gate only): the point where g_t is evaluated
        # ---- importance refreshes of the table (none when imp = 0)
        if b_imp:
            if t % max(1, round(n / (20 * b))) == 0:
                Cimp = np.cumsum(law(float(o["imp_law"])))
            ri = np.unique(np.minimum(np.searchsorted(Cimp, rng.random(b_imp) * Cimp[-1], side="right"), n - 1))
            write_rows(ri, prob.residuals(Y, ri))
        # ---- the batch and g_t
        if table:
            if order is None or pos >= len(order):
                order, pi, fst = new_round(nround)
                nround += 1
                pos = 0
                share.append(len(order) / n)
                if o["halve"] and mat and nround > 1:  # round-end test: nu = <G, P(V) G>, G = Gbar + lam W (no data)
                    G = Gbar + lam * W
                    if full:
                        Gq = (Q.T @ G).ravel()
                        nu = float(Gq @ (op @ Gq))
                    else:
                        nu = float(np.vdot(G, np.einsum("kij,kj->ki", op, G)))
                    if not nu <= float(o["halve"]) * numin and not nu <= 0.5 * nulast:
                        lr *= 0.5
                        nhalve += 1
                    numin, nulast = min(numin, nu), nu
            idx = order[pos:pos + b - b_imp]
        else:
            idx = next(stream)
        nb = len(idx)
        cur = prob.residuals(Y, idx)                   # one gradient per row, charged
        if table:
            u = len(order) - pos                       # rows of the round not yet visited
            g = Gbar + lam * Y                         # table mean BEFORE the batch is written
            if fst is not None:
                f1 = fst[pos:pos + nb]
                # a row may come twice in a batch: only its first copy in the batch is written
                uq, at = np.unique(idx, return_index=True)
                w1, b1n = f1[at], int(np.count_nonzero(f1[at]))
                dl = cur[at] - R[uq]
                u1 = int(np.count_nonzero(fst[pos:]))
                dl *= np.where(w1, u1 / max(b1n, 1), 1.0)[:, None] / n
                g += prob.backproject(dl, uq)
                write_rows(uq, cur[at])
            elif pi is None or o["thin_w"] == "none":
                wv = u / n
                if (o["vis_pow"] != 1.0 or o["vis_mult"] != 1.0) and nround > 1:
                    wv = max(float(o["vis_mult"]) * (u / len(order)) ** float(o["vis_pow"]) * (len(order) / n), nb / n)
                g += write_rows(idx, cur) * (wv / nb)
            else:
                dl = (cur - R[idx]) / pi[idx][:, None]
                g += prob.backproject(dl, idx) * (u / n / nb)
                write_rows(idx, cur)
            pos += nb
        else:
            g = prob.backproject(cur, idx) / nb + lam * W
        # ---- first moment
        eta = lr / (1.0 + t / (n / b)) if o["schedule"] == "inv" else lr
        t += 1
        if last is not None and float(np.vdot(g, last)) < 0.0:       # the last displacement went uphill
            m[...] = 0.0
            unb = False
            ngate += 1
        m *= b1
        m += (1 - b1) * g
        mh = m / (1 - b1 ** t) if (unb and b1 > 0) else m
        # ---- second moment (diag shape: fed at every update) and the step
        if mat:
            c = 1.0                                    # V follows the table diagonal between two feeds: the congruence
            if o["rescale"] == "diag":                 # V -> C^(1/2) V C^(1/2), C = Dg_now/Dg_at_the_feed
                c = np.clip((Dg + lam) / (Dg0 + lam), 1e-3, 1.0) ** (-0.5 * p)
            elif o["rescale"] == "trace":
                c = min(1.0, float(Dg.mean() + lam) / float(Dg0.mean() + lam)) ** (-0.5 * p)
            if full:
                Mr = c * (Q.T @ mh)
                N = Q @ (c * (op @ Mr.ravel()).reshape(Mr.shape))
            else:
                N = core.gauge(c * np.einsum("kij,kj->ki", op, c * mh))
            if o["clip"] is not None:
                ln = math.sqrt(max(float(np.vdot(N @ Sigma, N)), 0.0))
                if eta * ln > float(o["clip"]):
                    eta = float(o["clip"]) / ln
                    diag["clipped"] += 1
            if gate:
                last = eta * N
            W -= eta * N
        else:
            v *= b2
            if curv:
                v += (1 - b2) * Dg
            else:
                v += (1 - b2) * g * g                  # the arithmetic of adam.py
            vh = v / (1 - b2 ** t) if (bias and b2 > 0) else v
            if curv:
                vh = vh + lam
            den = np.sqrt(vh) if p == 0.5 else vh ** p
            S = eta * mh / (den + eps)
            if o["gauge"]:
                core.gauge(S)
            W -= S
        if table and t % (period * core.REMEAN_PASSES) == 0:
            Gbar[...] = prob.full_backproject(R) / n   # drift control, as core.saga_run (not charged)
        rec.after_update(W)
    diag["resets"], diag["halvings"] = ngate, nhalve
    diag["updates"], diag["rounds"], diag["share"] = t, nround, share
    LAST.clear()
    LAST.update(diag)
    return W
