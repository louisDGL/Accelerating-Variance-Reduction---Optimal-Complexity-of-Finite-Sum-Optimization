"""Engine _zm_one.py of the lineage zoo_momentum (round 2): the engine _ms_one_v2.py of the lineage merge_strict
(the engine of ms_adam_one_v2, submission 1223-230800_merge_strict_ms_adam_one_v2), copied unchanged, with switches
that change the MOMENT LAWS only (search "ZM:"). With every ZM switch at its default the code path is that of
_ms_one_v2.py (checked numerically: same iterates to the last bit; note paper/adam/notes/v2_zoo_momentum.md).

ZM switches:
  xg         float c >= 0, matrix shapes: the first moment is fed with the extrapolated estimator
             g_t + c (g_t - g_{t-1}) instead of g_t (NAdam's look-ahead with constant mu = c written inside Adam's
             recurrence; round 1 of the lineage, file _zm_mf3.py). 0 = off.
  xg_diag    the same in the diagonal shape. 0 = off.
  second_diag  adds the value "fisher_c": the table statistic of "fisher" CENTRED, the per-sample variance
             (1/n_seen) sum_seen G_i o G_i - ((1/n_seen) sum_seen G_i)^2, G_i the gradient of row i at its table
             point (without lam), clipped at 0 (AdaBelief's centring applied to the table statistic; round 1 of the
             lineage, file _zm_tv.py, value "fisher_c"). No charge (the table mean is kept anyway).
  v_law      matrix shapes, the law of beta2 per feed of V (per refresh, not per update).
             "ema" (default): beta2 constant (the option beta2).
             "kalman": beta2_k = 1 - k_k, k_k the steady-state gain of a scalar Kalman filter that tracks a quantity
                 moving by a relative amount delta_k per feed, observed with a relative noise variance r_k:
                 k^2 / (1 - k) = q/r, i.e. k = (sqrt(q^2 + 4 q r) - q) / (2 r), q = delta_k^2; floored at 1/(j+1),
                 j the number of feeds already made (V can average at most all of them). delta_k: the relative
                 change of the curvature mass on the curvature rows of the feed since the last feed,
                 sum_s w_s |x_s|^2 |kappa_s - kappa_s^ref| / sum_s w_s |x_s|^2 kappa_s^ref, kappa = 1 - |p|^2 at
                 the current iterate (computed for the feed anyway) and kappa^ref the table's kappa saved at the
                 last feed (no charge). r_k = D / s_eff: D the side of the matrix the rows estimate ((K-1) d or d),
                 s_eff = (sum w)^2 / sum w^2 the effective number of curvature rows of the feed (the relative
                 operator-norm error of a sample second moment of dimension D from s_eff rows is about
                 sqrt(D / s_eff): a heuristic). No tuned constant. Bias correction 1/(1 - prod_k beta2_k).
             "uniform": beta2_k = max(beta2, 1 - 1/(j+1)) (the running mean of all feeds once j >= 2).
  beta2_tail unused (kept for the format of the options).

--- docstring of _ms_one_v2.py ---
Engine of the merged strict candidates of the lineage merge_strict (`ms_adam_one*`): ONE Adam-type method for
dense and sparse data, whose second moment is a second moment of the per-sample gradient and whose SHAPE (matrix or
diagonal) is set by a rule on (d, b, density). It is not a method file (no SPEC). Development code (protocol,
Amendments 4, 5 and 6).

Origin. This file is the engine `_cc_curv.py` (of the lineage cheapcurv: the engine `_curv.py` of the designer design_adam_curv with the edge form of the curvature feed), copied unchanged, to which the lineage merge_strict added
(search "MS:"; the patches are in adam/dev2/merge_strict/make_engine.py):
  shape "rule"   the matrix shapes ("auto") when the data are dense and d <= dmax_mult * b, the diagonal otherwise;
  diag_src       where the diagonal shape reads its statistic: "batch" (as _curv.py) or "table": the exact diagonal
                 of the statistic over all the rows of the table seen so far, kept up to date by the squared
                 back-projection of each batch (no charge: "the second half of the same gradients"), the device of
                 the engine `_tas.py` of the designer design_adam_sparse (its second "curv" / "fisher");
  second_diag    the statistic of the diagonal shape when it differs from `second`: None, "curv" (model-label second
                 moment p o (1 - p), plus lam) or "fisher" (observed-label second moment r o r of the table, no lam:
                 the statistic of adam_visit);
  exponent_diag, beta2_diag, eps_rel, imp_share_diag, burn_mult_diag   the constants of the diagonal shape when
                 they differ (None: the same as the matrix shapes); eps_rel: eps_t = eps_rel * (mean of the positive
                 entries of V_hat) ** p, the relative epsilon of adam_visit (cfg["eps_rel"] wins over the option);
                 imp_share_diag = 0: the batches of the diagonal shape are the plain permutation with the visit
                 weight (the estimator of adam_visit).
With every added switch at its default the code path is that of the base engine.

--- docstring of the base engine ---
Engine of the lineage `cheapcurv` (second round): the engine `_curv.py` of the lineage design_adam_curv (Adam
whose second moment is fed by curvature) with a cheaper curvature feed. It is not a method file (no SPEC).
Development code (protocol, Amendments 4 to 6). Everything below the next paragraph is the docstring of `_curv.py`,
whose code is unchanged when the four new switches keep their default values (checked numerically: same iterates).

NEW SWITCHES OF THIS FILE (the cost of the second moment; all charges are those of prob.weighted_gram and
prob.residuals, nothing is charged by hand):

  pairs      0: the sampled term S is built as in `_curv.py` (shape "full": K (K-1)/2 weighted Gram matrices on all
             the curvature rows; shape "blocks": K of them). m > 0: the EDGE FORM. For one row,
                 diag(p) - p p^T = sum over the pairs of classes a < c of p_a p_c (e_a - e_c)(e_a - e_c)^T
             (exact: a weighted graph Laplacian on the classes; proved in two lines, see `edge_terms`), so the
             curvature of the row is a sum of K (K-1)/2 positive terms of total weight (1 - |p|^2)/2. For every
             curvature row at most m pairs are kept in expectation: the pair (a, c) of row i is kept with
             probability pi = min(1, u/theta_i), u = p_ia p_ic, theta_i = (sum of the u of the row)/m, and enters
             with the weight u/pi = max(u, theta_i) (thresholded sampling: unbiased, every kept weight is positive,
             so the sampled term stays positive semi-definite and keeps the gauge null space; a pair that carries
             more than 1/m of the row is always kept, with its exact weight). The Gram matrix of the pair (a, c) is
             computed on the rows that kept it only: the charge of a refresh is (number of kept (row, pair)
             items)/n matrix passes, at most m s/n in expectation instead of K (K-1)/2 * s/n. K = 2 has one pair:
             the edge form is then the form of `_curv.py`.
  shape      new value "blocks": V is K matrices of size d x d, block k the exponential average of
             sum_i w_i p_ik (1 - p_ik) x_i x_i^T (the class-diagonal blocks of the curvature; the choice of the
             lineage design_adam_matrix, engine `_amat.py`, option cls "blocks"). The step of row k is
             (blk_mult * V_hat_k + lam I)^(-p) m_hat_k, then the gauge projection; blk_mult = 2 because
             diag(p) - p p^T <= 2 diag(p_k (1 - p_k)) (the bound of `_amat.py`). In the edge form the Gram matrix of
             the pair (a, c) is added to the blocks a and c.
  big_shape  what shape "auto" gives when (K-1) d > full_max: "kron" (`_curv.py`) or "blocks".
  rows_dim   how many curvature rows s a refresh draws. "matrix" (`_curv.py`): s = max(rows, rows_mult * D), D the
             side of the matrix estimated ((K-1) d for "full", d otherwise). "feature": s = max(rows, rows_mult * d)
             for every shape. "rank": s = max(rows, rows_mult * D / r), r the rank that one row brings to the matrix,
             min(K-1, pairs) in the edge form ("full"), K-1 with pairs = 0; for "blocks" in the edge form a row
             feeds 2 pairs of the K blocks and s = max(rows, rows_mult * d * max(1, K/(2 pairs))).
  lazy_tol   0: every scheduled refresh is made (`_curv.py`). tol > 0: a scheduled refresh is SKIPPED (no gradient,
             no Gram matrix, V keeps its value) when the stored probabilities have not moved since the last refresh
             made: drift = sum_i |x_i|^2 |kappa_i - kappa_i^ref| / sum_i |x_i|^2 kappa_i^ref < tol, kappa_i = 1 -
             |p_i|^2 at the table point of row i (kept up to date by the table at no charge), kappa^ref its copy
             at the last refresh made. Needs a table. When refreshes are skipped until the end, V is frozen from
             that point: the description of a method that uses it must say so (protocol A5.1 b).

The functions `edge_terms` and `curvature_term` below are the curvature module on its own: they build one sampled
term S from rows, probabilities and weights, and can be imported by another engine.

--- docstring of `_curv.py` ---
Engine of the second-round candidate `adam_curv` and of its ablation ladder: Adam whose second moment is fed by
curvature. It is not a method file (no SPEC). Development code (protocol, Amendments 4 and 5): nothing here is a
published algorithm as a whole.

The three recurrences of Adam (Kingma and Ba, arXiv:1412.6980, Algorithm 1) are kept, each with switches:

    m_t = beta1 m_{t-1} + (1 - beta1) g_t                 first moment (bias correction 1/(1 - beta1^t) if "bias")
    V_k = beta2 V_{k-1} + (1 - beta2) S_k                 second moment (bias correction 1/(1 - beta2^k))
    W_{t+1} = W_t - eta_t c_t (V_hat + delta I)^(-p) m_hat_t                    the step

Switches (a dict `opts`, fixed per method file; cfg keys starting with "_" override them for ablations):

  estimator  what g_t is.
             "minibatch": the minibatch gradient of F (plain Adam).
             "saga":      the SAGA table estimator of core.saga_run (table filled at W_0: one pass charged).
             "lazy":      the table of residuals starts empty (R = 0, table mean 0): no initial pass. First a
                          burn-in of min(burn, n/(burn_div b)) plain minibatch steps on independent batches, with the
                          step min(burn_lr, burn_mult lr), not written in the table (rows written far from the
                          solution bias the table mean until they are visited again); then the table estimator.
                          Needs a permutation (order "rr" or "strat"), which completes the table in one pass.
  order      "iid" or "rr": the streams core.batches(prob, seed, b, .) of the harness. "strat": b_perm rows of the
             permutation stream plus b_imp independent draws from p_i = (1 - law_floor) a_i/sum(a) + law_floor/n,
             a_i = (kappa_i + law_lip mean(kappa)) |x_i|^2, kappa_i = 1 - |p_i|^2 at the table point of row i (a row
             not yet written counts at W_0); every draw j is weighted by 1/(n Q_j), Q_j = (b_perm/b) 1[j unvisited
             in this pass]/u + (b_imp/b) p_j, the density of the mixture actually sampled (u = number of unvisited
             rows). b_imp = round(b imp_share psi), psi = 1 - (mean |x|^2)^2 / mean |x|^4 (0 for rows of equal
             norm: then the order is the plain permutation). law_metric "sigma" replaces |x_i|^2 by an estimate of
             x_i^T (Sigma + K lam)^-1 x_i from law_rank Gaussian directions (prob.project, charged); tried, not kept.
  rrw        under a permutation without importance draws the batch is a uniform sample of the rows NOT YET visited
             in the pass, so the unbiased weight of its table correction is the unvisited fraction u/n:
             g_t = table mean + lam W + (u/n) (1/|B|) sum_B (new - old).
  second     what S is.
             "grad2": the entrywise square of g_t, fed at every update (Adam).
             "curv":  the second moment of the per-sample gradient with the label drawn from the model's own
                      probabilities, E_{c ~ p_i}[(p_i - e_c)(p_i - e_c)^T] (x) x_i x_i^T = (diag(p_i) - p_i p_i^T)
                      (x) x_i x_i^T: the Fisher matrix of the sample, which for softmax regression is the Hessian
                      of its loss.
  shape      the shape of V.
             "diag":  K x d array. With "grad2": Adam. With "curv": the diagonal of the model-label second moment
                      of the current batch, sum_i p_ik (1 - p_ik) x_ij^2 / |B| + lam, read from the residuals of
                      the batch with prob.backproject(squared=True): no extra charge, fed at every update.
             "full":  the (K-1) d x (K-1) d matrix in an orthonormal basis Q of the gauge subspace (softmax is
                      invariant to W + 1 v^T), blocks sum_i w_i [Q^T (diag(p_i) - p_i p_i^T) Q]_{ac} x_i x_i^T:
                      K (K-1)/2 calls of prob.weighted_gram on the curvature rows (each charged rows/n matrix
                      passes, the charge of sketchysaga_ssn).
             "kron":  V = A (x) B, A = sum_i w_i Q^T (diag(p_i) - p_i p_i^T) Q (free: from the residuals),
                      B = sum_i w_i kappa_i x_i x_i^T / sum_i w_i kappa_i (ONE weighted Gram matrix per refresh);
                      the two factors are averaged separately. Exact for K = 2.
             "auto":  "full" if (K-1) d <= full_max, else "kron".
  exponent   p of the step (V_hat + lam I)^(-p) m_hat: 1/2 (Adam), 1 (curvature: a Newton-type step), any number, or
             "psi": p = 1 - psi/2 with psi = 1 - (mean |x|^2)^2 / mean |x|^4 of the row norms (the statistic of
             order "strat"): 1 for rows of equal norm, Adam's 1/2 when the squared norms are fully dispersed. Reason:
             a row that carries a direction almost alone has, in the metric V^(-2p), a per-sample curvature of
             order n for p = 1 and of order sqrt(n) for p = 1/2, and the step that a table estimator with uniform
             batches tolerates shrinks by that factor, while the conditioning left in the metric is 1 for p = 1
             and the square root of the condition number for p = 1/2.
  beta1, beta2, bias, eps   Adam's constants (eps is added to the root, shape "diag" only). For the matrix shapes
             beta2 is per refresh of V, not per update.
  damp       matrix shapes: the step uses V_hat + damp * V_0 + lam I, V_0 the curvature at W_0 (damp_kind "sigma";
             times mean(kappa)/(1 - 1/K) if damp_rel), or V_hat + damp Diag(V_hat) + lam I (damp_kind "diag"). lam I
             is the exact curvature of the ridge term, which the data blocks do not contain. cfg["damp"], when
             present, is the tuned value. damp = 0: no damping.
  rows, rows_mult, rows0_mult, refresh_first, refresh_growth, refresh_cap    matrix shapes: V is fed at update 0
             and then at updates refresh_first, 2 refresh_first, the distance to the next refresh being multiplied
             by refresh_growth each time (8, 16, 32, 64, ...: the curvature moves fast at the start and settles)
             and capped at refresh_cap passes; each refresh uses s = min(n, max(rows, rows_mult * D)) draws, D = (K-1) d ("full") or d
             ("kron"), and rows0_mult * s draws at update 0.
  curv_rows  where the curvature rows and their probabilities come from. At update 0 (W_0 = 0): p_i = 1/K exactly,
             no residual is needed, one Gram matrix (charged). Afterwards "fresh": draws from q_i = 1/(2n) +
             a_i/(2 sum a) (a_i as above), weights 1/(s n q_i), residuals computed at the CURRENT iterate
             (prob.residuals: one gradient per distinct row, charged) and written in the table as well; "table":
             the same draws with the probabilities read from the table (stale, free); "recent": the last rows
             visited by the batches.
  diag_floor matrix shapes with a table: the diagonal of V_hat is not allowed below diag_floor times the exact
             diagonal of the curvature at the table points, which is kept up to date with every row written
             (prob.backproject(squared=True) of rows already loaded: no charge). It covers the coordinates that
             the sampled rows do not see.
  schedule   eta_t: "const" lr | "geom" lr q^(t b/n) | "inv" lr/(1 + t b/n) (the schedule of adam.py).
  clip       None, or the radius rho_0: the step eta_t N, N = (V_hat + damping + lam I)^-p m_hat, is shortened to
             the length rho_t = rho_0 clip_q^(passes) when longer. clip_norm "sigma": length = sqrt(trace(N Sigma
             N^T)), Sigma = X_s^T X_s/s of update 0, the root mean square over the rows of the change of the logits;
             otherwise the length in the metric of V. Matrix shapes only.
  gauge      project the step on the gauge subspace (shape "diag"; the matrix shapes live in it).

Plain minibatch Adam is: estimator "minibatch", order "iid", second "grad2", shape "diag", exponent 0.5,
beta1 0.9, beta2 0.999, bias True, eps 1e-8, schedule "inv", clip None, gauge False (constant ADAM below).

Random streams: batches from core.batches (the common stream of the harness); curvature rows from
np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1]).
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

DEFAULTS = {
    "estimator": "lazy", "order": "rr", "second": "curv", "shape": "auto", "exponent": 1.0,
    "beta1": 0.9, "beta2": 0.5, "bias": True, "eps": 0.0, "damp": 0.0,
    "rows": 1024, "rows_mult": 8.0, "refresh_first": 8, "refresh_growth": 2.0, "refresh_cap": 4.0,
    "full_max": 1024,
    "schedule": "const",
    "clip": None, "clip_q": 1.0, "gauge": True,
    "rrw": True, "clip_norm": "sigma", "curv_rows": "fresh", "burn": 32, "burn_div": 4, "burn_lr": 1.0,
    "law_floor": 0.1, "diag_floor": 0.5, "damp_kind": "sigma", "rows0_mult": 4.0, "law_lip": 1.0,
    "imp_share": 0.5, "burn_mult": 3.0, "damp_rel": False,
    "law_metric": "euclid", "law_rank": 8, "law_rank_rule": False,
    # MS: switches added by the lineage merge_strict (defaults = the behaviour of the base engine)
    "dmax_mult": 4.0, "diag_src": "batch", "second_diag": None, "exponent_diag": None, "beta2_diag": None,
    "eps_rel": None, "imp_share_diag": None, "burn_mult_diag": None,
    "pairs": 0, "big_shape": "kron", "rows_dim": "matrix", "lazy_tol": 0.0, "blk_mult": 2.0,
    # ZM: switches of the lineage zoo_momentum (defaults = the behaviour of _ms_one_v2.py)
    "xg": 0.0, "xg_diag": 0.0, "v_law": "ema", "beta2_tail": 0.5,
}
ADAM = {"estimator": "minibatch", "order": "iid", "second": "grad2", "shape": "diag", "exponent": 0.5,
        "beta1": 0.9, "beta2": 0.999, "bias": True, "eps": 1e-8, "schedule": "inv", "clip": None, "gauge": False}
LAST = {}                         # diagnostics of the last run of this process
DEBUG = int(os.environ.get("MS_DEBUG", "0"))   # print a line every DEBUG updates (diagnosis only)


def options(fixed, cfg):
    """DEFAULTS, overridden by the method's fixed options, overridden by the cfg keys starting with "_"."""
    o = dict(DEFAULTS)
    for k, v in fixed.items():
        if k not in DEFAULTS:
            raise KeyError(f"_cc_curv: unknown option {k!r}")
        o[k] = v
    for k, v in cfg.items():
        if k.startswith("_"):
            if k[1:] not in DEFAULTS:
                raise KeyError(f"_curv: unknown override {k!r}")
            o[k[1:]] = v
    if o["estimator"] not in ("minibatch", "saga", "lazy") or o["order"] not in ("iid", "rr", "strat"):
        raise KeyError("_curv: estimator or order not known")
    if o["second"] not in ("grad2", "curv") or o["shape"] not in ("diag", "full", "kron", "auto", "blocks", "rule"):
        raise KeyError("_curv: second or shape not known")
    if o["second"] == "grad2" and o["shape"] != "diag":
        raise KeyError("_curv: second 'grad2' is the diagonal second moment of Adam (shape 'diag')")
    if o["estimator"] == "lazy" and o["order"] == "iid":
        raise KeyError("_curv: estimator 'lazy' needs a permutation ('rr' or 'strat'): it completes the table")
    if o["order"] == "strat" and o["estimator"] == "minibatch":
        raise KeyError("_curv: order 'strat' reads its law from the table")
    if o["schedule"] not in ("const", "geom", "inv"):
        raise KeyError("_curv: schedule not known")
    if o["v_law"] not in ("ema", "kalman", "uniform"):
        raise KeyError("_zm_one: v_law not known")
    if o["diag_src"] not in ("batch", "table") or o["second_diag"] not in (None, "curv", "fisher", "fisher_c"):
        raise KeyError("_ms_one_v2: diag_src or second_diag not known")
    if o["big_shape"] not in ("kron", "blocks") or o["rows_dim"] not in ("matrix", "feature", "rank"):
        raise KeyError("_cc_curv: big_shape or rows_dim not known")
    if float(o["lazy_tol"]) > 0 and o["estimator"] == "minibatch":
        raise KeyError("_cc_curv: lazy_tol reads the table")
    return o


# ---------------------------------------------------------------------------------------------------------------
# The curvature module (usable on its own). One sampled term of the second moment,
#     S = sum_i w_i (diag(p_i) - p_i p_i^T) (x) x_i x_i^T        (softmax regression: Fisher matrix = Hessian),
# from rows idx, their probabilities P (len(idx) x K, rows of the simplex) and weights w (they sum to one, exactly
# or in expectation). The only access to the data is prob.weighted_gram (len(rows)/n matrix passes per call).
# ---------------------------------------------------------------------------------------------------------------
def edge_terms(P, w, pairs, rng):
    """The edge form of the class factor. Identity (proved): for p in the simplex,
        diag(p) - p p^T = sum_{a < c} p_a p_c (e_a - e_c)(e_a - e_c)^T,
    since the right side has the entry -p_a p_c off the diagonal and sum_{c != a} p_a p_c = p_a (1 - p_a) on it.
    Returns (ia, ic, keep, Wt): the L = K (K-1)/2 pairs (ia[l], ic[l]), the boolean array keep (len(P) x L) of the
    (row, pair) items kept and their weights Wt (to be read where keep is True). pairs <= 0 or pairs >= L: every
    item of positive weight, exact weights w_i p_ia p_ic. Otherwise thresholded sampling with at most `pairs` items
    per row in expectation: item kept with probability min(1, u/theta_i), theta_i = (row sum of u)/pairs, weight
    max(u, theta_i): unbiased (E[weight * kept] = u) and every weight is positive."""
    K = P.shape[1]
    ia, ic = np.triu_indices(K, 1)
    U = (P[:, ia] * P[:, ic]) * np.asarray(w)[:, None]
    if pairs <= 0 or pairs >= len(ia):
        return ia, ic, U > 0, U
    theta = U.sum(axis=1) / float(pairs)
    draw = rng.random(U.shape)
    keep = (draw * theta[:, None] < U)                 # probability min(1, u/theta); never for u = 0
    return ia, ic, keep, np.maximum(U, theta[:, None])


def curvature_term(prob, idx, P, w, shape="full", pairs=0, rng=None, Q=None):
    """One sampled term S (see above) and the number of (row, Gram) items charged.
    shape "full":   ((K-1) d square) in the orthonormal gauge basis Q = core.gauge_basis(K); entry [(a, j), (c, l)].
    shape "blocks": (K, d, d), block k = sum_i w_i p_ik (1 - p_ik) x_i x_i^T (class-diagonal blocks, class basis).
    shape "kron":   the pair (A, B) of `_curv.py`: A = sum_i w_i Q^T (diag(p_i) - p_i p_i^T) Q, B = sum_i w_i
                    kappa_i x_i x_i^T / sum_i w_i kappa_i (one Gram matrix).
    pairs = 0: all the pairs on all the rows (K (K-1)/2 Gram matrices for "full", K for "blocks"). pairs = m > 0:
    the edge form of `edge_terms`, at most m items per row in expectation (rng: a numpy Generator)."""
    idx, w = np.asarray(idx), np.asarray(w, dtype=float)
    K, d = P.shape[1], prob.d
    K1 = K - 1
    if Q is None:
        Q = core.gauge_basis(K)
    items = 0
    if shape == "kron":
        PQ = P @ Q
        Ar = (Q.T * (w @ P)) @ Q - (PQ * w[:, None]).T @ PQ
        wk = w * np.maximum(1.0 - np.einsum("ij,ij->i", P, P), 0.0)
        kbar = float(wk.sum())
        Bm = prob.weighted_gram(idx, wk)
        if kbar > 0:
            Bm /= kbar
        return (Ar, Bm), len(idx)
    if pairs <= 0 and shape == "full":                 # the form of `_curv.py`: K (K-1)/2 Gram matrices in the basis Q
        PQ = P @ Q
        S = np.empty((K1, d, K1, d))
        for a in range(K1):
            for c in range(a, K1):
                wa = w * ((P * (Q[:, a] * Q[:, c])).sum(axis=1) - PQ[:, a] * PQ[:, c])
                Bm = prob.weighted_gram(idx, wa)
                items += len(idx)
                S[a, :, c, :] = Bm
                if c != a:
                    S[c, :, a, :] = Bm
        return S.reshape(K1 * d, K1 * d), items
    if pairs <= 0 and shape == "blocks":               # K Gram matrices
        S = np.empty((K, d, d))
        for k in range(K):
            S[k] = prob.weighted_gram(idx, w * P[:, k] * (1.0 - P[:, k]))
            items += len(idx)
        return S, items
    ia, ic, keep, Wt = edge_terms(P, w, pairs, rng)
    T = np.zeros((K1, K1, d, d)) if shape == "full" else np.zeros((K, d, d))
    for l in range(len(ia)):
        sel = np.flatnonzero(keep[:, l])
        if not len(sel):
            continue
        G = prob.weighted_gram(idx[sel], Wt[sel, l])   # len(sel)/n matrix passes, charged
        items += len(sel)
        if shape == "full":
            q = Q[ia[l]] - Q[ic[l]]                    # Q^T (e_a - e_c)
            T += np.multiply.outer(np.outer(q, q), G)
        else:
            T[ia[l]] += G
            T[ic[l]] += G
    if shape == "full":
        return np.ascontiguousarray(T.transpose(0, 2, 1, 3)).reshape(K1 * d, K1 * d), items
    return T, items


class MatrixMoment:
    """V in the gauge basis Q (K x (K-1)): shape "full" ((K-1) d square) or "kron" (A (x) B); or shape "blocks":
    K matrices d x d in the class basis."""

    def __init__(self, prob, shape, beta2, bias, exponent, damp, damp_kind="sigma", pairs=0, rng=None, blk_mult=2.0):
        self.pairs, self.rng, self.blk_mult, self.items = int(pairs), rng, float(blk_mult), 0
        self.prob, self.shape, self.beta2, self.bias = prob, shape, float(beta2), bool(bias)
        self.p, self.damp, self.damp_kind = float(exponent), float(damp), damp_kind
        self.V0 = None                                 # the term of update 0 (curvature at W_0)
        self.K1, self.d = prob.K - 1, prob.d
        self.Q = core.gauge_basis(prob.K)
        self.k = 0
        if shape == "full":
            D = self.K1 * self.d
            self.V = np.zeros((D, D))
            self.op = None
        elif shape == "blocks":
            self.Vb = np.zeros((prob.K, self.d, self.d))
            self.ops = None
        else:
            self.A, self.B = np.zeros((self.K1, self.K1)), np.zeros((self.d, self.d))
        self.delta = None
        self.Sigma = None                              # X_s^T X_s / s of the curvature rows of update 0
        self.floor = None                              # lower bound of the diagonal of V_hat (set by the caller)
        self.scale = 1.0                               # factor of the damping (set by the caller)
        self.prod = None                               # ZM: prod_k beta2_k when beta2 varies (None: constant)

    def sigma_norm(self, N):
        """sqrt(trace(N Sigma N^T)): root mean square over the rows of the change of the logits |N x_i|."""
        return math.sqrt(max(float(np.vdot(N @ self.Sigma, N)), 0.0))

    def floats(self):
        if self.shape == "full":
            return 2 * self.V.size + self.d * self.d
        if self.shape == "blocks":
            return 2 * self.Vb.size + self.d * self.d
        return 2 * (self.A.size + self.B.size) + self.d * self.d

    def _average(self, S, Ar=None, Bm=None):
        b2 = self.beta2
        if self.shape == "full":
            self.V *= b2
            self.V += (1.0 - b2) * S
        elif self.shape == "blocks":
            self.Vb *= b2
            self.Vb += (1.0 - b2) * S
        else:
            self.A *= b2
            self.A += (1.0 - b2) * Ar
            self.B *= b2
            self.B += (1.0 - b2) * Bm
        self.k += 1
        if self.prod is not None:                      # ZM: varying beta2
            self.prod *= b2
        self._factor()

    def feed_start(self, idx, w):
        """The term of update 0: at W_0 = 0 every p_i is 1/K, so Q^T (diag(p) - p p^T) Q = I/K and the term is
        (I/K) (x) Sigma_s, Sigma_s = sum_i w_i x_i x_i^T (an estimate of X^T X / n): one Gram matrix (len(idx)/n
        matrix passes, charged)."""
        K1, d, K = self.K1, self.d, self.prob.K
        self.Sigma = self.prob.weighted_gram(idx, w)
        if self.shape == "full":
            S = np.zeros((K1, d, K1, d))
            for a in range(K1):
                S[a, :, a, :] = self.Sigma / K
            self.V0 = S.reshape(K1 * d, K1 * d).copy()
            self._average(S.reshape(K1 * d, K1 * d))
        elif self.shape == "blocks":                   # p_k (1 - p_k) = (1/K)(1 - 1/K) for every class
            S = np.tile(self.Sigma * ((1.0 / K) * (1.0 - 1.0 / K)), (K, 1, 1))
            self.V0 = S.copy()
            self._average(S)
        else:
            self._average(None, np.eye(K1) / K, self.Sigma.copy())

    def feed(self, idx, P, w):
        """One term S of the recurrence from the rows idx with probabilities P (rows of the simplex) and weights w
        (they sum to one, exactly or in expectation), then the factorization used by the step."""
        prob, Q, K1, d = self.prob, self.Q, self.K1, self.d
        if self.shape == "blocks" or (self.shape == "full" and self.pairs > 0):
            S, it = curvature_term(prob, idx, P, w, self.shape, self.pairs, self.rng, Q)
            self.items += it
            self._average(S)
            return
        PQ = P @ Q
        if self.shape == "full":
            self.items += len(idx) * (K1 * (K1 + 1) // 2)
            S = np.empty((K1, d, K1, d))
            for a in range(K1):
                for c in range(a, K1):
                    wa = w * ((P * (Q[:, a] * Q[:, c])).sum(axis=1) - PQ[:, a] * PQ[:, c])
                    Bm = prob.weighted_gram(idx, wa)                   # len(idx)/n matrix passes, charged
                    S[a, :, c, :] = Bm
                    if c != a:
                        S[c, :, a, :] = Bm
            self._average(S.reshape(K1 * d, K1 * d))
        else:
            self.items += len(idx)
            Ar = (Q.T * (w @ P)) @ Q - (PQ * w[:, None]).T @ PQ
            kap = np.maximum(1.0 - np.einsum("ij,ij->i", P, P), 0.0)
            wk = w * kap
            kbar = float(wk.sum())
            Bm = prob.weighted_gram(idx, wk)                           # one Gram matrix, charged
            if kbar > 0:
                Bm /= kbar
            self._average(None, Ar, Bm)

    def _factor(self):
        """Factorization of V_hat + damp * Diag(V_hat) + lam I (Marquardt's damping: relative to the diagonal, so
        that it is invariant to the scale of each coordinate; lam is the exact curvature of the ridge term)."""
        corr = 1.0 / (1.0 - self.beta2 ** self.k) if (self.bias and self.beta2 > 0) else 1.0
        if self.prod is not None:                      # ZM: bias correction of a varying beta2
            corr = 1.0 / (1.0 - self.prod) if (self.bias and self.prod < 1.0) else 1.0
        self.delta = self.prob.lam
        if self.shape == "full":
            Vd = self.V * corr
            di = np.diag_indices_from(Vd)
            if self.floor is not None:                 # blind coordinates of the sample: the table's diagonal
                Vd[di] = np.maximum(Vd[di], self.floor.ravel())
            if self.damp > 0:
                if self.damp_kind == "sigma":          # damp * (curvature at W_0) = (damp/K) mean_i |S x_i|^2
                    Vd += (self.damp * self.scale) * self.V0
                else:
                    Vd[di] *= 1.0 + self.damp
            h, E = np.linalg.eigh(Vd)
            h = np.maximum(h, 0.0)
            self.op = (E * (h + self.delta) ** -self.p) @ E.T
        elif self.shape == "blocks":
            self.ops = np.empty_like(self.Vb)
            for k in range(self.prob.K):
                Vd = self.Vb[k] * (corr * self.blk_mult)
                di = np.diag_indices_from(Vd)
                if self.floor is not None:
                    Vd[di] = np.maximum(Vd[di], self.floor[k])
                if self.damp > 0:
                    if self.damp_kind == "sigma":
                        Vd += (self.damp * self.scale * self.blk_mult) * self.V0[k]
                    else:
                        Vd[di] *= 1.0 + self.damp
                h, E = np.linalg.eigh(Vd)
                h = np.maximum(h, 0.0)
                self.ops[k] = (E * (h + self.delta) ** -self.p) @ E.T
        else:
            Bd = self.B * corr
            di = np.diag_indices_from(Bd)
            if self.floor is not None:
                Bd[di] = np.maximum(Bd[di], self.floor.ravel())
            a, Ea = np.linalg.eigh(self.A * corr)
            a = np.maximum(a, 0.0)
            if self.damp > 0:
                if self.damp_kind == "sigma":
                    Bd += (self.damp * self.scale / (self.prob.K * max(float(a.mean()), 1e-300))) * self.Sigma
                else:
                    Bd[di] *= 1.0 + self.damp
            h, Eb = np.linalg.eigh(Bd)
            h = np.maximum(h, 0.0)
            self.Ea, self.Eb = Ea, Eb
            self.den = (np.outer(a, h) + self.delta) ** -self.p

    def apply(self, M):
        """(N, nu): N = (V_hat + delta I)^(-p) M on the gauge subspace (K x d), nu^2 = <M, (V_hat + delta I)^-1 M>."""
        if self.shape == "blocks":
            Mg = M - M.mean(axis=0)
            N = np.einsum("kij,kj->ki", self.ops, Mg)
            N -= N.mean(axis=0)
            nu2 = float(np.vdot(Mg, N)) if self.p == 1.0 else float(np.vdot(N, N))
            return N, math.sqrt(max(nu2, 0.0))
        Mr = self.Q.T @ M
        if self.shape == "full":
            Nr = (self.op @ Mr.ravel()).reshape(Mr.shape)
        else:
            Nr = self.Ea @ ((self.Ea.T @ Mr @ self.Eb) * self.den) @ self.Eb.T
        nu2 = float(np.vdot(Mr, Nr)) if self.p == 1.0 else float(np.vdot(Nr, Nr))
        return self.Q @ Nr, math.sqrt(max(nu2, 0.0))


def run_one(prob, cfg, seed, rec, opts):
    """One run with the fixed options `opts` and the tuned values of `cfg` ("lr"; "q" for the schedule "geom" or,
    otherwise, for the cooling of the clipping radius). Returns the final iterate."""
    o = options(opts, cfg)
    n, K, d, lam, b = prob.n, prob.K, prob.d, prob.lam, prob.b
    lr, q = float(cfg["lr"]), float(cfg.get("q", 1.0))
    b1, b2, eps, bias = float(o["beta1"]), float(o["beta2"]), float(o["eps"]), bool(o["bias"])
    est, shape = o["estimator"], o["shape"]
    if shape == "rule":
        # MS: the shape rule. A matrix second moment where the data are dense and d <= dmax_mult * b (the d x d
        # linear algebra of a step then costs at most dmax_mult times the K d b operations of the batch gradient),
        # the diagonal otherwise (sparse data, or many features).
        shape = "auto" if (not prob.sparse and d <= float(o["dmax_mult"]) * b) else "diag"
    if shape == "auto":
        shape = "full" if (K - 1) * d <= int(o["full_max"]) else o["big_shape"]
    matrix = shape in ("full", "kron", "blocks")
    second = o["second"]
    expo = o["exponent"]
    imp_share = float(o["imp_share"])
    burn_mult = float(o["burn_mult"])
    if not matrix:                                     # MS: constants of the diagonal shape when they differ
        if o["second_diag"] is not None:
            second = o["second_diag"]
        if o["exponent_diag"] is not None:
            expo = o["exponent_diag"]
        if o["beta2_diag"] is not None:
            b2 = float(o["beta2_diag"])
        if o["imp_share_diag"] is not None:
            imp_share = float(o["imp_share_diag"])
        if o["burn_mult_diag"] is not None:
            burn_mult = float(o["burn_mult_diag"])
    centred = False
    if second == "fisher_c":                           # ZM: the centred table statistic (diagonal shape)
        if matrix:
            raise KeyError("_zm_one: 'fisher_c' is a statistic of the diagonal shape")
        second, centred = "fisher", True
    xg = float(o["xg"] if matrix else o["xg_diag"])    # ZM: look-ahead coefficient of the first moment (0 = off)
    gprev = None
    vlaw = o["v_law"] if matrix else "ema"             # ZM: law of beta2 per feed (matrix shapes)
    kap_law = None                                     # ZM: the table's kappa at the last feed
    law_hist = []
    p = None if expo == "psi" else float(expo)
    pairs, lazy_tol = int(o["pairs"]), float(o["lazy_tol"])
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
    strat = o["order"] == "strat"
    rows2 = kap = None
    b_imp = 0
    if strat:
        # share of the batch drawn by importance: imp_share * psi, psi = 1 - (mean |x|^2)^2 / mean |x|^4 (the
        # part of the second moment of the squared row norms that is due to their dispersion; 0 for rows of
        # equal norm, where importance sampling by the norms has nothing to gain)
        rows2 = prob.feature_stats()[0]                # |x_i|^2 (no gradient charge; its time is counted)
        m1, m2 = float(rows2.mean()), float((rows2 * rows2).mean())
        psi = 1.0 - m1 * m1 / m2 if m2 > 0 else 0.0
        b_imp = int(round(b * imp_share * psi))
        if b_imp == 0:
            strat = False                              # a plain permutation with the unvisited-fraction weight
    b_perm = b - b_imp
    stream = core.batches(prob, seed, b_perm, "rr" if o["order"] == "strat" else o["order"])
    if p is None:
        # exponent "psi": p = 1 - psi/2, from 1 (rows of equal norm: the Newton-type step) down to Adam's 1/2 (row
        # norms fully dispersed), psi = 1 - (mean |x|^2)^2 / mean |x|^4 as above
        if rows2 is None:
            rows2 = prob.feature_stats()[0]
            m1, m2 = float(rows2.mean()), float((rows2 * rows2).mean())
            psi = 1.0 - m1 * m1 / m2 if m2 > 0 else 0.0
        p = 1.0 - 0.5 * psi
    lev_rank = 0
    if o["order"] == "strat" and o["law_metric"] == "sigma":
        lev_rank = int(o["law_rank"])
        if o["law_rank_rule"]:                         # fewer directions where the row norms are less dispersed
            lev_rank = int(round(lev_rank * psi))
    period = max(1, round(n / b))

    W = np.zeros((K, d))
    m = np.zeros((K, d))
    table = est in ("saga", "lazy")
    R = Gbar = None
    burn = 0
    if est == "saga":
        R = prob.full_residuals(W)                     # one pass, charged
        Gbar = prob.full_backproject(R) / n
    elif est == "lazy":
        R, Gbar = np.zeros((n, K)), np.zeros((K, d))   # the empty table: no pass
        burn = int(min(int(o["burn"]), n // (int(o["burn_div"]) * b)))
        burn_stream = core.batches(prob, seed, b, "iid") if burn else None
    mem = 2 * K * d + (n * K if table else 0)
    v = mom = None
    recent, s_rows = [], 0
    if matrix:
        mom = MatrixMoment(prob, shape, b2, bias, p, cfg.get("damp", o["damp"]), o["damp_kind"], pairs, rng,
                           o["blk_mult"])
        # rows_mult rows per dimension of the matrix that the rows estimate ((K-1) d square, or the d x d factor B)
        dim_rows = float((K - 1) * d if shape == "full" else d)
        if o["rows_dim"] == "feature":
            dim_rows = float(d)
        elif o["rows_dim"] == "rank":
            if shape == "full":
                dim_rows = (K - 1) * d / float(min(K - 1, pairs) if pairs > 0 else K - 1)
            elif shape == "blocks" and pairs > 0:
                dim_rows = d * max(1.0, K / (2.0 * pairs))
        s_rows = int(min(n, max(int(o["rows"]), round(float(o["rows_mult"]) * dim_rows))))
        if rows2 is None:
            rows2 = prob.feature_stats()[0]            # |x_i|^2 (no gradient charge; its time is counted)
        kap = np.full(n, 1.0 - 1.0 / K)                # kappa_i at the table point (W_0: p = 1/K)
        mem += 2 * n + mom.floats() + s_rows * (K + 1)
        if vlaw != "ema":                              # ZM: varying beta2 per feed
            mom.prod = 1.0
            mem += n                                   # kappa saved at the last feed
    else:
        v = np.zeros((K, d))
        mem += K * d
    # exact diagonal of the curvature at the table points, kept up to date with every row written (squared
    # back-projection of the rows already loaded: no charge), used as a floor of the diagonal of V_hat
    dfl = float(o["diag_floor"]) if (matrix and table) else 0.0
    Dg = Cd = None
    if dfl > 0:
        colms = prob.feature_stats()[1] ** 2
        Qb = core.gauge_basis(K)
        if shape == "full":                            # c_ia = [Q^T (diag(p_i) - p_i p_i^T) Q]_aa; 1/K at W_0
            Cd = np.full((n, K - 1), 1.0 / K)
            Dg = np.tile(colms / K, (K - 1, 1))
            mem += n * (K - 1) + (K - 1) * d
        elif shape == "blocks":                        # c_ik = p_ik (1 - p_ik); (1/K)(1 - 1/K) at W_0
            Cd = np.full((n, K), (1.0 / K) * (1.0 - 1.0 / K))
            Dg = np.tile(colms * ((1.0 / K) * (1.0 - 1.0 / K)), (K, 1))
            mem += n * K + K * d
        else:                                          # the diagonal of sum_i kappa_i x_i x_i^T / n
            Dg = colms * (1.0 - 1.0 / K)
            mem += d

    def table_diag(rows, Pr, kap_new):
        """Update of the exact diagonal for the rows being written (called before kap[rows] is overwritten)."""
        if shape == "full":
            PQ = Pr @ Qb
            cn = Pr @ (Qb * Qb) - PQ * PQ
            Dg[...] += prob.backproject(cn - Cd[rows], rows, squared=True) / n
            Cd[rows] = cn
        elif shape == "blocks":
            cn = Pr * (1.0 - Pr)
            Dg[...] += prob.backproject(cn - Cd[rows], rows, squared=True) / n
            Cd[rows] = cn
        else:
            Dg[...] += prob.backproject((kap_new - kap[rows])[:, None], rows, squared=True)[0] / n

    def set_beta2(rows, wts, Pr):
        """ZM: beta2 of the next feed by the law v_law (see the docstring)."""
        j = mom.k
        if vlaw == "uniform":
            mom.beta2 = max(b2, 1.0 - 1.0 / (j + 1))
            law_hist.append((prob.grads / n, 1.0 - mom.beta2, 0.0, 0.0))
            return
        kn_l = np.maximum(1.0 - np.einsum("ij,ij->i", Pr, Pr), 0.0)
        ref = kap_law[rows] if kap_law is not None else np.full(len(rows), 1.0 - 1.0 / K)
        a = wts * rows2[rows]
        den = float((a * ref).sum())
        delta = float((a * np.abs(kn_l - ref)).sum()) / den if den > 0 else 1.0
        sw, sw2 = float(wts.sum()), float((wts * wts).sum())
        r = dim_rows * sw2 / (sw * sw) if sw > 0 else math.inf
        qd = delta * delta
        kg = (math.sqrt(qd * qd + 4.0 * qd * r) - qd) / (2.0 * r) if (r > 0 and math.isfinite(r)) else 1.0
        kg = min(1.0, max(kg, 1.0 / (j + 1)))
        mom.beta2 = 1.0 - kg
        law_hist.append((prob.grads / n, kg, delta, r))

    def set_floor():
        if o["damp_rel"]:                              # damping relative to the curvature mass left in the table
            mom.scale = float(kap.mean()) / (1.0 - 1.0 / K)
        if dfl > 0:
            if shape == "full":
                mom.floor = dfl * Dg
            elif shape == "blocks":
                mom.floor = (dfl * float(o["blk_mult"])) * Dg
            else:
                mom.floor = dfl * Dg / max(float(kap.mean()), 1e-300)

    vis = plaw = Claw = None
    if o["order"] == "strat":
        if kap is None:
            kap = np.full(n, 1.0 - 1.0 / K)
            mem += 2 * n
        vis = np.zeros(n, dtype=bool)                  # rows of the current permutation already visited
        law_every = max(1, round(n / (20 * b)))
        floor = float(o["law_floor"])
        mem += 3 * n
    kap_ref = None                                     # kappa at the last refresh made (lazy_tol > 0)
    if lazy_tol > 0 and matrix:
        mem += n
    # MS: the diagonal shape reading its statistic off the table: Tq = (1/n) sum_{i seen} w(T_i)^T (x_i o x_i),
    # w = p o (1 - p) ("curv") or r o r ("fisher"); a row never written has w = 0 in both (r = 0, p = e_y)
    tdiag = (not matrix) and table and second in ("curv", "fisher") and o["diag_src"] == "table"
    if (not matrix) and second == "fisher" and not tdiag:
        raise KeyError("_ms_one_v2: second 'fisher' is read off the table (diag_src 'table', a table estimator)")
    Tq = seen = None
    n_seen = 0
    if tdiag:
        Tq = np.zeros((K, d))
        if est == "saga":                              # table filled at W_0
            Tq = np.ascontiguousarray(prob.full_backproject(_tw(prob, R, None, second), squared=True)) / n
            n_seen = n
        else:
            seen = np.zeros(n, dtype=bool)
        mem += K * d + n
    eps_rel = cfg.get("eps_rel", o["eps_rel"])
    rec.note_memory(mem)

    first, growth = max(1, int(o["refresh_first"])), float(o["refresh_growth"])
    cap = max(1, int(round(float(o["refresh_cap"]) * period)))
    next_refresh, gap_refresh = 0, first
    clip0, clip_q = o["clip"], float(o["clip_q"])
    if "q" in cfg and o["schedule"] != "geom":
        clip_q = q                                     # the tuned q cools the clipping radius
    lr1 = min(float(o["burn_lr"]), burn_mult * lr)      # step of the burn-in
    diag = {"refreshes": 0, "clipped": 0, "updates": 0, "nu_first": None, "nu_last": None, "shape": shape,
            "rows": s_rows, "burn": burn, "curv_grads": 0, "b_imp": b_imp, "exponent": p, "skipped": 0,
            "last_refresh_passes": 0.0}
    t, pos = 0, 0                                      # pos: rows of the current permutation already visited
    while not rec.stop and rec.room(b):
        in_burn = t < burn
        # ---- second moment, matrix shapes: fed on a geometric schedule (before the batch of this update)
        if matrix and t >= next_refresh:
            fresh = o["curv_rows"] == "fresh" or (o["curv_rows"] == "table" and not table)
            skip = False
            if lazy_tol > 0 and kap_ref is not None and not in_burn:
                # the stored probabilities have not moved since the last refresh made: V keeps its value
                den = float((rows2 * kap_ref).sum())
                drift = float((rows2 * np.abs(kap - kap_ref)).sum()) / den if den > 0 else math.inf
                skip = drift < lazy_tol
            if skip:
                diag["skipped"] += 1
            else:
                if t == 0 or o["curv_rows"] in ("table", "fresh"):
                    # s draws from q_i = 1/(2n) + a_i/(2 sum a), a_i = kappa_i |x_i|^2 with kappa_i read from the table
                    # (a row not yet written counts at W_0, kappa = 1 - 1/K), weights 1/(s n q_i)
                    a = (kap + float(o["law_lip"]) * kap.mean()) * rows2
                    sa = float(a.sum())
                    qlaw = np.full(n, 1.0 / n) if not sa > 0 else 0.5 / n + a * (0.5 / sa)
                    C = np.cumsum(qlaw)
                    s_now = s_rows if t else int(min(n, round(float(o["rows0_mult"]) * s_rows)))
                    draws = np.minimum(np.searchsorted(C, rng.random(s_now) * C[-1], side="right"), n - 1)
                    rows, cnt = np.unique(draws, return_counts=True)
                    wts = cnt / (s_now * n * qlaw[rows])
                    if t == 0:                             # W_0 = 0: p_i = 1/K for every row, no residual is needed
                        mom.feed_start(rows, wts)
                        if lev_rank > 0:
                            # squared norms of the rows in the metric of the curvature at W_0, x_i^T (Sigma_s + K lam)^-1
                            # x_i, estimated with lev_rank Gaussian directions (prob.project: n r/(2K) gradients, charged)
                            hs, Es = np.linalg.eigh(mom.Sigma)
                            Gs = rng.standard_normal((d, lev_rank)) / math.sqrt(lev_rank)
                            Zs = prob.project((Es * (np.maximum(hs, 0.0) + K * lam) ** -0.5) @ (Es.T @ Gs))
                            rows2 = np.einsum("ij,ij->i", Zs, Zs)
                            del Zs
                            m1, m2 = float(rows2.mean()), float((rows2 * rows2).mean())
                            psi = 1.0 - m1 * m1 / m2 if m2 > 0 else 0.0
                            b_imp = int(round(b * float(o["imp_share"]) * psi))
                            strat = b_imp > 0
                            b_perm = b - b_imp
                            stream = core.batches(prob, seed, b_perm, "rr")
                            diag["b_imp"], diag["psi_metric"] = b_imp, psi
                    elif fresh:                            # probabilities at the current iterate: len(rows) gradients
                        if rec.room(len(rows) + b):
                            curC = prob.residuals(W, rows)
                            diag["curv_grads"] += len(rows)
                            Pr = prob.probabilities(curC, rows)
                            if table and not in_burn:      # the rows computed are written in the table as well
                                Gbar += prob.backproject(curC - R[rows], rows) / n
                                R[rows] = curC
                                kn = np.maximum(1.0 - np.einsum("ij,ij->i", Pr, Pr), 0.0)
                                if dfl > 0:
                                    table_diag(rows, Pr, kn)
                                kap[rows] = kn
                            set_floor()
                            if vlaw != "ema":                  # ZM: beta2 of this feed
                                set_beta2(rows, wts, Pr)
                            mom.feed(rows, Pr, wts)
                    else:                                  # probabilities read from the table (stale, free)
                        Pr = prob.probabilities(R[rows], rows)
                        Pr[kap[rows] == 1.0 - 1.0 / K] = 1.0 / K          # rows not written yet: W_0
                        set_floor()
                        mom.feed(rows, Pr, wts)
                elif recent:                               # "recent": the last rows visited, as they were computed
                    rows = np.concatenate([r[0] for r in recent])[-s_rows:]
                    Pr = np.concatenate([r[1] for r in recent])[-s_rows:]
                    mom.feed(rows, Pr, np.full(len(rows), 1.0 / len(rows)))
                diag["refreshes"] += 1
                diag["last_refresh_passes"] = prob.grads / n
                if vlaw != "ema":                              # ZM: the table's kappa at this feed
                    kap_law = kap.copy()
                if lazy_tol > 0 and table and t > 0 and not in_burn:
                    kap_ref = kap.copy()
            next_refresh = t + gap_refresh if t else first
            if t:
                gap_refresh = min(cap, max(gap_refresh + 1, int(round(gap_refresh * growth))))
        # ---- the batch and g_t
        if in_burn:
            idx = next(burn_stream)
        else:
            idx = next(stream)
            if pos >= n:
                pos = 0
                if strat:
                    vis[:] = False
        coef = None
        if strat and not in_burn:
            # half of the batch: the next rows of a permutation (a uniform sample of the rows not yet visited in
            # this pass); the other half: independent draws from p_i = (1 - floor) a_i/sum(a) + floor/n,
            # a_i = kappa_i |x_i|^2 at the table point. Each draw j is weighted by 1/(n Q_j), Q_j the density of
            # the mixture actually sampled: Q_j = (b_perm/b) 1[j unvisited]/u + (b_imp/b) p_j (balance heuristic).
            if (t - burn) % law_every == 0:
                a = (kap + float(o["law_lip"]) * kap.mean()) * rows2
                sa = float(a.sum())
                plaw = np.full(n, 1.0 / n) if not sa > 0 else floor / n + a * ((1.0 - floor) / sa)
                Claw = np.cumsum(plaw)
            draws = np.minimum(np.searchsorted(Claw, rng.random(b_imp) * Claw[-1], side="right"), n - 1)
            npart, ntot = len(idx), len(idx) + b_imp
            rows_b, cnt = np.unique(np.concatenate([idx, draws]), return_counts=True)
            Qd = (npart / ntot) * (~vis[rows_b]) / (n - pos) + (b_imp / ntot) * plaw[rows_b]
            coef = cnt / (n * Qd)
            vis[idx] = True
            pos += npart
            idx, nb = rows_b, ntot
        else:
            nb = len(idx)
        cur = prob.residuals(W, idx)                   # one gradient per distinct row, charged
        if tdiag and not in_burn:                      # MS: the table statistic follows the rows being written
            Tq += np.ascontiguousarray(prob.backproject(
                _tw(prob, cur, idx, second) - _tw(prob, R[idx], idx, second), idx, squared=True)) / n
            if seen is not None and n_seen < n:
                n_seen += int(len(idx) - np.count_nonzero(seen[idx]))
                seen[idx] = True
        if not table or in_burn:
            g = prob.backproject(cur, idx) / nb + lam * W
        elif coef is not None:                         # weighted estimator and unweighted table update at once
            Dm = cur - R[idx]
            both = prob.backproject(np.hstack([Dm * coef[:, None], Dm]), idx)
            g = Gbar + lam * W + both[:K] / nb
            Gbar += both[K:] / n
            R[idx] = cur
        else:
            dl = prob.backproject(cur - R[idx], idx)
            # under a permutation the batch is a uniform sample of the rows NOT YET visited in this pass (the stale
            # ones, or the unwritten ones during the first pass): the unbiased weight of its table correction is
            # the unvisited fraction ("rrw"); the rows already visited enter through the table mean only
            wgt = (n - pos) / n if (o["rrw"] and o["order"] in ("rr", "strat")) else 1.0
            g = Gbar + lam * W + dl * (wgt / nb)
            Gbar += dl / n
            R[idx] = cur
            pos += nb
        Pb = None
        if matrix or second == "curv":
            Pb = prob.probabilities(cur, idx)          # no charge
        if (strat or kap is not None) and table and Pb is None and not in_burn:   # MS: kap needs the probabilities
            Pb = prob.probabilities(cur, idx)
        if kap is not None and table and not in_burn:
            kn = np.maximum(1.0 - np.einsum("ij,ij->i", Pb, Pb), 0.0)
            if dfl > 0:
                table_diag(idx, Pb, kn)
            kap[idx] = kn
        if matrix:
            if o["curv_rows"] == "recent":
                recent.append((idx, Pb))
                while sum(len(r[0]) for r in recent[1:]) >= s_rows:
                    recent.pop(0)
        # ---- first moment
        t1 = t + 1
        m *= b1
        if xg > 0:                                     # ZM: extrapolated estimator g_t + c (g_t - g_{t-1})
            if gprev is None:
                gprev = g.copy()
            m += (1 - b1) * (g + xg * (g - gprev))
            gprev[...] = g
        else:
            m += (1 - b1) * g
        mh = m / (1 - b1 ** t1) if (bias and b1 > 0) else m
        # ---- the step size
        if in_burn:
            eta = lr1
        elif o["schedule"] == "inv":
            eta = lr / (1.0 + t / (n / b))
        elif o["schedule"] == "geom" and q != 1.0:
            eta = lr * q ** (t * b / n)
        else:
            eta = lr
        # ---- second moment (diagonal shapes) and the step
        if matrix:
            N, nu = mom.apply(mh)
            if diag["nu_first"] is None:
                diag["nu_first"] = nu
            diag["nu_last"] = nu
            if clip0 is not None:
                rho = float(clip0) * (clip_q ** (t * b / n) if clip_q != 1.0 else 1.0)
                ln = mom.sigma_norm(N) if o["clip_norm"] == "sigma" else nu
                if eta * ln > rho:                     # the length of the step actually taken
                    eta = rho / ln
                    diag["clipped"] += 1
            S = eta * N
            if DEBUG and (t % DEBUG == 0):
                j = int(np.abs(S).max(axis=0).argmax())
                gn = float(np.linalg.norm(g))
                print(f"dbg t={t} passes={prob.grads / n:.2f} nu={nu:.3g} eta={eta:.3g} |g|={gn:.3g} "
                      f"|S|_Sigma={mom.sigma_norm(S):.3g} |S|max={np.abs(S).max():.3g} at feature {j} "
                      f"|W|max={np.abs(W).max():.3g} kapmean={kap.mean():.3g} refreshes={diag['refreshes']}", flush=True)
        else:
            if second == "grad2":
                s2 = g * g
            elif tdiag and n_seen > 0 and not in_burn:  # MS: the statistic of the whole table (rows seen so far)
                s2 = np.maximum(Tq, 0.0) * (n / n_seen)    # (a running sum of differences: rounding may leave -1e-20)
                if second == "curv":
                    s2 = s2 + lam
                elif centred:                          # ZM: per-sample variance over the rows seen (table mean)
                    mu_s = Gbar * (n / n_seen)
                    s2 = np.maximum(s2 - mu_s * mu_s, 0.0)
            elif second == "fisher":                   # MS: burn-in of the table form: the batch statistic
                s2 = prob.backproject(cur * cur, idx, squared=True) / nb
            else:
                s2 = prob.backproject(Pb * (1.0 - Pb), idx, squared=True) / nb + lam
            v *= b2
            v += (1 - b2) * s2
            vh = v / (1 - b2 ** t1) if (bias and b2 > 0) else v
            den = np.sqrt(vh) if p == 0.5 else (vh if p == 1.0 else vh ** p)
            if eps_rel is not None:                    # MS: Adam's eps set relative to the present second moment
                pos_v = vh[vh > 0]
                e_t = float(eps_rel) * (float(pos_v.mean()) ** p if pos_v.size else 0.0)
            else:
                e_t = eps
            if e_t > 0:
                S = eta * mh / (den + e_t)
            elif eps > 0:
                S = eta * mh / (den + eps)
            else:
                S = np.zeros_like(mh)
                np.divide(mh, den, out=S, where=den > 0)
                S *= eta
            if o["gauge"]:
                S = core.gauge(S)
        W -= S
        t += 1
        if table and not in_burn and (t - burn) % (period * core.REMEAN_PASSES) == 0:
            Gbar[...] = prob.full_backproject(R) / n   # drift control, as core.saga_run (not charged)
            if tdiag:
                Tq[...] = np.ascontiguousarray(prob.full_backproject(_tw(prob, R, None, second), squared=True)) / n
        rec.after_update(W)
    diag["updates"] = t
    if law_hist:
        diag["law"] = law_hist                         # ZM: (passes, gain k, delta, r) per feed
    if matrix:
        diag["delta"] = mom.delta
        diag["items"] = mom.items
    LAST.clear()
    LAST.update(diag)
    return W


def _tw(prob, Rb, idx, second):
    """MS: per-row weights whose squared back-projection is the table statistic of the diagonal shape: r o r
    ("fisher") or p o (1 - p) ("curv", p = r + e_y: prob.probabilities, no charge). A row never written (zero table
    entry) weighs 0 in both. (The function _weights of the engine _tas.py of design_adam_sparse.)"""
    if second == "fisher":
        return Rb * Rb
    P = prob.probabilities(Rb, idx)
    return P * (1.0 - P)
