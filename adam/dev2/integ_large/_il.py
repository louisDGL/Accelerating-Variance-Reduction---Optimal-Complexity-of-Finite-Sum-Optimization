"""Version 2 of _sd_gate.py: one more switch of `run_one`, "unit" (marked SD).
Engine of the lineage sparse_dual (24 Dec 2026): COPY of the engine _acc_ms_gate.py of the lineage accel (itself
_ms_one_v2.py of merge_strict, _cc_curv.py of cheapcurv, _curv.py of design_adam_curv) with two additions.
(1) `run_diag` at the end of the file: the diagonal shape of the lineage sparse_dual (its text is the string DIAG_DOC),
which replaces the diagonal shape of `run_one`.
(2) the switch "own" of `run_one`, MATRIX shape: the same implicit own-row residual (0: the arithmetic of
_acc_ms_gate.py). The lines are marked "SD". The rest is the text of _acc_ms_gate.py."""
"""COPY, by the lineage accel, of the engine _ms_one_v2.py of the lineage merge_strict (23 Dec 2026; itself _cc_curv.py
of cheapcurv, itself _curv.py of design_adam_curv), with ONE added switch, "gate" (False: the arithmetic of
_ms_one_v2.py, checked numerically: note paper/adam/notes/v2_accel.md). With gate True, in the MATRIX shape only:
the estimator is evaluated at the look-ahead point Y_t = W_t - beta1 S_{t-1} (S_{t-1} the last step; W_t right after
a restart), and the first moment is set to zero before its update whenever <g_t, S_{t-1}> < 0 (class AccelLaw,
method wants_restart; no bias correction after the first restart). The lines of the patch are marked "ACC". The
diagonal shape is untouched. Everything below is the text of _ms_one_v2.py.
"""
"""Engine of the merged strict candidates of the lineage merge_strict (`ms_adam_one*`): ONE Adam-type method for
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
    # ACC: switch added by the lineage accel (False = the engine _ms_one_v2.py unchanged)
    "gate": False,
    # SD: own-row influence treated implicitly in the matrix shape (0: off)
    "own": 0.0,
    # IG: the first pass. pm > 0: exponent p_t = min(p, 1 - 1/2 / (1 + rows seen / (pm D))); a0 > 0: step max(c, a0 lev / (b (t+1) + k0 D)) b / lev;
    # trav0 > 0: root mean square change of the logits at most trav0 / t in one update; ridge0: ridge max(lam, ridge0 / rows seen); forget: V = last sample only
    "own_it": 1, "evmax": 0.0, "sens": 0, "sdec": 0.0, "rmax": 1.0, "pm": 0.0, "a0": 0.0, "k0": 2.0, "trav0": 0.0, "ridge0": 0.0, "forget": False,
    # SD: "lr": cfg["lr"] is the step; "rho": cfg["c"] is the influence of a row of mean squared norm on its own logits
    # at the first update of a pass, and lr = c b / (pbar_0 mean |x|^2), pbar_0 = the pbar of the first factorization
    # rows of one curvature feed: "fixed" = max(rows, rows_mult D), "psi" = max(2 b, 4 (1 + psi) D)
    "rows_rule": "fixed",
    # "trace": lr_t = cfg["c"] b / tr(V P) at every factorization: the curvature-weighted mean influence of a row on itself
    # stays at c (p = 1: lr = c b / effective dimension)
    "unit": "lr",
}
ADAM = {"estimator": "minibatch", "order": "iid", "second": "grad2", "shape": "diag", "exponent": 0.5,
        "beta1": 0.9, "beta2": 0.999, "bias": True, "eps": 1e-8, "schedule": "inv", "clip": None, "gauge": False}
HOOK = None
LAST = {}                         # diagnostics of the last run of this process
DEBUG = int(os.environ.get("MS_DEBUG", "0"))   # print a line every DEBUG updates (diagnosis only)


class AccelLaw:
    """The momentum law as a module (no data access, no charge). An engine whose step is
    W <- W - eta P(V) m^ adopts it with four calls per update:

        law = AccelLaw(shape, n_updates_per_pass, accel=..., blaw=..., beta1=..., beta_max=..., restart=..., ...)
        Y = law.point(W, eta_prev_or_None)     # where to evaluate the estimator (W itself when no look-ahead)
        ...  g = estimator at Y  ...
        beta = law.beta()                      # beta_t of this update
        if law.wants_restart(g, g_sag): m[...] = 0     # the engine zeroes its first moment
        ...  m = beta m + (1 - beta) g;  dir = P(V) m^ (bias correction: divide by 1 - law.bprod if law.bias) ...
        eta = lr * law.eta_scale()             # (1 - beta_ref)/(1 - beta_t) when coupled
        W -= eta * dir;  law.stepped(dir, eta) # remembers the direction for the next look-ahead and counts

    State: k (updates since the last restart), dirp (the last direction, gauge-projected by the engine), etap,
    bprod (product of the betas since the start: Adam's bias correction with a varying beta), restarts."""

    def __init__(self, shape, per_pass, accel="nag", blaw="nesterov", beta1=0.9, beta_max=0.99, beta_ref=0.9,
                 couple=True, restart="est", bias=True):
        self.accel, self.blaw, self.b1, self.bref = accel, blaw, float(beta1), float(beta_ref)
        self.bmax = (1.0 - 1.0 / max(2.0, per_pass)) if beta_max == "pass" else float(beta_max)
        self.bmax = max(self.bmax, self.b1) if blaw == "nesterov" else self.bmax
        self.couple, self.restart, self.bias = bool(couple), restart, bool(bias)
        self.k0 = 3.0 * self.b1 / (1.0 - self.b1)          # (k0)/(k0 + 3) = beta1
        self.k, self.bprod, self.restarts = 0, 1.0, 0
        self.dirp = np.zeros(shape)
        self.etap = 0.0
        self.bsum, self.t, self.bt = 0.0, 0, self.b1

    def beta(self):
        if self.blaw == "nesterov":
            kk = self.k + self.k0
            self.bt = min(self.bmax, kk / (kk + 3.0))
        else:
            self.bt = self.b1
        return self.bt

    def eta_scale(self):
        return (1.0 - self.bref) / (1.0 - self.bt) if self.couple else 1.0

    def point(self, W, lr):
        """Look-ahead point: W moved by the momentum part of the coming step, -eta_t beta_t dir_{t-1}."""
        if self.accel != "nag" or self.etap == 0.0:
            return W
        beta = self.beta()
        return W - (lr * self.eta_scale() * beta) * self.dirp

    def wants_restart(self, g, g_sag):
        """True when the last displacement (-dirp) has a positive slope along the gradient estimate."""
        if self.restart == "none" or self.etap == 0.0:
            return False
        ref = g if self.restart == "est" else g_sag
        if float(np.vdot(ref, self.dirp)) < 0.0:
            self.k, self.restarts = 0, self.restarts + 1
            self.bias = False                              # after a restart: plain steps of size lr (1 - beta_ref)
            self.bprod = 0.0
            self.dirp[...] = 0.0
            self.etap = 0.0
            return True
        return False

    def fed(self):
        """Call after m was updated with beta(): keeps the product of the betas (bias correction)."""
        self.bprod *= self.bt
        self.bsum += self.bt
        self.t += 1

    def stepped(self, direction, eta):
        self.dirp[...] = direction
        self.etap = eta
        self.k += 1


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
    if o["diag_src"] not in ("batch", "table") or o["second_diag"] not in (None, "curv", "fisher"):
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
        self.pt = self.p; self.ridge = 0.0; self.b2now = None      # IG: exponent, ridge and memory of the first pass (set by the caller)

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
        b2 = self.beta2 if self.b2now is None else self.b2now
        self.wsum = b2 * getattr(self, "wsum", 0.0) + (1.0 - b2)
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
        corr = 1.0 / self.wsum if (self.bias and self.beta2 > 0) else 1.0
        self.delta = max(self.prob.lam, self.ridge); pt = self.pt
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
            h = np.maximum(h, 0.0); self.hbar = float(h.mean()) + self.delta
            self.op = (E * (h + self.delta) ** -pt) @ E.T
            self.lev = float((h * (h + self.delta) ** -pt).sum())                                    # SD
            self.top = float((h * (h + self.delta) ** -pt).max())
            self.pbar = self.lev / max(float(h.sum()), 1e-300)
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
            self.den = (np.outer(a, h) + self.delta) ** -pt
            self.hbar = float(np.outer(a, h).mean()) + self.delta
            ah = np.outer(a, h)                                                                          # SD
            self.lev = float((ah * self.den).sum())
            self.top = float((ah * self.den).max())
            self.pbar = self.lev / max(float(ah.sum()), 1e-300)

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
    lr, q = float(cfg["lr"] if o["unit"] == "lr" else cfg["c"]), float(cfg.get("q", 1.0))   # SD: unit "rho"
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
        if o["rows_rule"] == "psi":                    # SD: 4 (1 + psi) rows per dimension, at least 2 b
            s_rows = int(min(n, max(2 * b, round(4.0 * (1.0 + psi) * dim_rows))))
        if rows2 is None:
            rows2 = prob.feature_stats()[0]            # |x_i|^2 (no gradient charge; its time is counted)
        kap = np.full(n, 1.0 - 1.0 / K)                # kappa_i at the table point (W_0: p = 1/K)
        mem += 2 * n + mom.floats() + s_rows * (K + 1)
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
    sens = int(o["sens"]) if (matrix and table) else 0   # IL: rows2e = |x_i|^2 corrected by the measured sensitivity of the logits of the row
    rows2e = rows2.copy() if sens else rows2
    if sens: tvis = np.zeros(n); trav = [0.0, 0.0]; cal = [0.0, 0.0]; written = np.zeros(n, dtype=bool); mem += 3 * n

    def sense(rr, cu, wt=None):
        """|change of the logits of a row between two visits| / (path travelled meanwhile), in units of its mean square over the rows: at least |x_i|^2 / mean |x|^2."""
        old = written[rr] & (trav[0] - tvis[rr] > 3.0 * trav[1])       # at least about three updates ago
        if old.any():
            j = rr[old]; dz = np.log(np.maximum(prob.probabilities(cu, rr)[old], 1e-300)) - np.log(np.maximum(prob.probabilities(R[rr], rr)[old], 1e-300))
            s2 = (dz.max(1) - dz.min(1)) ** 2 / np.maximum(trav[0] - tvis[j], 1e-12) ** 2
            if wt is not None:
                w_ = wt[old]; f = math.exp(-float(w_.sum()) / (0.05 * n)); cal[0] = f * cal[0] + float((w_ * s2).sum()); cal[1] = f * cal[1] + float(w_.sum())
            if cal[0] > 0: rows2e[j] = np.maximum(np.maximum(rows2[j], float(o["sdec"]) * rows2e[j]), m1 * s2 * cal[1] / cal[0])
        written[rr] = True; tvis[rr] = trav[0]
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
    # ACC: the gate of the lineage accel, MATRIX shape only (on the diagonal shape it hurts: note v2_accel.md)
    law = AccelLaw((K, d), n / b, "nag", "const", b1, 0.99, 0.9, True, "est", bias) if (matrix and o["gate"]) else None
    S_prev = None
    own = float(o["own"])                              # SD
    while not rec.stop and rec.room(b):
        in_burn = t < burn
        first_pass = matrix and t * b < n                  # IG
        if first_pass and (o["pm"] > 0 or o["ridge0"] > 0 or o["forget"]):
            seen_r = max(b, t * b)
            mom.pt = min(p, 1.0 - 0.5 / (1.0 + seen_r / (float(o["pm"]) * dim_rows))) if o["pm"] > 0 else p
            mom.ridge = float(o["ridge0"]) / seen_r; mom.b2now = 0.0 if o["forget"] else None
            refac = t > 0 and t < next_refresh and mom.delta > 1.25 * max(lam, mom.ridge)
            if refac: mom._factor()
        elif matrix and mom.ridge != 0.0 or matrix and mom.pt != p or matrix and mom.b2now is not None:
            mom.pt = p; mom.ridge = 0.0; mom.b2now = None; mom._factor()
            if o["unit"] == "trace": lr = float(cfg["c"]) * b / mom.lev if not o["evmax"] else min(float(cfg["c"]) * b / mom.lev, float(o["evmax"]) / mom.top)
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
                    a = (kap + float(o["law_lip"]) * kap.mean()) * rows2e
                    sa = float(a.sum())
                    qlaw = np.full(n, 1.0 / n) if not sa > 0 else 0.5 / n + a * (0.5 / sa)
                    C = np.cumsum(qlaw)
                    s_now = s_rows if t else int(min(n, round(float(o["rows0_mult"]) * s_rows)))
                    draws = np.minimum(np.searchsorted(C, rng.random(s_now) * C[-1], side="right"), n - 1)
                    rows, cnt = np.unique(draws, return_counts=True)
                    wts = cnt / (s_now * n * qlaw[rows])
                    if t == 0:                             # W_0 = 0: p_i = 1/K for every row, no residual is needed
                        mom.feed_start(rows, wts)
                        if o["unit"] == "rho":             # SD: c -> lr, once
                            lr = float(cfg["c"]) * b / (mom.pbar * float(rows2.mean()))
                            lr1 = min(float(o["burn_lr"]), burn_mult * lr)
                        elif o["unit"] == "trace":
                            lr = float(cfg["c"]) * b / mom.lev if not o["evmax"] else min(float(cfg["c"]) * b / mom.lev, float(o["evmax"]) / mom.top)
                            lr1 = min(float(o["burn_lr"]), burn_mult * lr)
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
                                if sens: sense(rows, curC)
                                Gbar += prob.backproject(curC - R[rows], rows) / n
                                R[rows] = curC
                                kn = np.maximum(1.0 - np.einsum("ij,ij->i", Pr, Pr), 0.0)
                                if dfl > 0:
                                    table_diag(rows, Pr, kn)
                                kap[rows] = kn
                            set_floor()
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
                if lazy_tol > 0 and table and t > 0 and not in_burn:
                    kap_ref = kap.copy()
            if o["unit"] == "trace":                       # SD
                lr = float(cfg["c"]) * b / mom.lev if not o["evmax"] else min(float(cfg["c"]) * b / mom.lev, float(o["evmax"]) / mom.top)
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
                a = (kap + float(o["law_lip"]) * kap.mean()) * rows2e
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
        Y = W                                          # ACC: the point where the estimator is evaluated
        if law is not None and not in_burn and S_prev is not None and law.etap != 0.0:
            Y = W - law.beta() * S_prev                # Nesterov's look-ahead: W moved by the momentum part of the step
        cur = prob.residuals(Y, idx)                   # one gradient per distinct row, charged
        if tdiag and not in_burn:                      # MS: the table statistic follows the rows being written
            Tq += np.ascontiguousarray(prob.backproject(
                _tw(prob, cur, idx, second) - _tw(prob, R[idx], idx, second), idx, squared=True)) / n
            if seen is not None and n_seen < n:
                n_seen += int(len(idx) - np.count_nonzero(seen[idx]))
                seen[idx] = True
        if sens and not in_burn: sense(idx, cur, coef if coef is not None else np.ones(len(idx)))
        if not table or in_burn:
            g = prob.backproject(cur, idx) / nb + lam * Y
        elif coef is not None:                         # weighted estimator and unweighted table update at once
            if own > 0:                                # SD: implicit own-row residual, weight coef_i / nb
                Pn = prob.probabilities(cur, idx)
                cur = R[idx] + damped(Pn, Pn - (cur - R[idx]), (own * lr * mom.pbar / nb) * coef * (rows2e if sens > 1 else rows2)[idx], int(o["own_it"]))
            Dm = cur - R[idx]
            both = prob.backproject(np.hstack([Dm * coef[:, None], Dm]), idx)
            g = Gbar + lam * Y + both[:K] / nb
            Gbar += both[K:] / n
            R[idx] = cur
        else:
            if own > 0 and matrix:                     # SD: implicit own-row residual, weight (n - pos)/n/nb
                Pn = prob.probabilities(cur, idx)
                cur = R[idx] + damped(Pn, Pn - (cur - R[idx]),
                                      (own * lr * mom.pbar * (n - pos) / n / nb) * (rows2e if sens > 1 else rows2)[idx], int(o["own_it"]))
            dl = prob.backproject(cur - R[idx], idx)
            # under a permutation the batch is a uniform sample of the rows NOT YET visited in this pass (the stale
            # ones, or the unwritten ones during the first pass): the unbiased weight of its table correction is
            # the unvisited fraction ("rrw"); the rows already visited enter through the table mean only
            wgt = (n - pos) / n if (o["rrw"] and o["order"] in ("rr", "strat")) else 1.0
            g = Gbar + lam * Y + dl * (wgt / nb)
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
        if law is not None and not in_burn:            # ACC: the gate
            bt = law.beta()
            if law.wants_restart(g, g):                # <g_t, last step> < 0: the last displacement goes uphill
                m[...] = 0.0
            m *= bt
            m += (1 - bt) * g
            law.fed()
            mh = m / (1 - law.bprod) if (law.bias and 0.0 < law.bprod < 1.0) else m
        else:
            m *= b1
            m += (1 - b1) * g
            mh = m / (1 - b1 ** t1) if (bias and b1 > 0) else m
            if law is not None:
                law.bprod *= b1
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
        if first_pass and o["a0"] > 0:                  # IG: large early steps, shrinking with the rows seen
            eta = min(1.0 if mom.pt == 1.0 else math.inf, max(eta if not in_burn else 0.0, float(o["a0"]) * b / (b * (t + 1) + float(o["k0"]) * dim_rows) * (dim_rows * (mom.K1 if shape == "kron" else 1.0) / mom.lev if False else 1.0) * mom.hbar ** (mom.pt - 1.0)))
        if matrix:
            N, nu = mom.apply(mh)
            if diag["nu_first"] is None:
                diag["nu_first"] = nu
            diag["nu_last"] = nu
            if clip0 is not None:
                rho = float(clip0) * (clip_q ** (t * b / n) if clip_q != 1.0 else 1.0)
                if first_pass and o["trav0"] > 0: rho = min(rho, float(o["trav0"]) / (t + 1))      # IG
                ln = mom.sigma_norm(N) if o["clip_norm"] == "sigma" else nu
                if eta * ln > rho:                     # the length of the step actually taken
                    eta = rho / ln
                    diag["clipped"] += 1
            S = eta * N
            if sens: ls_ = mom.sigma_norm(S); trav[0] += ls_; trav[1] = 0.8 * trav[1] + 0.2 * ls_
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
        if law is not None:
            S_prev = S if not in_burn else None
            if not in_burn:
                law.stepped(S, 1.0)
        if HOOK is not None: HOOK(dict(locals()))
        t += 1
        if table and not in_burn and (t - burn) % (period * core.REMEAN_PASSES) == 0:
            Gbar[...] = prob.full_backproject(R) / n   # drift control, as core.saga_run (not charged)
            if tdiag:
                Tq[...] = np.ascontiguousarray(prob.full_backproject(_tw(prob, R, None, second), squared=True)) / n
        rec.after_update(W)
    diag["updates"] = t
    if law is not None:
        diag["restarts"] = law.restarts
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


# ---------------------------------------------------------------- SD: the diagonal shape of the lineage sparse_dual
DIAG_DOC = """Engine of the lineage sparse_dual (second round, development; not a method file): diagonal Adam fed by a table,
with the influence of each row on its own residual treated implicitly (what dual coordinate methods do).

    p_i      = softmax(W_t x_i) for the rows i of the batch B_t (the next rows of a fresh permutation per pass)
    rho_i    = own lr (u_t/n)(1/|B_t|) pbar_t |x_i|^2          influence of the row on its own logits through this step
    q_i      : q_i - T_i = (I + rho_i H_i)^(-1) (p_i - T_i),   H_i = diag(p_i) - p_i p_i^T  (closed form: diagonal +
               rank one), T_i = the entry of the table; it is the Newton step for q = softmax(W_t x_i - rho_i (q - T_i)),
               the probabilities of the row AFTER its own correction has moved its own logits
    g_t      = Gbar + lam W_t + (u_t/n)(1/|B_t|) sum_{i in B_t} (q_i - T_i) x_i^T;    then T_i <- q_i, Gbar follows
    m_t      = beta1 m_{t-1} + (1 - beta1) g_t                                        Adam's first moment
    V_t      = beta2 V_{t-1} + (1 - beta2) S_t                                        Adam's second moment, S below
    W_{t+1}  = W_t - lr m^_t / (V^_t + lam)^expo                                      Adam's step, lam in place of eps

The table holds residuals r = p - onehot(y) and starts at zero (no initial pass); Gbar = R^T X / n; u_t = rows not
yet visited in the running pass (visit weight, lineage design_adam_sparse). S_t (second "curv") = the diagonal of
(1/n) sum_i (diag(p) - p p^T) (x) x_i x_i^T at the table points (the second moment of the per-sample gradient with the
label drawn from the model = the diagonal of the Hessian; a row not written yet counts at p = 1/K): free, exact.
pbar_t = <S_t, P_t> / mean_i(tr(H_i) |x_i|^2), P_t = (V^_t + lam)^(-expo): the mean of x_i^T P x_i / |x_i|^2 over rows
and classes weighted by curvature; free. The fixed point is unchanged by rho (p_i = T_i gives q_i = p_i).

own = 0 is the explicit method (msi_half_v2's diagonal shape). second "grad2", estimator "minibatch", eps, schedule "inv",
gauge False: PLAIN_ADAM = adam.py (checked). own_iters > 1: more Newton steps on the equation of q (ablation).
store "explicit": the table receives p_i while the step uses q_i (ablation: destroys the method)."""

DIAG_DEFAULTS = {"estimator": "visit", "second": "curv", "own": 1.0, "own_iters": 1, "store": "implicit", "expo": 0.5,
            "beta1": 0.9, "beta2": 0.5, "bias": True, "eps": 0.0, "schedule": "const", "gauge": True, "unit": "lr"}
DIAG_PLAIN_ADAM = {"estimator": "minibatch", "second": "grad2", "own": 0.0, "expo": 0.5, "beta1": 0.9, "beta2": 0.999,
              "bias": True, "eps": 1e-8, "schedule": "inv", "gauge": False}


def implicit(P, T, rho, iters=30):
    """D = softmax(log P - rho D) - T, solved exactly row by row. With q = T + D: rho q_k + log(rho q_k) = log rho + rho T_k + log P_k - nu, that is
    rho q_k = omega(a_k - nu), omega the Wright omega function; nu is the root of sum_k omega(a_k - nu) = rho, a decreasing convex function of nu:
    Newton's method from the left of the root converges monotonically."""
    from scipy.special import wrightomega
    r = np.maximum(rho, 1e-8)[:, None]; a = np.log(r) + r * T + np.log(np.maximum(P, 1e-300)); nu = a.max(1, keepdims=True) - r - np.log(r)
    for _ in range(iters):
        w = wrightomega(a - nu); f = w.sum(1, keepdims=True) - r; st = f / (w / (1.0 + w)).sum(1, keepdims=True); nu = nu + st
        if float(np.abs(st).max()) < 1e-10 * float(np.abs(nu).max() + 1): break
    w = wrightomega(a - nu); return w / w.sum(1, keepdims=True) - T


def damped(P, T, rho, iters=1):
    if iters < 0:                                      # exact where the influence of the row on itself is not small, one Newton step elsewhere
        D = damped(P, T, rho); j = np.flatnonzero(rho * np.abs(P - T).max(1) > 0.2)
        if len(j): D[j] = implicit(P[j], T[j], rho[j])
        return D
    """D = q - T: `iters` Newton steps from u = 0 for u = rho (softmax(log P - u) - T), u = rho D (the stationarity
    of a strongly convex function of u); iters = 1: (I + rho (diag P - P P^T))^(-1) (P - T), Sherman-Morrison."""
    r = rho[:, None]
    a = 1.0 / (1.0 + r * P)
    aq = a * P
    aG = a * (P - T)
    D = aG + r * aq * (P * aG).sum(axis=1, keepdims=True) / aq.sum(axis=1, keepdims=True)
    if iters <= 1:
        return D
    lp = np.log(np.maximum(P, 1e-300))
    U, q = r * D, P
    for _ in range(iters - 1):
        Z = lp - U
        Z -= Z.max(axis=1, keepdims=True)
        q = np.exp(Z)
        q /= q.sum(axis=1, keepdims=True)
        a = 1.0 / (1.0 + r * q)
        aG, aq = a * (U - r * (q - T)), a * q
        U = U - (aG + r * aq * (q * aG).sum(axis=1, keepdims=True) / aq.sum(axis=1, keepdims=True))
    Z = lp - U
    Z -= Z.max(axis=1, keepdims=True)
    q = np.exp(Z)
    q /= q.sum(axis=1, keepdims=True)
    return q - T


def step_rule(prob, c=2.0, expo=0.5):
    """lr such that a row of mean squared norm has rho = c at the first batch of a pass, P taken at W_0 = 0:
    lr = c b / (pbar_0 mean |x|^2). Free (prob.feature_stats: no charge, its time counts)."""
    rows2, colrms = prob.feature_stats()
    D0 = colrms ** 2 * ((prob.K - 1.0) / prob.K ** 2)
    pbar = float((D0 * (D0 + prob.lam) ** -expo).sum()) / float(D0.sum())
    return c * prob.b / (pbar * float(rows2.mean()))


def run_diag(prob, cfg, seed, rec, opts):
    o = dict(DIAG_DEFAULTS)
    for k, v_ in list(opts.items()) + [(k[1:], x) for k, x in cfg.items() if k.startswith("_")]:
        if k not in DIAG_DEFAULTS:
            raise KeyError(k)
        o[k] = v_
    n, K, d, lam, b = prob.n, prob.K, prob.d, prob.lam, prob.b
    b1, b2, p = float(o["beta1"]), float(o["beta2"]), float(o["expo"])
    lr = float(cfg["lr"]) if o["unit"] == "lr" else 0.0    # "trace": lr_t = c b / <S, P> (set below)
    eps, own, bias = float(o["eps"]), float(o["own"]), bool(o["bias"])
    table, curv = o["estimator"] == "visit", o["second"] == "curv"
    W, m, v = np.zeros((K, d)), np.zeros((K, d)), np.zeros((K, d))
    mem = 3 * K * d
    if table:
        R, Gbar = np.zeros((n, K)), np.zeros((K, d))
        rows2, colrms = prob.feature_stats()
        c0 = (K - 1.0) / (K * K)
        C, S = np.full((n, K), c0), np.tile(colrms ** 2 * c0, (K, 1))
        tr = float(S.sum())                            # mean_i tr(H_i) |x_i|^2
        pbar = float((S * (S + lam) ** -p).sum()) / tr
        if o["unit"] == "trace":
            lr = float(cfg["c"]) * b / (pbar * tr)
        mem += 2 * n * K + 2 * K * d + n
    rec.note_memory(mem)
    stream = core.batches(prob, seed, b, "rr" if table else "iid")
    period = max(1, round(n / b)) * core.REMEAN_PASSES
    t = pos = 0
    while not rec.stop and rec.room(b):
        idx = next(stream)
        nb = len(idx)
        cur = prob.residuals(W, idx)
        if table:
            if pos >= n:
                pos = 0
            w = (n - pos) / n / nb                     # weight of a row in g_t
            old = R[idx]
            new = cur
            if own > 0:
                P = prob.probabilities(cur, idx)
                rho = (own * lr * w * pbar) * rows2[idx]
                new = old + damped(P, P - (cur - old), rho, int(o["own_iters"]))
            dl = prob.backproject(new - old, idx)
            g = Gbar + lam * W + w * dl
            if own > 0 and o["store"] == "explicit":
                new = cur
                dl = prob.backproject(new - old, idx)
            Gbar += dl / n
            R[idx] = new
            Q = prob.probabilities(new, idx)
            cn = Q * (1.0 - Q)
            S += prob.backproject(cn - C[idx], idx, squared=True) / n
            tr += float((cn - C[idx]).sum(axis=1) @ rows2[idx]) / n
            C[idx] = cn
            pos += nb
        else:
            g = prob.backproject(cur, idx) / nb + lam * W
        eta = lr / (1.0 + t / (n / b)) if o["schedule"] == "inv" else lr
        t += 1
        m *= b1
        m += (1 - b1) * g
        mh = m / (1 - b1 ** t) if (bias and b1 > 0) else m
        v *= b2
        if curv:
            v += (1 - b2) * np.maximum(S, 0.0)
        else:
            v += (1 - b2) * g * g
        vh = v / (1 - b2 ** t) if (bias and b2 > 0) else v
        if curv:
            vh = vh + lam
        den = np.sqrt(vh) if p == 0.5 else vh ** p
        step = eta * mh / (den + eps)
        if o["gauge"]:
            core.gauge(step)
        W -= step
        if table:
            pbar = float((S / den).sum()) / max(tr, 1e-300)
            if o["unit"] == "trace":
                lr = float(cfg["c"]) * b / max(pbar * tr, 1e-300)
            if t % period == 0:                        # drift control, as core.saga_run (not charged)
                Gbar[...] = prob.full_backproject(R) / n
        rec.after_update(W)
    LAST.clear()
    LAST.update({"updates": t})
    return W


def run_mc(prob, cfg, seed, rec, opt):
    """Prototype entry of work/many.py: the options of sd_lean, overridden by `opt`."""
    import sd_lean
    o = dict(sd_lean.FIXED); opt = {k: v for k, v in opt.items() if k != "dbg"}; c = opt.pop("c", None); o.update(opt)
    if not sd_lean._matrix_shape(prob): raise RuntimeError("matrix shape only")
    return run_one(prob, {"c": 0.06 if c is None else c}, seed, rec, o)
