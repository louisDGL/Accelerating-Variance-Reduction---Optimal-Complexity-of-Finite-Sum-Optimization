"""mf_merge5 (second round of the Adam study, lineage merge_free, 23 Dec 2026; development method: every figure
obtained with it on the stage A datasets is a development result, protocol A4.2).

mf_merge4 (submission 1223-231758 of the queue) with TWO REMOVALS in the matrix shapes and one guard:
  (1) NO FIRST MOMENT in the matrix shapes (beta1 = 0: the step is eta_t P(V_hat) g_t). This takes the method out of
      A5.1 there: LABEL BROAD. The diagonal shape keeps Adam's first moment (beta1 = 0.9): without it mnist is not
      reached (gap 6e-3 after 100 passes on the design seeds 0 and 1).
  (2) NO ABSOLUTE CLIPPING RADIUS: only the relative radius of mf_merge4 is left (a step is never longer than twice
      the running mean, memory 0.99, of the lengths of the steps taken).
  (3) Engine _mf_engine6.py: the table statistic of the diagonal shape is clipped at 0 where it enters the second
      moment (a running sum of differences of non-negative terms; rounding left it negative and the run ended in
      NaN on realsim at lam = 1e-2/n with the default rule, design seeds 0 and 1; seen first by the lineage
      merge_strict). No effect where the statistic is non-negative.
Why (1): a measurement, with a reading that is not a proved mechanism (the first moment keeps a burst of the table
estimator alive for about ten updates). Design seeds 0 to 9, one run per seed, lr fixed at the value the evaluator
selected for mf_merge3, mf_merge4 -> this method, median (largest) of passes + matrix passes to 1e-6: w8a 15.41
(30.48) -> 14.33 (25.11); shuttle 6.00 (11.76) -> 4.95 (4.96); mushrooms 9.56 (17.09) -> 8.57 (9.39); phishing 7.96
(9.13) -> 7.07 (8.55); sensorless 14.37 (16.71) -> 14.39 (15.53); protein 13.23 (13.24) -> 13.23 (14.28); connect4
4.17 (4.18) -> 4.18 (4.19); seismic 5.32 and codrna 2.72 unchanged; ijcnn1 2.76 (3.28) -> 3.28 (3.28), the one
dataset where it is worse (one checkpoint). At lr x 1.5 (seeds 0 to 2): w8a 12.17 three times, sensorless 12.07,
10.91, 10.91 (mf_merge4 was not run at these values; on w8a its parents fail on one seed of two at lr = 0.1).

ONE METHOD, with ONE RULE for the shape of the second moment. It is the union under a shape rule of two methods of
other lineages: cc_curv_edge (lineage cheapcurv: the method adam_curv_psi of the lineage design_adam_curv with the
edge form of the curvature; matrix shapes; here without its first moment and with the relative radius in place of
its absolute one) and adam_visit (lineage design_adam_sparse; diagonal shape), the second with its eps_rel fixed
at 1.

    g_t: SAGA-type table estimator, table EMPTY at the start, batches from a fresh permutation per pass, the table
         correction weighted by the share of the rows not yet visited in the running pass
    matrix shapes:    m_hat_t = g_t                         (no first moment)
    diagonal shape:   m_t = 0.9 m_{t-1} + 0.1 g_t, bias-corrected
    V   = beta2 V + (1 - beta2) S, bias-corrected   S: a second moment of the per-sample gradients, of the shape
                                                    given by the rule below
    W_{t+1} = W_t - eta_t P(V_hat) m_hat_t

Shape rule (never names a dataset): the largest shape whose factorized matrix has a dimension of at most 512:
    "full"  dense data and (K-1) d <= 512:   V is (K-1) d square on the gauge subspace
    "kron"  dense data and d <= 512:         V = A (x) B, A (K-1) square, B d x d
    "diag"  d > 512 or sparse data:          V is K x d, entrywise

Matrix shapes: S = the model-label second moment of the per-sample gradient (Fisher matrix = Hessian of the loss)
on max(1024, 8 dim) sampled rows at the current iterate, beta2 = 0.5 per refresh, refreshes at updates 0, 8, 16,
32, ... and at least every half pass; in the full shape with K > 2 the matrix is built in the EDGE FORM:
diag(p) - p p^T = sum over the pairs of classes a < c of p_a p_c (e_a - e_c)(e_a - e_c)^T, every curvature row
keeping at most 2 pairs in expectation (thresholded sampling: unbiased, positive weights), the Gram matrix of a
pair computed on the rows that kept it (at most 2 rows/n matrix passes per refresh instead of K (K-1)/2 rows/n);
P(V) = (V_hat + lam I)^(-p), p = 1 - psi/2, psi = 1 - (mean |x|^2)^2 / mean |x|^4; eta_t = lr, shortened so that
the root-mean-square change of the logits of a step is at most twice the running mean (memory 0.99 per update,
bias-corrected) of that length over the steps taken; 32 plain minibatch steps before the table is used;
round(b psi / 2) rows of each batch drawn by importance (curvature times squared norm) with the weights of the
mixture.
Diagonal shape (adam_visit with eps_rel = 1 and the guard): S = (1/n_seen) sum_i (T_i o T_i)^T (x_i o x_i), the
per-sample second moment of the gradients stored in the table, beta2 = 0.99 per update; P(V) = 1 / (sqrt(V_hat) +
eps_t), eps_t = sqrt(mean of the positive entries of V_hat); eta_t = lr constant; the step projected on the gauge
subspace.

LABEL: broad (A6.1: no first moment in the matrix shapes). What it keeps of Adam: the second-moment recurrence, a
bias-corrected exponential average used as preconditioner, everywhere, of a per-sample statistic and never of
g_t o g_t (beta2 = 0.5 per refresh in the matrix shapes, 0.99 per update in the diagonal shape); and, in the
diagonal shape only, the first-moment recurrence with beta1 = 0.9 and the exponent 1/2. What it does not keep: any
first moment in the matrix shapes, where it is a subsampled Newton-type method with a damped exponent on a SAGA
table. Plain minibatch Adam is _mf_engine6.run_tas with the options _mf_engine6.PLAIN (check_adam.py of the
lineage, run on this engine: same iterates as adam.py).

Tuned hyperparameter (one): lr, log box centred on 0.1 (matrix shapes) or 0.4 (diagonal shape). Default rule:
lr = 0.03 * 2^psi (matrix shapes; the rule of the parent, NOT re-adjusted for the removal of the first moment),
lr = 0.4 (diagonal shape).

Constants, the same on every dataset: those of the three parent methods (their notes say which were adjusted on
the stage A datasets: all the non-Adam ones, and pairs = 2 of cheapcurv) minus beta1 and the absolute radius in
the matrix shapes; and those of this lineage, ALL ADJUSTED WHILE LOOKING AT THESE DATASETS: the bound 512 of the
rule also for the Kronecker shape (it sends protein, d = 356, to the Kronecker shape, where the diagonal shape
fails, and mnist, d = 784, to the diagonal shape, where the Kronecker shape with p = 1 - psi/2 needs 108 passes +
matrix passes); eps_rel = 1 in the diagonal shape (the centre of adam_visit's box, no longer tuned); the factor 2
of the relative radius (2, 3 and 5 tried on the design seeds 0 to 5 of w8a, 2 and 3 on seeds 0 to 2 of the ten
dense datasets, then 2 on seeds 0 to 9) and its memory 0.99 (the only value tried); the choice beta1 = 0 in the
matrix shapes and 0.9 in the diagonal shape (design seeds 0 to 9 of the ten dense datasets; seeds 0 and 1 of rcv1,
realsim, mnist).
Charged: one gradient per distinct row of a batch and per curvature row; every weighted Gram matrix as rows/n
matrix passes, by prob.weighted_gram itself (matrix shapes). The diagonal shape uses no second-order primitive.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))
import _mf_engine6 as _mf_engine  # noqa: E402

DIM_MAX = 512
MATRIX = {"estimator": "lazy", "order": "strat", "second": "curv", "shape": "auto", "exponent": "psi",
          "beta1": 0.0, "beta2": 0.5, "bias": True, "eps": 0.0, "damp": 0.0, "damp_kind": "sigma", "damp_rel": False,
          "rows": 1024, "rows_mult": 8.0, "rows0_mult": 4.0, "refresh_first": 8, "refresh_growth": 2.0,
          "refresh_cap": 0.5, "full_max": 512, "schedule": "const", "burn": 32, "burn_div": 4, "burn_lr": 1.0,
          "burn_mult": 3.0, "clip": float("inf"), "clip_q": 1.0, "clip_norm": "sigma", "curv_rows": "fresh", "rrw": True,
          "gauge": True, "law_floor": 0.1, "law_lip": 1.0, "law_metric": "euclid", "diag_floor": 0.5,
          "imp_share": 0.5,
          "pairs": 2, "big_shape": "kron", "rows_dim": "matrix", "lazy_tol": 0.0, "blk_mult": 2.0,
          "live_floor": False, "clip_rel": 2.0, "clip_rel_beta": 0.99}
DIAG = {"est": "visit", "init": "zero", "order": "rr", "second": "fisher", "expo": 0.5, "beta1": 0.9, "beta2": 0.99,
        "bias": True, "vmax": False, "eps": 0.0, "eps_rel": 1.0, "eps_anchor": "running", "gauge": True,
        "sched": "geo", "rho_pow": 1.0}
FIXED = {"dim_max": DIM_MAX, "matrix": MATRIX, "diag": DIAG}


def _center(prob):
    return 0.4 if _mf_engine.shape_rule(prob, DIM_MAX) == "diag" else 0.1


def _default(prob):
    """lr = 0.4 (diagonal shape); lr = 0.03 * 2^psi (matrix shapes; prob.feature_stats: no gradient charge)."""
    if _mf_engine.shape_rule(prob, DIM_MAX) == "diag":
        return {"lr": 0.4}
    return {"lr": 0.03 * 2.0 ** _mf_engine.psi_of(prob)}


SPEC = {
    "name": "mf_merge5",
    "hypers": {"lr": {"center": _center, "kind": "log"}},
    "fixed": FIXED,
    "default": _default,
    "source": "second-round development method of the study (protocol, Amendments 4 to 6; label broad): union "
              "under one shape rule of cc_curv_edge (lineage cheapcurv, itself adam_curv_psi of design_adam_curv with "
              "the edge form of the curvature) without its first moment, and adam_visit (lineage design_adam_sparse); Adam: "
              "Kingma and Ba, arXiv:1412.6980v9, Algorithm 1, page 2 (as read for adam.py)",
    "needs_dense": False,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _mf_engine.run_mf(prob, cfg, seed, rec, FIXED)
