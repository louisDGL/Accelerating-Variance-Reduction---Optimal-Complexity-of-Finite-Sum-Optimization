"""mf_merge4 (second round of the Adam study, lineage merge_free, 23 Dec 2026; development method: every figure
obtained with it on the stage A datasets is a development result, protocol A4.2).

mf_merge3 (submission 1223-225911 of the queue) with ONE change, in the matrix shapes: a RELATIVE CLIPPING RADIUS.
The step of mf_merge3 is shortened when the root-mean-square change of the logits would exceed 1; here it is also
shortened when it would be longer than TWICE THE RUNNING MEAN of the lengths of the steps taken so far (same
length, exponential average with memory 0.99 per update, bias-corrected; the mean is fed by the lengths actually
taken). It is a scalar first moment of the step length used as a trust radius: the table estimator with importance
weights has bursts (one update whose g_t is 20 to 40 times the usual size, seen on w8a at features that few rows
carry), and one such step sets off a run of slow passes. Where no step is ever twice the running mean, nothing
changes (connect4, seismic, protein, phishing on the ten design seeds: same figures to the digit).

ONE METHOD, with ONE RULE for the shape of Adam's second moment. Engine: _mf_engine4.py. It is the union under a
shape rule of two methods of other lineages, with nothing else changed: cc_curv_edge (lineage cheapcurv: the method
adam_curv_psi of the lineage design_adam_curv with the edge form of the curvature; matrix shapes) and adam_visit
(lineage design_adam_sparse; diagonal shape), the second with its eps_rel fixed at 1. With respect to mf_merge1
(submission 1223-224321) the only change is the edge form in the full matrix shape when K > 2.

    m_t = 0.9 m_{t-1} + 0.1 g_t, bias-corrected     g_t: SAGA-type table estimator, table EMPTY at the start, batches
                                                    from a fresh permutation per pass, the table correction weighted
                                                    by the share of the rows not yet visited in the running pass
    V   = beta2 V + (1 - beta2) S, bias-corrected   S: a second moment of the per-sample gradients, of the shape
                                                    given by the rule below
    W_{t+1} = W_t - eta_t P(V_hat) m_hat_t

Shape rule (never names a dataset): the largest shape whose factorized matrix has a dimension of at most 512:
    "full"  dense data and (K-1) d <= 512:   V is (K-1) d square on the gauge subspace
    "kron"  dense data and d <= 512:         V = A (x) B, A (K-1) square, B d x d
    "diag"  d > 512 or sparse data:          V is K x d, entrywise

Matrix shapes (exactly cc_curv_edge): S = the model-label second moment of the per-sample gradient (Fisher matrix
= Hessian of the loss) on max(1024, 8 dim) sampled rows at the current iterate, beta2 = 0.5 per refresh, refreshes
at updates 0, 8, 16, 32, ... and at least every half pass; in the full shape with K > 2 the matrix is built in the
EDGE FORM: diag(p) - p p^T = sum over the pairs of classes a < c of p_a p_c (e_a - e_c)(e_a - e_c)^T, every
curvature row keeping at most 2 pairs in expectation (thresholded sampling: unbiased, positive weights), the Gram
matrix of a pair computed on the rows that kept it (at most 2 rows/n matrix passes per refresh instead of
K (K-1)/2 rows/n); P(V) = (V_hat + lam I)^(-p), p = 1 - psi/2, psi = 1 - (mean |x|^2)^2 / mean |x|^4; eta_t = lr,
shortened so that the root-mean-square change of the logits is at most 1; 32 plain minibatch steps before the table
is used; round(b psi / 2) rows of each batch drawn by importance (curvature times squared norm) with the weights
of the mixture.
Diagonal shape (exactly adam_visit with eps_rel = 1): S = (1/n_seen) sum_i (T_i o T_i)^T (x_i o x_i), the per-sample
second moment of the gradients stored in the table, beta2 = 0.99 per update; P(V) = 1 / (sqrt(V_hat) + eps_t),
eps_t = sqrt(mean of the positive entries of V_hat); eta_t = lr constant; the step projected on the gauge subspace.

LABEL: strict (A5.1). What survives of Adam in the selected configurations: the first-moment recurrence with
beta1 = 0.9 and its bias correction, everywhere; the second-moment recurrence as an exponential average with bias
correction, everywhere, but of another statistic (never g_t o g_t), with beta2 = 0.5 per refresh (about two
refreshes per pass) in the matrix shapes and beta2 = 0.99 per update in the diagonal shape; the step m_hat times
a negative power of V_hat: Adam's exponent 1/2 only in the diagonal shape, an exponent between 1/2 and 1 in the
matrix shapes, where the method is in substance a subsampled Newton-type method on a SAGA table. Plain minibatch
Adam is _mf_engine4.run_tas with the options _mf_engine4.PLAIN (check: check_adam.py of the lineage, run on this
engine).

Tuned hyperparameter (one): lr, log box centred on 0.1 (matrix shapes) or 0.4 (diagonal shape). Default rule:
lr = 0.03 * 2^psi (matrix shapes), lr = 0.4 (diagonal shape).

Constants, the same on every dataset: those of the three parent methods (their notes say which were adjusted on
the stage A datasets: all the non-Adam ones, and pairs = 2 of cheapcurv) and two of this lineage, both ADJUSTED
WHILE LOOKING AT THESE DATASETS: the bound 512 of the rule also for the Kronecker shape (it sends protein, d = 356,
to the Kronecker shape, where the diagonal shape fails, and mnist, d = 784, to the diagonal shape, where the
Kronecker shape with p = 1 - psi/2 needs 108 passes + matrix passes); eps_rel = 1 in the diagonal shape (the centre
of adam_visit's box, no longer tuned); and the two constants of the relative radius, ADJUSTED ON THESE DATASETS
TOO: the factor 2 (2, 3 and 5 tried on the design seeds 0 to 5 of w8a, 2 and 3 on seeds 0 to 2 of the ten dense
datasets, then 2 on seeds 0 to 9 of eight of them) and the memory 0.99 (the only value tried).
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
          "beta1": 0.9, "beta2": 0.5, "bias": True, "eps": 0.0, "damp": 0.0, "damp_kind": "sigma", "damp_rel": False,
          "rows": 1024, "rows_mult": 8.0, "rows0_mult": 4.0, "refresh_first": 8, "refresh_growth": 2.0,
          "refresh_cap": 0.5, "full_max": 512, "schedule": "const", "burn": 32, "burn_div": 4, "burn_lr": 1.0,
          "burn_mult": 3.0, "clip": 1.0, "clip_q": 1.0, "clip_norm": "sigma", "curv_rows": "fresh", "rrw": True,
          "gauge": True, "law_floor": 0.1, "law_lip": 1.0, "law_metric": "euclid", "diag_floor": 0.5,
          "imp_share": 0.5,
          "pairs": 2, "big_shape": "kron", "rows_dim": "matrix", "lazy_tol": 0.0, "blk_mult": 2.0,
          "live_floor": False, "clip_rel": 2.0, "clip_rel_beta": 0.99, "xg": 0.9}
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
    "name": "mf_dev6",
    "hypers": {"lr": {"center": _center, "kind": "log"}},
    "fixed": FIXED,
    "default": _default,
    "source": "second-round development method of the study (protocol, Amendments 4 to 6): union under one shape "
              "rule of cc_curv_edge (lineage cheapcurv, itself adam_curv_psi of design_adam_curv with the edge form "
              "of the curvature) and adam_visit (lineage design_adam_sparse); Adam: "
              "Kingma and Ba, arXiv:1412.6980v9, Algorithm 1, page 2 (as read for adam.py)",
    "needs_dense": False,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _mf_engine.run_mf(prob, cfg, seed, rec, FIXED)
