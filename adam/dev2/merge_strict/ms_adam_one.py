"""ms_adam_one (second round, lineage merge_strict, label strict): ONE Adam-type method for the 13 datasets, merged
from adam_curv_psi (designer design_adam_curv) and adam_visit (designer design_adam_sparse). Engine: _ms_one.py (the
engine _curv.py with the table diagonal of _tas.py added; its docstring defines every switch). Development method:
every figure on the stage A datasets is a development result (protocol, A4.2).

The three recurrences of Adam (Kingma and Ba, arXiv:1412.6980, Algorithm 1) as this file sets them:

    g_t      ONE estimator for all data: a SAGA table that starts EMPTY (no initial pass), read on the next rows of
             a fresh permutation per pass, the correction weighted by the share of the rows not yet visited in the
             pass (the "visit weight"); min(32, n/(4b)) plain minibatch steps first, not written in the table.
             MATRIX shape only: round(b psi / 2) rows of each batch are drawn by importance instead, and each row
             is weighted by the inverse density of the mixture actually sampled (psi = 0: the same estimator).
    m_t = 0.9 m_{t-1} + 0.1 g_t, bias-corrected                                             (Adam's)
    V_k = beta2 V_{k-1} + (1 - beta2) S_k, bias-corrected, S a second moment of the PER-SAMPLE gradient:
             shape rule (one rule, on d, b and the density only):
             MATRIX  if the data are dense and d <= 4 b: the label drawn from the model (Fisher matrix = Hessian of
                     the loss), on sampled rows at the current iterate, full on the gauge subspace if (K-1) d <= 512,
                     else A (x) B; beta2 = 0.5 per feed; fed at updates 0, 8, 16, 32, ... and at least every half
                     pass (charged: the residuals of the rows as gradients, the Gram matrices as matrix passes);
             DIAGONAL otherwise (sparse data, or d > 4 b): the observed label, over the rows of the table (the
                     statistic sum_i (T_i o T_i)^T (x_i o x_i) / n_seen of adam_visit), fed at every update with
                     beta2 = 0.99; no charge (squared back-projection of the rows already loaded).
    W_{t+1} = W_t - c_t lr P(V_hat) m_hat_t
             MATRIX:   P = (V_hat + lam I)^(-p), p = 1 - psi/2 in [1/2, 1]; c_t <= 1 shortens the step to a
                       root-mean-square change of the logits of 1;
             DIAGONAL: P = 1 / (sqrt(V_hat) + eps_t) entrywise (p = 1/2, Adam's), eps_t = 4 * sqrt(mean of the
                       positive entries of V_hat) (Adam's eps, set relative to the present second moment); c_t = 1;
                       the step is projected on the gauge subspace 1^T S = 0.
    psi = 1 - (mean |x|^2)^2 / mean |x|^4, the dispersion of the squared row norms (prob.feature_stats: no charge).

ONE tuned hyperparameter: lr, log box centred on 0.1 (matrix shape) or 0.4 (diagonal shape: the centre of
adam_visit). Default rule: lr = 0.03 * 2^psi (matrix shape, the rule of adam_curv_psi) or 0.8 (diagonal shape).

What survives of Adam in the selected configurations: the three recurrences, beta1 = 0.9, the bias corrections. In
the DIAGONAL shape also the exponent 1/2, a diagonal V fed at every update (beta2 = 0.99) and an eps; what is not
Adam's there: g_t, the statistic S (per-sample second moment of the table, not the square of g_t), eps relative.
In the MATRIX shape V is a matrix fed about twice per pass with a memory of one feed (beta2 = 0.5), the exponent is
between 1/2 and 1 (near 1 the step is a subsampled Newton step on a table estimator with momentum), and there is no
eps. Plain minibatch Adam is the setting _ms_one.ADAM of the switches (checked against adam.py: note
paper/adam/notes/v2_merge_strict.md).

Constants, the same on every dataset. All the constants of adam_curv_psi (its file lists them and says which were
adjusted on the stage A datasets: the rule p = 1 - psi/2, beta2 = 0.5 per feed, the feed schedule, 1024 rows or 8 per
dimension, full matrix up to dimension 512, clipping radius 1, burn-in of min(32, n/(4b)) steps with step
min(1, 3 lr), importance share psi/2, the floors) and of adam_visit (beta2 = 0.99: adjusted on these datasets).
Added by this file, ADJUSTED WHILE LOOKING AT THESE DATASETS: no importance rows in the diagonal shape (with 8
importance rows of 128 the weights of the rows already visited are at least 16 and the diagonal shape diverges on
mnist, seeds 0 and 1); the threshold d <= 4 b of the shape rule (any value
between 2.8 b and 6.1 b gives the same shapes on the 13 datasets: protein, d = 356, is the largest matrix case and
mnist, d = 784, the smallest dense diagonal case); eps_rel = 4 (a tuned hyperparameter of adam_visit, made a
constant here: read in its tuning records on rcv1, realsim and mnist); the centre 0.4 and the default 0.8 of the
diagonal shape.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _ms_one  # noqa: E402

DMAX_MULT = 4.0
FIXED = {"estimator": "lazy", "order": "strat", "second": "curv", "shape": "rule", "dmax_mult": DMAX_MULT,
         "exponent": "psi", "beta1": 0.9, "beta2": 0.5, "bias": True, "eps": 0.0, "damp": 0.0, "damp_kind": "sigma",
         "damp_rel": False, "rows": 1024, "rows_mult": 8.0, "rows0_mult": 4.0, "refresh_first": 8,
         "refresh_growth": 2.0, "refresh_cap": 0.5, "full_max": 512, "schedule": "const", "burn": 32, "burn_div": 4,
         "burn_lr": 1.0, "burn_mult": 3.0, "clip": 1.0, "clip_q": 1.0, "clip_norm": "sigma", "curv_rows": "fresh",
         "rrw": True, "gauge": True, "law_floor": 0.1, "law_lip": 1.0, "law_metric": "euclid", "diag_floor": 0.5,
         "imp_share": 0.5,
         # the diagonal shape
         "diag_src": "table", "second_diag": "fisher", "exponent_diag": 0.5, "beta2_diag": 0.99, "eps_rel": 4.0,
         "imp_share_diag": 0.0}


def _matrix_shape(prob):
    """The shape rule of the engine: a matrix second moment iff the data are dense and d <= 4 b."""
    return (not prob.sparse) and prob.d <= DMAX_MULT * prob.b


def _center(prob):
    return 0.1 if _matrix_shape(prob) else 0.4


def _default(prob):
    """Matrix shape: lr = 0.03 * 2^psi, psi = 1 - (mean |x|^2)^2 / mean |x|^4 (prob.feature_stats: no gradient
    charge); diagonal shape: lr = 0.8."""
    if not _matrix_shape(prob):
        return {"lr": 0.8}
    r2 = prob.feature_stats()[0]
    m1, m2 = float(r2.mean()), float((r2 * r2).mean())
    psi = 1.0 - m1 * m1 / m2 if m2 > 0 else 0.0
    return {"lr": 0.03 * 2.0 ** psi}


SPEC = {
    "name": "ms_adam_one",
    "hypers": {"lr": {"center": _center, "kind": "log"}},
    "fixed": FIXED,
    "default": _default,
    "source": "second-round development method of the study (protocol, Amendments 4 to 6), merged by the lineage "
              "merge_strict from adam_curv_psi (design_adam_curv) and adam_visit (design_adam_sparse); Adam: Kingma "
              "and Ba, arXiv:1412.6980v9, Algorithm 1, page 2",
    "needs_dense": False,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _ms_one.run_one(prob, cfg, seed, rec, FIXED)
