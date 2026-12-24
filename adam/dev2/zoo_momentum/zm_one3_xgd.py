"""zm_one3_xgd (lineage zoo_momentum, round 2; label strict): ms_adam_one_v3 (lineage merge_strict, submission
1223-233207, not yet measured by the evaluator at 00:13) with the ONE change of zm_one_xgd, in its DIAGONAL shape only:
Adam's first moment is fed with the extrapolated table estimator gx_t = g_t + beta1 (g_t - g_{t-1}), beta1 = 0.9
(NAdam's look-ahead with a constant mu = beta1, Dozat 2015, Algorithm 8, page 3, written inside Adam's first-moment
recurrence). The two changes act on different shapes: ms_adam_one_v3 changes only the floor of the matrix second
moment (dense data, d <= 4 b), zm_one_xgd only the first moment of the diagonal shape (sparse data or d > 4 b). So on
the ten dense datasets this file computes the iterates of ms_adam_one_v3 bit for bit, and on rcv1, realsim, mnist
those of zm_one_xgd bit for bit (checked: note paper/adam/notes/v2_zoo_momentum.md, Section 9). Engine: _zm_one.py.
Label strict, with the caveat of zm_one_xgd (an extrapolated estimator as the input g_t of the first moment).

The docstring of ms_adam_one_v3 follows.

ms_adam_one_v3 (second round, lineage merge_strict, label strict): ONE Adam-type method for the 13 datasets.
Version 3 of ms_adam_one. Engine: _ms_one_v2.py, UNCHANGED (the file submitted with version 2; its docstring defines
every switch). Development method: every figure on the stage A datasets is a development result (protocol, A4.2).

ONE CHANGE FROM ms_adam_one_v2: the floor of the diagonal of the matrix second moment follows the dispersion psi of
the squared row norms,

    diag(V_hat) >= c_floor * (exact diagonal of the curvature at the table points),   c_floor = (1 + psi) / 2,

instead of the constant c_floor = 1/2 of adam_curv_psi and cc_curv_edge (psi = 0: the same floor; psi = 1: the
sampled matrix is never below the diagonal that the table knows exactly, at no charge). Reason: with heavy-tailed
row norms (psi near 1: w8a 0.95, shuttle 0.94, sensorless 0.99) the max(1024, 8 D) sampled rows of a feed miss
coordinates, the step on them is too long, and some seeds turn slow above a step threshold that comes early
(note paper/adam/notes/v2_merge_strict.md, E7, E10 to E15). psi is the statistic the method already uses for the
exponent (1 - psi/2) and for the importance share (psi/2). The diagonal shape has no such floor and is unchanged:
on rcv1, realsim and mnist this file runs the code path of version 2.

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
                     the loss), on max(1024, 8 D) sampled rows at the current iterate (D the side of the matrix),
                     full on the gauge subspace if (K-1) d <= 512 (edge form of the lineage cheapcurv: at most 2
                     class pairs per row), else A (x) B; beta2 = 0.5 per feed; fed at updates 0, 8, 16, 32, ...
                     and at least every half pass (charged: the residuals of the rows as gradients, the Gram
                     matrices as matrix passes); diagonal floored as said above;
             DIAGONAL otherwise (sparse data, or d > 4 b): the observed label, over the rows of the table (the
                     statistic sum_i (T_i o T_i)^T (x_i o x_i) / n_seen of adam_visit), fed at every update with
                     beta2 = 0.99; no charge (squared back-projection of the rows already loaded).
    W_{t+1} = W_t - c_t lr P(V_hat) m_hat_t
             MATRIX:   P = (V_hat + lam I)^(-p), p = 1 - psi/2 in [1/2, 1]; c_t <= 1 shortens the step to a
                       root-mean-square change of the logits of 1;
             DIAGONAL: P = 1 / (sqrt(V_hat) + eps_t) entrywise (p = 1/2, Adam's), eps_t = sqrt(mean of the
                       positive entries of V_hat) (Adam's eps, set relative to the present second moment); c_t = 1;
                       the step is projected on the gauge subspace 1^T S = 0.
    psi = 1 - (mean |x|^2)^2 / mean |x|^4, the dispersion of the squared row norms (prob.feature_stats: no charge).

ONE tuned hyperparameter: lr, log box centred on 0.1 (matrix shape) or 0.4 (diagonal shape: the centre of
adam_visit). Default rule: lr = 0.03 * 2^psi (matrix shape, the rule of adam_curv_psi) or 0.4 (diagonal shape, the
default of adam_visit).

What survives of Adam in the selected configurations (A5.1 b): the three recurrences, beta1 = 0.9, the bias
corrections. In the DIAGONAL shape also the exponent 1/2, a diagonal V fed at every update (beta2 = 0.99) and an
eps; what is not Adam's there: g_t (table estimator), the statistic S (per-sample second moment of the table, not
the square of g_t), eps relative, the gauge projection. In the MATRIX shape V is a matrix fed about twice per pass
with a memory of one feed (beta2 = 0.5), the exponent is between 1/2 and 1 (0.50 on sensorless, 0.52 on w8a, 0.94
on protein, 0.99 on codrna: near 1 the step is a subsampled Newton step on a table estimator with momentum), and
there is no eps. Plain minibatch Adam is the setting _ms_one_v2.ADAM of the switches (checked against adam.py:
note paper/adam/notes/v2_merge_strict.md, Section 4).

Constants, the same on every dataset: those of ms_adam_one_v2 (its file says whose they are and which were adjusted
on the stage A datasets). Added by this version, ADJUSTED WHILE LOOKING AT THESE DATASETS: the floor rule
(1 + psi) / 2, chosen after the constant floor 1 was seen to make w8a, shuttle and sensorless regular and to cost
one pass on codrna and phishing and to break protein (Kronecker shape); design seeds 0 to 7 only.

What the rule is expected to change, and what it is not (one run per seed, design seeds 0 to 3, note E12 to E14):
the seed-to-seed spread on w8a (step 0.092: 14.3 to 15.4 on four seeds, where version 2 has seeds at 28 to 98),
on shuttle (step 1.04: 5.5 to 6.5) and on sensorless (step 0.31: 16.7 to 20.0); it is NOT expected to change the
count, and it has a cost: the default rule lr = 0.03 * 2^psi is slower with it on the three datasets (w8a 19.7
against 18.7, shuttle 43 to 49 against 30, sensorless 66 to 75 against 38; two design seeds against the ten-seed
figure of version 2). codrna, ijcnn1, protein, seismic and connect4 keep the figures of version 2 at its steps.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _zm_one  # noqa: E402

DMAX_MULT = 4.0
FIXED = {"estimator": "lazy", "order": "strat", "second": "curv", "shape": "rule", "dmax_mult": DMAX_MULT,
         "exponent": "psi", "beta1": 0.9, "beta2": 0.5, "bias": True, "eps": 0.0, "damp": 0.0, "damp_kind": "sigma",
         "damp_rel": False, "rows": 1024, "rows_mult": 8.0, "rows0_mult": 4.0, "refresh_first": 8,
         "refresh_growth": 2.0, "refresh_cap": 0.5, "full_max": 512, "schedule": "const", "burn": 32, "burn_div": 4,
         "burn_lr": 1.0, "burn_mult": 3.0, "clip": 1.0, "clip_q": 1.0, "clip_norm": "sigma", "curv_rows": "fresh",
         "rrw": True, "gauge": True, "law_floor": 0.1, "law_lip": 1.0, "law_metric": "euclid", "diag_floor": 0.5,
         "imp_share": 0.5,
         # the curvature feed of the lineage cheapcurv (the switches of cc_curv_edge)
         "pairs": 2, "big_shape": "kron", "rows_dim": "matrix", "lazy_tol": 0.0, "blk_mult": 2.0,
         # the diagonal shape
         "diag_src": "table", "second_diag": "fisher", "exponent_diag": 0.5, "beta2_diag": 0.99, "eps_rel": 1.0,
         "imp_share_diag": 0.0,
         # ZM: the change of zm_one_xgd (diagonal shape only)
         "xg_diag": 0.9}


def _psi(prob):
    """psi = 1 - (mean |x|^2)^2 / mean |x|^4 (prob.feature_stats: no gradient charge)."""
    r2 = prob.feature_stats()[0]
    m1, m2 = float(r2.mean()), float((r2 * r2).mean())
    return 1.0 - m1 * m1 / m2 if m2 > 0 else 0.0


def _matrix_shape(prob):
    """The shape rule of the engine: a matrix second moment iff the data are dense and d <= 4 b."""
    return (not prob.sparse) and prob.d <= DMAX_MULT * prob.b


def _center(prob):
    return 0.1 if _matrix_shape(prob) else 0.4


def _default(prob):
    """Matrix shape: lr = 0.03 * 2^psi, psi = 1 - (mean |x|^2)^2 / mean |x|^4 (prob.feature_stats: no gradient
    charge); diagonal shape: lr = 0.4."""
    if not _matrix_shape(prob):
        return {"lr": 0.4}
    return {"lr": 0.03 * 2.0 ** _psi(prob)}


SPEC = {
    "name": "zm_one3_xgd",
    "hypers": {"lr": {"center": _center, "kind": "log"}},
    "fixed": dict(FIXED, diag_floor="(1 + psi) / 2"),
    "default": _default,
    "source": "second-round development method of the study (protocol, Amendments 4 to 6), merged by the lineage "
              "merge_strict from adam_curv_psi (design_adam_curv), cc_curv_edge (cheapcurv) and adam_visit "
              "(design_adam_sparse); Adam: Kingma and Ba, arXiv:1412.6980v9, Algorithm 1, page 2",
    "needs_dense": False,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    opts = dict(FIXED)
    if _matrix_shape(prob):
        opts["diag_floor"] = 0.5 * (1.0 + _psi(prob))      # the floor rule of this version
    return _zm_one.run_one(prob, cfg, seed, rec, opts)
