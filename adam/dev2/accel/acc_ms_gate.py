"""acc_ms_gate (second round, lineage accel, label strict): the method ms_adam_one_v2 of the lineage merge_strict
with ONE change, in its MATRIX shape only: the gate of the lineage accel on the first moment.

    Y_t = W_t - beta1 S_{t-1}              the estimator g_t is evaluated at this look-ahead point (S_{t-1}: the last
                                           step; Y_t = W_t right after a restart and during the burn-in)
    if <g_t, S_{t-1}> < 0:  m_{t-1} <- 0   the table estimator says that the last displacement went uphill
    m_t = 0.9 m_{t-1} + 0.1 g_t            bias-corrected until the first restart, not afterwards
  and the default rule of the matrix shape is lr = 0.09 * 2^psi instead of 0.03 * 2^psi.
The diagonal shape (sparse data, d > 4 b) is ms_adam_one_v2 unchanged: on the diagonal design the same gate hurts
(note paper/adam/notes/v2_accel.md, Section 2.1). Engine: _acc_ms_gate.py = _ms_one_v2.py plus the switch "gate"
(off: _ms_one_v2.py, checked numerically). The gate has no constant and charges nothing; it is the gradient test of
adaptive restart (O'Donoghue and Candes) applied to the table estimator, with Nesterov's look-ahead in the form of
Sutskever et al. Which of Adam's recurrences survive: those of ms_adam_one_v2 (below), with this said plainly: in
the matrix shape the first moment is reset about every 5 to 25 updates on the datasets measured, so its memory
is much shorter than 1/(1 - beta1) = 10 updates suggests for long stretches, and after a reset the step is
(1 - beta1) = 0.1 of a full step; the method is "ms_adam_one_v2 with a gated first moment".
Evidence before this file was written: the same gate on adam_curv_psi (file acc_curv_rst, measured by the
evaluator on 10 dense datasets: lower than adam_curv_psi on 8, higher on connect4 and sensorless). The factor 3 of
the default rule and the decision to keep the gate are ADJUSTED ON THESE DATASETS (screens on seeds 0 and 1 of w8a,
protein, phishing, mushrooms, shuttle). The gate was NOT run on the edge form of the curvature before submission.
What follows is the docstring of ms_adam_one_v2, which describes everything else.

ms_adam_one_v2 (second round, lineage merge_strict, label strict): ONE Adam-type method for the 13 datasets.
Version 2 of ms_adam_one. Engine: _ms_one_v2.py = the engine _cc_curv.py of the lineage cheapcurv (itself _curv.py of
design_adam_curv with the edge form of the curvature feed) with the table diagonal of _tas.py (design_adam_sparse)
added by this lineage; its docstring defines every switch. Development method: every figure on the stage A datasets
is a development result (protocol, A4.2).

CHANGES FROM ms_adam_one (version 1), two:
  (1) matrix shape, K > 2: the curvature term is built in the EDGE FORM of the lineage cheapcurv (at most 2 class
      pairs per curvature row, by thresholded sampling: unbiased, positive semi-definite), which charges at most
      2 s/n matrix passes per feed instead of K (K-1)/2 * s/n. With it the matrix shape of this file is the method
      cc_curv_edge of that lineage (same switches).
  (2) diagonal shape: eps_rel = 1 (the centre of adam_visit's box, not adjusted by this lineage) instead of 4.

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
                     full on the gauge subspace if (K-1) d <= 512 (edge form, see above), else A (x) B;
                     beta2 = 0.5 per feed; fed at updates 0, 8, 16, 32, ... and at least every half pass
                     (charged: the residuals of the rows as gradients, the Gram matrices as matrix passes);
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
adam_visit). Default rule: lr = 0.03 * 2^psi IN ms_adam_one_v2, HERE 0.09 * 2^psi (matrix shape) or 0.4 (diagonal shape, the
default of adam_visit).

What survives of Adam in the selected configurations (A5.1 b): the three recurrences, beta1 = 0.9, the bias
corrections. In the DIAGONAL shape also the exponent 1/2, a diagonal V fed at every update (beta2 = 0.99) and an
eps; what is not Adam's there: g_t (table estimator), the statistic S (per-sample second moment of the table, not
the square of g_t), eps relative, the gauge projection. In the MATRIX shape V is a matrix fed about twice per pass
with a memory of one feed (beta2 = 0.5), the exponent is between 1/2 and 1 (0.50 on sensorless, 0.52 on w8a, 0.94
on protein, 0.99 on codrna: near 1 the step is a subsampled Newton step on a table estimator with momentum), and
there is no eps. Plain minibatch Adam is the setting _ms_one_v2.ADAM of the switches (checked against adam.py:
note paper/adam/notes/v2_merge_strict.md, Section 4).

Constants, the same on every dataset. Those of adam_curv_psi (its file lists them and says which were adjusted on
the stage A datasets: the rule p = 1 - psi/2, beta2 = 0.5 per feed, the feed schedule, 1024 rows or 8 per dimension,
full matrix up to dimension 512, clipping radius 1, burn-in of min(32, n/(4b)) steps with step min(1, 3 lr),
importance share psi/2, the floors), of cc_curv_edge (pairs = 2, chosen by the lineage cheapcurv on sensorless and
shuttle) and of adam_visit (beta2 = 0.99: adjusted on these datasets; eps_rel = 1, lr centre and default 0.4: its
box centre). Added by this lineage, ADJUSTED WHILE LOOKING AT THESE DATASETS: the threshold d <= 4 b of the shape
rule (any value between 2.8 b and 6.1 b gives the same shapes on the 13 datasets: protein, d = 356, is the largest
matrix case and mnist, d = 784, the smallest dense diagonal case; the matrix shape of adam_curv_psi needs 108 passes
+ matrix passes on mnist and the diagonal shape fails on protein); no importance rows in the diagonal shape (with
7 importance rows of 128 the weights of the rows already visited are at least 18 and the diagonal shape diverges
on mnist, design seeds 0 and 1); the burn-in also in the diagonal shape (worth half a pass on rcv1).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _acc_ms_gate  # noqa: E402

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
         # the gate of the lineage accel (matrix shape only)
         "gate": True}


def _matrix_shape(prob):
    """The shape rule of the engine: a matrix second moment iff the data are dense and d <= 4 b."""
    return (not prob.sparse) and prob.d <= DMAX_MULT * prob.b


def _center(prob):
    return 0.1 if _matrix_shape(prob) else 0.4


def _default(prob):
    """Matrix shape: lr = 0.09 * 2^psi (three times the rule of ms_adam_one_v2: the gate takes a larger step), psi = 1 - (mean |x|^2)^2 / mean |x|^4 (prob.feature_stats: no gradient
    charge); diagonal shape: lr = 0.4."""
    if not _matrix_shape(prob):
        return {"lr": 0.4}
    r2 = prob.feature_stats()[0]
    m1, m2 = float(r2.mean()), float((r2 * r2).mean())
    psi = 1.0 - m1 * m1 / m2 if m2 > 0 else 0.0
    return {"lr": 0.09 * 2.0 ** psi}


SPEC = {
    "name": "acc_ms_gate",
    "hypers": {"lr": {"center": _center, "kind": "log"}},
    "fixed": FIXED,
    "default": _default,
    "source": "lineage accel (paper/adam/notes/v2_accel.md): the gate on the first moment, added to the method "
              "ms_adam_one_v2 of the lineage merge_strict, itself: "
              "second-round development method of the study (protocol, Amendments 4 to 6), merged by the lineage "
              "merge_strict from adam_curv_psi (design_adam_curv), cc_curv_edge (cheapcurv) and adam_visit "
              "(design_adam_sparse); Adam: Kingma and Ba, arXiv:1412.6980v9, Algorithm 1, page 2",
    "needs_dense": False,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _acc_ms_gate.run_one(prob, cfg, seed, rec, FIXED)
