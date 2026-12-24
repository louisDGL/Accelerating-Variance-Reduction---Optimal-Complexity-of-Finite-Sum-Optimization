"""cc_curv_p4 (lineage cheapcurv, CONTROL, not a submission): cc_curv_edge with pairs = 4 instead of 2. Docstring of cc_curv_edge:

cc_curv_edge (second round, lineage cheapcurv, development): `adam_curv_psi` of the lineage design_adam_curv with
ONE change, the way the curvature matrix of the second moment is built for K > 2 classes (the "edge form"). Engine:
_cc_curv.py (its docstring defines every switch; with the new switches at their defaults it is `_curv.py`, same
iterates, checked). For K = 2 this method is `adam_curv_psi` (same iterates): the edge form has then one pair.

The three recurrences of Adam (Kingma and Ba, arXiv:1412.6980, Algorithm 1) as this file sets them:

    m_t = 0.9 m_{t-1} + 0.1 g_t, bias-corrected            g_t: SAGA table estimator on a table that starts empty
                                                           (32 plain minibatch steps first), batches made of a
                                                           permutation part and an importance part
    V_k = 0.5 V_{k-1} + 0.5 S_k, bias-corrected            S_k: the model-label second moment of the per-sample
                                                           gradient (Fisher matrix = Hessian of the loss) on
                                                           sampled rows at the current iterate, as a matrix (full on
                                                           the gauge subspace if (K-1) d <= 512, else A (x) B); fed
                                                           at updates 0, 8, 16, 32, ... and at least every half
                                                           pass, not at every update
    W_{t+1} = W_t - c_t lr (V_hat_k + lam I)^(-p) m_hat_t  p = 1 - psi/2 in [1/2, 1], psi = 1 - (mean |x|^2)^2 /
                                                           mean |x|^4; no eps; c_t <= 1 shortens the step to a
                                                           root-mean-square change of the logits of 1

What survives of Adam (protocol A5.1 b): the three recurrences, beta1 = 0.9 and both bias corrections. Not Adam's:
V is a matrix fed by curvature about twice per pass (not the squared gradient at every update), its memory is 0.5 per
feed, the exponent is 1/2 only where the row norms are fully dispersed (0.50 on sensorless, 0.53 on shuttle, 0.94 on
protein and mnist, 0.99 on codrna), g_t is a table estimator. Plain minibatch Adam is the constant `_cc_curv.ADAM`
of the engine (same iterates as adam/bench/methods/adam.py: work/check.py of the lineage).

THE CHANGE (switch pairs = 2). For one row, diag(p) - p p^T = sum over the pairs of classes a < c of
p_a p_c (e_a - e_c)(e_a - e_c)^T (exact). `adam_curv_psi` builds the full matrix S_k with K (K-1)/2 weighted Gram
matrices on all the s curvature rows (55 for K = 11): K (K-1)/2 * s/n matrix passes per feed. Here every curvature row
keeps at most 2 pairs in expectation, by thresholded sampling (pair kept with probability min(1, u/theta), u = p_a
p_c, theta = half the sum of the u of the row; weight max(u, theta): unbiased, positive weights, so S_k stays
positive semi-definite), and the Gram matrix of a pair is computed on the rows that kept it: at most 2 s/n matrix
passes per feed, charged by prob.weighted_gram itself. The number of curvature rows s is unchanged.

One tuned hyperparameter: lr (log box centred on 0.1). Default rule: lr = 0.03 * 2^psi. Both as `adam_curv_psi`.

Constants, the same on every dataset: those of `adam_curv_psi` (see its file; chosen by its author during the
development on the stage A datasets), and pairs = 2, chosen by this lineage on sensorless and shuttle, seeds 0 to
5, among 1, 2, 3, 4 (so adjusted while looking at these datasets).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _cc_curv  # noqa: E402

FIXED = {"estimator": "lazy", "order": "strat", "second": "curv", "shape": "auto", "exponent": "psi",
         "beta1": 0.9, "beta2": 0.5, "bias": True, "eps": 0.0, "damp": 0.0, "damp_kind": "sigma", "damp_rel": False,
         "rows": 1024, "rows_mult": 8.0, "rows0_mult": 4.0, "refresh_first": 8, "refresh_growth": 2.0,
         "refresh_cap": 0.5, "full_max": 512, "schedule": "const", "burn": 32, "burn_div": 4, "burn_lr": 1.0,
         "burn_mult": 3.0, "clip": 1.0, "clip_q": 1.0, "clip_norm": "sigma", "curv_rows": "fresh", "rrw": True,
         "gauge": True, "law_floor": 0.1, "law_lip": 1.0, "law_metric": "euclid", "diag_floor": 0.5,
         "imp_share": 0.5,
         "pairs": 4, "big_shape": "kron", "rows_dim": "matrix", "lazy_tol": 0.0, "blk_mult": 2.0}


def _default(prob):
    """lr = 0.03 * 2^psi, psi = 1 - (mean |x|^2)^2 / mean |x|^4 (prob.feature_stats: no gradient charge)."""
    r2 = prob.feature_stats()[0]
    m1, m2 = float(r2.mean()), float((r2 * r2).mean())
    psi = 1.0 - m1 * m1 / m2 if m2 > 0 else 0.0
    return {"lr": 0.03 * 2.0 ** psi}


SPEC = {
    "name": "cc_curv_p4",
    "hypers": {"lr": {"center": 0.1, "kind": "log"}},
    "fixed": FIXED,
    "default": _default,
    "source": "second-round development method of the study (protocol, Amendments 4 to 6), built on adam_curv_psi "
              "of the lineage design_adam_curv; Adam: Kingma and Ba, arXiv:1412.6980v9, Algorithm 1, page 2",
    "needs_dense": True,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _cc_curv.run_curv(prob, cfg, seed, rec, FIXED)
