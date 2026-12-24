"""cc_curv_dev6 (lineage cheapcurv, development file, not a submission): cc_curv_rows2 on the engine _cc_curv_v6.py; cfg keys
starting with "_" override the switches. Docstring of cc_curv_rows2:

cc_curv_rows2 (second round, lineage cheapcurv, development): `cc_curv_edge` (itself `adam_curv_psi` of the lineage
design_adam_curv with the edge form of the curvature matrix) with ONE more change: the number of curvature rows per
feed of the second moment follows the dispersion of the row norms. Engine: _cc_curv_v6.py (its docstring defines
every switch).

The three recurrences of Adam (Kingma and Ba, arXiv:1412.6980, Algorithm 1) as this file sets them:

    m_t = 0.9 m_{t-1} + 0.1 g_t, bias-corrected            g_t: SAGA table estimator on a table that starts empty
                                                           (32 plain minibatch steps first), batches made of a
                                                           permutation part and an importance part
    V_k = 0.5 V_{k-1} + 0.5 S_k, bias-corrected            S_k: the model-label second moment of the per-sample
                                                           gradient (Fisher matrix = Hessian of the loss) on
                                                           s sampled rows at the current iterate, as a matrix (full
                                                           on the gauge subspace if (K-1) d <= 512, built in the
                                                           edge form with at most 2 class pairs per row; else
                                                           A (x) B); fed at updates 0, 8, 16, 32, ... and at least
                                                           every half pass, not at every update
    W_{t+1} = W_t - c_t lr (V_hat_k + lam I)^(-p) m_hat_t  p = 1 - psi/2 in [1/2, 1], psi = 1 - (mean |x|^2)^2 /
                                                           mean |x|^4; no eps; c_t <= 1 shortens the step to a
                                                           root-mean-square change of the logits of 1

What survives of Adam (protocol A5.1 b): the three recurrences, beta1 = 0.9 and both bias corrections. Not Adam's:
V is a matrix fed by curvature about twice per pass (not the squared gradient at every update), its memory is 0.5 per
feed, the exponent is 1/2 only where the row norms are fully dispersed, g_t is a table estimator. Plain minibatch
Adam is the constant `_cc_curv_v6.ADAM` of the engine.

THE CHANGE with respect to `cc_curv_edge`: s = max(1024, 2 * 4^psi * D) curvature rows per feed (D the side of the
matrix estimated: (K-1) d, or d for the Kronecker pair; 4 times as many at update 0, as before), instead of
max(1024, 8 D): the floor of 1024 rows is kept, and the rows per dimension go from 8 where the squared row norms are
fully dispersed (psi = 1) down to 2 where the rows have the same norm (psi = 0). On the stage A datasets this changes
protein (1024 rows instead of 2848), connect4 (about 1140 instead of 2016), mnist (about 1850 instead of 6272), and by less than
7 % w8a and sensorless. The rule was FITTED on the stage A datasets (one run per seed, seeds 0 to 7, note of the
lineage, Section 4): 2 rows per dimension are enough on the datasets with psi <= 0.65, 4 are too few on those with
psi >= 0.94, and fewer than 1024 rows cost seeds on mushrooms (a first rule without the floor, `cc_curv_rows`,
measured in the lineage's own copy only: protein 10.05, mushrooms 10.85 with four slow seeds of ten).

One tuned hyperparameter: lr (log box centred on 0.1). Default rule: lr = 0.03 * 2^psi. Both as `adam_curv_psi`.
Every other constant: as `cc_curv_edge`.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _cc_curv_v6  # noqa: E402

FIXED = {"estimator": "lazy", "order": "strat", "second": "curv", "shape": "auto", "exponent": "psi",
         "beta1": 0.9, "beta2": 0.5, "bias": True, "eps": 0.0, "damp": 0.0, "damp_kind": "sigma", "damp_rel": False,
         "rows": 1024, "rows_mult": 2.0, "mult_psi": 4.0, "rows0_mult": 4.0, "refresh_first": 8,
         "refresh_growth": 2.0,
         "refresh_cap": 0.5, "full_max": 512, "schedule": "const", "burn": 32, "burn_div": 4, "burn_lr": 1.0,
         "burn_mult": 3.0, "clip": 1.0, "clip_q": 1.0, "clip_norm": "sigma", "curv_rows": "fresh", "rrw": True,
         "gauge": True, "law_floor": 0.1, "law_lip": 1.0, "law_metric": "euclid", "diag_floor": 0.5,
         "imp_share": 0.5,
         "pairs": 2, "big_shape": "kron", "rows_dim": "matrix", "lazy_tol": 0.0, "blk_mult": 2.0, "rows_psi": 0.0, "rm_t0": 0.0, "rm_lr1": 1.0}


def _default(prob):
    """lr = 0.03 * 2^psi, psi = 1 - (mean |x|^2)^2 / mean |x|^4 (prob.feature_stats: no gradient charge)."""
    r2 = prob.feature_stats()[0]
    m1, m2 = float(r2.mean()), float((r2 * r2).mean())
    psi = 1.0 - m1 * m1 / m2 if m2 > 0 else 0.0
    return {"lr": 0.03 * 2.0 ** psi}


SPEC = {
    "name": "cc_curv_dev6",
    "hypers": {"lr": {"center": 0.1, "kind": "log"}},
    "fixed": FIXED,
    "default": _default,
    "source": "second-round development method of the study (protocol, Amendments 4 to 6), built on adam_curv_psi "
              "of the lineage design_adam_curv; Adam: Kingma and Ba, arXiv:1412.6980v9, Algorithm 1, page 2",
    "needs_dense": True,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _cc_curv_v6.run_curv(prob, cfg, seed, rec, FIXED)
