"""zm_curv_adan: adam_curv_psi (agent design_adam_curv, submission of 22:28) with Adan's extrapolation of the first
moment in the step (Xie et al., arXiv:2208.06677v5, Algorithm 1; b2a = 0.08, the paper's default): the step uses
mhat_t + 0.92 vhat_t, v the EMA of the differences g_t - g_{t-1} of the estimator, instead of mhat_t. Lineage zoo_momentum.
Label: broad (keeps both accumulators of Adam; the step multiplies m_t plus an EMA of estimator differences, not m_t).
Engine: _zm_curv.py (copy of _curv.py with the options "nest" and "adan"). Everything else, box and default: adam_curv_psi's.
Original docstring of adam_curv_psi follows.

adam_curv_psi (second round, development): Adam whose second moment is fed by curvature, with an exponent between
Adam's 1/2 and 1 set by the dispersion of the row norms. Engine: _curv.py (its docstring defines every switch). The
three recurrences of Adam (Kingma and Ba, arXiv:1412.6980, Algorithm 1) as this file sets them:

    m_t = 0.9 m_{t-1} + 0.1 g_t, bias-corrected            g_t: SAGA table estimator on a table that starts empty
                                                           (32 plain minibatch steps first), batches made of a
                                                           permutation part and an importance part
    V_k = 0.5 V_{k-1} + 0.5 S_k, bias-corrected            S_k: the model-label second moment of the per-sample
                                                           gradient (Fisher matrix = Hessian of the loss) on
                                                           sampled rows at the current iterate, as a matrix
                                                           (full on the gauge subspace if (K-1) d <= 512, else
                                                           A (x) B); fed at updates 0, 8, 16, 32, ... and at least
                                                           every half pass, not at every update
    W_{t+1} = W_t - c_t lr (V_hat_k + lam I)^(-p) m_hat_t  p = 1 - psi/2 in [1/2, 1], psi = 1 - (mean |x|^2)^2 /
                                                           mean |x|^4; no eps; c_t <= 1 shortens the step to a
                                                           root-mean-square change of the logits of 1

One tuned hyperparameter: lr (log box centred on 0.1). Default rule: lr = 0.03 * 2^psi.

Constants, the same on every dataset. From Adam: beta1 = 0.9, bias corrections, the exponent 1/2 at one end of the
rule. Chosen during the development on the stage A datasets (so adjusted while looking at them): the rule p = 1 -
psi/2 itself (after the registered sweeps of the fixed exponents 1, 3/4 and 1/2); beta2 = 0.5 per refresh; refresh at
updates 0, 8, 16, 32, ... (growth 2) and at least every half pass; 1024 curvature rows or 8 per dimension of the
matrix (4 times as many at update 0); full matrix up to dimension 512; clipping radius 1; burn-in of min(32, n/(4b))
steps with step min(1, 3 lr); importance share of the batch 0.5 psi; floor 0.1 and curvature offset 1 of the
sampling law; floor of the diagonal of V at 0.5 times the exact table diagonal; no damping (0.003 to 0.03 tried and
removed). The centre of the box, 0.1, and the default rule were chosen on the same runs.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _zm_curv as _curv  # noqa: E402

FIXED = {"estimator": "lazy", "order": "strat", "second": "curv", "shape": "auto", "exponent": "psi",
         "beta1": 0.9, "beta2": 0.5, "bias": True, "eps": 0.0, "damp": 0.0, "damp_kind": "sigma", "damp_rel": False,
         "rows": 1024, "rows_mult": 8.0, "rows0_mult": 4.0, "refresh_first": 8, "refresh_growth": 2.0,
         "refresh_cap": 0.5, "full_max": 512, "schedule": "const", "burn": 32, "burn_div": 4, "burn_lr": 1.0,
         "burn_mult": 3.0, "clip": 1.0, "clip_q": 1.0, "clip_norm": "sigma", "curv_rows": "fresh", "rrw": True,
         "gauge": True, "law_floor": 0.1, "law_lip": 1.0, "law_metric": "euclid", "diag_floor": 0.5,
         "imp_share": 0.5, "adan": 0.08}


def _default(prob):
    """lr = 0.03 * 2^psi, psi = 1 - (mean |x|^2)^2 / mean |x|^4 (prob.feature_stats: no gradient charge)."""
    r2 = prob.feature_stats()[0]
    m1, m2 = float(r2.mean()), float((r2 * r2).mean())
    psi = 1.0 - m1 * m1 / m2 if m2 > 0 else 0.0
    return {"lr": 0.03 * 2.0 ** psi}


SPEC = {
    "name": "zm_curv_adan",
    "hypers": {"lr": {"center": 0.1, "kind": "log"}},
    "fixed": FIXED,
    "default": _default,
    "source": "second-round development method of the study (protocol, Amendments 4 and 5); Adam: Kingma and Ba, "
              "arXiv:1412.6980v9, Algorithm 1, page 2",
    "needs_dense": True,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _curv.run_curv(prob, cfg, seed, rec, FIXED)
