"""smp_curv_vis (second round, lineage "sampling", development): the method adam_curv_psi of design_adam_curv
(submission 1223-222842; every option, constant, box and default rule of that file is kept) with TWO changes, both
in the law that draws the minibatch (module _smp_law.BatchLaw, law "mix", score "curv"):

  1. weights "visit" instead of the exactly unbiased ones: a draw of a row NOT yet visited in the running pass is
     weighted by 1/(n Q_j), Q_j = ((b - b_imp)/b)/u + (b_imp/b) p_j (u = rows not yet visited), as in adam_curv_psi;
     a draw of a row ALREADY visited in the pass is weighted by 0 (it only refreshes the table), where
     adam_curv_psi weights it by b/(n b_imp p_j), which can be as large as b/(b_imp floor). The estimator is then
     unbiased for the unvisited part of the table-mean correction and drops the visited part: biased, as the visit
     weight of a reshuffled table is, with bounded weights.
  2. floor of the importance law 0.03 instead of 0.1: p_i = 0.97 s_i / sum(s) + 0.03 / n.

Unchanged: b_imp = round(b * 0.5 * psi), psi = 1 - (mean |x|^2)^2 / mean |x|^4; s_i = (kappa_i + mean kappa) |x_i|^2,
kappa_i = 1 - |p_i|^2 at the table point of row i; b - b_imp rows from a fresh permutation per pass.
Both changes were chosen on the stage A datasets (tuning seeds 0 to 7 on w8a and sensorless, 0 to 3 elsewhere; note
paper/adam/notes/v2_sampling.md, Sections 3.2 and 3.3): ADJUSTED ON THESE DATASETS. On those runs the change lowers
w8a, sensorless and protein and raises ijcnn1, connect4 and shuttle by a fraction of a pass.

Adam's three recurrences as this file sets them (identical to adam_curv_psi; engine _smp_curv.py = _curv.py with
the batch law delegated to _smp_law.py; the engine with the setting _smp_curv.ADAM is plain minibatch Adam):
    m_t = 0.9 m_{t-1} + 0.1 g_t, bias-corrected            g_t: SAGA table estimator, table that starts empty
    V_k = 0.5 V_{k-1} + 0.5 S_k, bias-corrected            S_k: model-label second moment of the per-sample gradient
                                                           (= Hessian of the loss), a matrix, fed at updates 0, 8,
                                                           16, 32, ... and at least every half pass
    W_{t+1} = W_t - c_t lr (V_hat_k + lam I)^(-p) m_hat_t  p = 1 - psi/2; clipping factor c_t <= 1
Which recurrences survive: all three; the exponent is not one half (between 1/2 and 1), V is a matrix fed about
twice per pass, not at every update. With p near 1 the method is in substance a subsampled Newton method with a
SAGA table (the statement of design_adam_curv, which holds here unchanged).

One tuned hyperparameter: lr (log box centred on 0.1). Default rule: lr = 0.03 * 2^psi (that of adam_curv_psi).
Charged: one gradient per distinct row of each batch, one per curvature row, the Gram matrices as matrix passes
(as _curv.py). Two new files are loaded: the engine _smp_curv.py and the helper _smp_law.py that it imports.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _smp_curv  # noqa: E402

LAW = {"law": "mix", "score": "curv", "weights": "visit", "share": 0.5, "share_rule": "psi", "floor": 0.03,
       "lip": 1.0, "power": 1.0}
FIXED = {"estimator": "lazy", "order": "law", "law": LAW, "second": "curv", "shape": "auto", "exponent": "psi",
         "beta1": 0.9, "beta2": 0.5, "bias": True, "eps": 0.0, "damp": 0.0, "damp_kind": "sigma", "damp_rel": False,
         "rows": 1024, "rows_mult": 8.0, "rows0_mult": 4.0, "refresh_first": 8, "refresh_growth": 2.0,
         "refresh_cap": 0.5, "full_max": 512, "schedule": "const", "burn": 32, "burn_div": 4, "burn_lr": 1.0,
         "burn_mult": 3.0, "clip": 1.0, "clip_q": 1.0, "clip_norm": "sigma", "curv_rows": "fresh", "rrw": True,
         "gauge": True, "law_floor": 0.1, "law_lip": 1.0, "law_metric": "euclid", "diag_floor": 0.5,
         "imp_share": 0.5}


def _default(prob):
    """lr = 0.03 * 2^psi, psi = 1 - (mean |x|^2)^2 / mean |x|^4 (prob.feature_stats: no gradient charge)."""
    r2 = prob.feature_stats()[0]
    m1, m2 = float(r2.mean()), float((r2 * r2).mean())
    psi = 1.0 - m1 * m1 / m2 if m2 > 0 else 0.0
    return {"lr": 0.03 * 2.0 ** psi}


SPEC = {
    "name": "smp_curv_vis",
    "hypers": {"lr": {"center": 0.1, "kind": "log"}},
    "fixed": FIXED,
    "default": _default,
    "source": "second-round development method of the study: adam_curv_psi (design_adam_curv) with the batch law "
              "of the lineage sampling (paper/adam/notes/v2_sampling.md); Adam: Kingma and Ba, arXiv:1412.6980v9, "
              "Algorithm 1, page 2 (as read for adam.py)",
    "needs_dense": True,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _smp_curv.run_curv(prob, cfg, seed, rec, FIXED)
