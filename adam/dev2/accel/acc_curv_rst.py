"""acc_curv_rst: adam_curv_psi (agent design_adam_curv) with the momentum law of the lineage accel: Nesterov's
look-ahead and a restart of the first moment decided by the table estimator. Second-round development method
(protocol, Amendments 4 to 6); LABEL: strict. Engine: _acc_curv.py, a copy of the engine _curv.py of
design_adam_curv with added switches (all off: _curv.py; checked numerically, note paper/adam/notes/v2_accel.md,
Section 1). Everything that is not said here is adam_curv_psi: read its docstring and the note
paper/adam/notes/v2_design_adam_curv.md (estimator, batch law, matrix second moment, exponent rule, clipping).

    Y_t = W_t - beta1 S_{t-1}                       the look-ahead point (S_{t-1}: the last step; W_t after a restart)
    g_t = the table estimator of adam_curv_psi, evaluated at Y_t (the table stores the residuals at Y_t)
    if <g_t, S_{t-1}> < 0:  m_{t-1} <- 0            restart: the estimator says the last displacement went uphill
    m_t = beta1 m_{t-1} + (1 - beta1) g_t           beta1 = 0.9; bias correction 1/(1 - beta1^t) until the first
                                                    restart, none afterwards
    V, the exponent p = 1 - psi/2, the clipping and the step W_{t+1} = W_t - eta_t c_t (V^ + lam I)^(-p) m^_t:
    those of adam_curv_psi, unchanged.

Which of Adam's recurrences survive: the three of adam_curv_psi (first moment with beta1 = 0.9, matrix second
moment with beta2 = 0.5 per refresh, step with the exponent p). Changed by this file: (1) where g_t is evaluated
(the look-ahead point, Nesterov's method in the form of Sutskever et al., not the iterate); (2) the first moment is
set to zero whenever <g_t, S_{t-1}> < 0, the gradient test of the adaptive restart of O'Donoghue and Candes applied
to the table estimator; after a restart m_t = (1 - beta1) g_t, a step ten times shorter than a full one. On the
datasets screened the test fires often (every 5 to 150 updates): it acts as a gate on the momentum, not as a rare
safeguard, and the selected step is 2 to 4 times larger than that of adam_curv_psi. The method should be called
"adam_curv_psi with a gated first moment", not "Adam".
Tuned (one): lr, the box of adam_curv_psi (centre 0.1). Default rule: lr = 0.09 * 2^psi, three times the rule of
adam_curv_psi (0.03 * 2^psi): on the screens the best step with the gate is 2 to 4 times that of adam_curv_psi
(w8a 0.18 against 0.046, phishing 0.18 against 0.046, mushrooms 1.23 against 0.62, shuttle 2.5 against 1.23, seeds
0 and 1). The factor 3 is ADJUSTED ON THESE DATASETS.
Constants added: none (beta1 = 0.9 is Adam's default and adam_curv_psi's; the restart has no threshold).
Design decisions: screens on the tuning seeds 0 and 1 of w8a, phishing, mushrooms, shuttle (note, Section 3):
ADJUSTED ON THESE DATASETS in the sense that the device was kept because it lowered w8a, phishing and mushrooms
there (shuttle: slightly worse).
Charged: as adam_curv_psi (the look-ahead and the test cost no gradient). Memory: one more K x d array.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _acc_curv  # noqa: E402

FIXED = {"estimator": "lazy", "order": "strat", "second": "curv", "shape": "auto", "exponent": "psi",
         "beta1": 0.9, "beta2": 0.5, "bias": True, "eps": 0.0, "damp": 0.0, "damp_kind": "sigma", "damp_rel": False,
         "rows": 1024, "rows_mult": 8.0, "rows0_mult": 4.0, "refresh_first": 8, "refresh_growth": 2.0,
         "refresh_cap": 0.5, "full_max": 512, "schedule": "const", "burn": 32, "burn_div": 4, "burn_lr": 1.0,
         "burn_mult": 3.0, "clip": 1.0, "clip_q": 1.0, "clip_norm": "sigma", "curv_rows": "fresh", "rrw": True,
         "gauge": True, "law_floor": 0.1, "law_lip": 1.0, "law_metric": "euclid", "diag_floor": 0.5,
         "imp_share": 0.5,
         "nag": True, "couple": True, "beta_ref": 0.9, "blaw": "const", "beta_max": 0.99, "restart": "est",
         "anchor": 0.0}


def _default(prob):
    """lr = 0.09 * 2^psi, psi = 1 - (mean |x|^2)^2 / mean |x|^4 (prob.feature_stats: no gradient charge): three
    times the default rule of adam_curv_psi (see the docstring)."""
    r2 = prob.feature_stats()[0]
    m1, m2 = float(r2.mean()), float((r2 * r2).mean())
    psi = 1.0 - m1 * m1 / m2 if m2 > 0 else 0.0
    return {"lr": 0.09 * 2.0 ** psi}


SPEC = {
    "name": "acc_curv_rst",
    "hypers": {"lr": {"center": 0.1, "kind": "log"}},
    "fixed": FIXED,
    "default": _default,
    "source": "second-round development method of the study, lineage accel (paper/adam/notes/v2_accel.md), on the "
              "method adam_curv_psi of design_adam_curv (paper/adam/notes/v2_design_adam_curv.md); Adam: Kingma and "
              "Ba, arXiv:1412.6980v9, Algorithm 1, page 2 (as read for adam.py)",
    "needs_dense": True,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _acc_curv.run_curv(prob, cfg, seed, rec, FIXED)
