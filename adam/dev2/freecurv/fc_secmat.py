"""fc_secmat: Adam with a secant-fed matrix second moment, at zero matrix passes (lineage freecurv).
Label: STRICT, with the qualifications below. Every figure on the stage A datasets is a development result.
Note: paper/adam/notes/v2_freecurv.md. Engine: _fc_sec.py (switch second = "secmat"; _fc_sec.PLAIN is adam.py).

    g_t = Gbar_t + lam W_t + rho_t y_t,   y_t = (1/|B_t|) sum_{i in B_t} (r_i(W_t) - T_i) x_i^T      [changed]
    m_t = beta1 m_{t-1} + (1 - beta1) g_t,                      beta1 = 0.9                          [Adam's]
    V_t = beta2 V_{t-1} + (1 - beta2) S_t,  S_t = |B_t| vec(y_t) vec(y_t)^T,  beta2 = 1 - b/(2n)     [changed: S_t, shape]
    W_{t+1} = W_t - lr * gauge( P(V_t) m^_t ),   P(V) = ( C/sigma + (lam + delta) I )^{-1}           [changed: P]
with two auxiliary exponential averages of the same beta2, mu_t (of y_t) and sigma_t (of <y_t, W_t - Wc_t>, Wc the
mean iterate of the previous pass), C = V^ - b mu^ mu^^T, delta = eps_rel tr(C/sigma^)/min(D, k_t).
The table (n x K residuals) is filled at W_0 (one pass, charged); batches: a fresh permutation per pass; rho_t: the
visit weight of adam_visit (agent design_adam_sparse).

Which of Adam's recurrences survive: the first moment (beta1 = 0.9, bias-corrected) and the second-moment recurrence
V_t = beta2 V_{t-1} + (1 - beta2) S_t. NOT Adam's: S_t is the outer product of the table correction (a secant
statistic), not the square of g_t; V is a matrix; it enters with exponent ONE (not one half), centred by mu and
normalised by the scalar sigma; the step is constant. The method must not be called Adam without these words.

Tuned (two): lr and eps_rel. Default rule: the centre of the box, a constant. Constants: beta1 = 0.9 (Adam's
default); memory of the second moment 2 passes; inverse refreshed 8 times per pass; FULL_MAX = 1300.
Charged: one pass for the table, then |B_t| gradients per update. No matrix pass: the statistic is the outer
product of a vector the estimator has already computed; no row of the data is touched for it.
Dense data with d <= 1300 only (needs_dense; larger d raises).
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _fc_sec  # noqa: E402

FIXED = {"est": "visit", "init": "full", "order": "rr", "second": "secmat", "expo": 1.0, "beta1": 0.9,
         "bias": True, "vmax": False, "eps": 0.0, "gauge": True, "sched": "geo", "rho_pow": 1.0, "accel": None,
         "mem_passes": 2.0, "center": True}

SPEC = {
    "name": "fc_secmat",
    "hypers": {"lr": {"center": 0.5, "kind": "log"}, "eps_rel": {"center": 0.1, "kind": "log"}},
    "fixed": FIXED,
    "default": lambda prob: {"lr": 0.5, "eps_rel": 0.1},
    "source": "second round of the Adam study, paper/adam/notes/v2_freecurv.md; Adam: Kingma and Ba, "
              "arXiv:1412.6980v9, Algorithm 1 (as read for adam.py); visit weights: adam_visit, "
              "paper/adam/notes/v2_design_adam_sparse.md",
    "needs_dense": True,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _fc_sec.run_fc(prob, cfg, seed, rec, SPEC["fixed"])
