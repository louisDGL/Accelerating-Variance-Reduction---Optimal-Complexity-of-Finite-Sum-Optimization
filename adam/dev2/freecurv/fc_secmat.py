"""fc_secmat: Adam with a secant-fed matrix second moment, at zero matrix passes (lineage freecurv).
Label: STRICT in form, with the qualifications below. NOT SUBMITTED to the evaluator: on seed 0 it is below the
target on no dataset (note paper/adam/notes/v2_freecurv.md, Section 6.4). Kept as a module for whoever wants the
statistic. Every figure on the stage A datasets is a development result.
Engine: _fc_sec.py (switch second = "secmat"; _fc_sec.PLAIN is adam.py to the last bit).

    g_t = Gbar_t + lam W_t + rho_t y_t,   y_t = (1/|B_t|) sum_{i in B_t} (r_i(W_t) - T_i) x_i^T      [changed]
    m_t = beta1 m_{t-1} + (1 - beta1) g_t,                      beta1 = 0.9                          [Adam's]
    V_t = beta2 V_{t-1} + (1 - beta2) S_t,   S_t = (|B_t|/2) vec(y_t - y_{t-1}) vec(y_t - y_{t-1})^T  [changed: S_t, shape]
    sigma_t = beta2 sigma_{t-1} + (1 - beta2) <y_t, W_t - Wc_t>        (auxiliary scalar; Wc: mean iterate of the previous pass)
    W_{t+1} = W_t - lr * gauge( P(V_t) m^_t ),   P(V) = ( V^/sigma^ + (lam + eps_rel tr(V^/sigma^)) I )^{-1}   [changed: P]
beta2 = 1 - b/(5 n) (a memory of five passes). The table (n x K residuals) is filled at W_0 (one pass, charged);
batches: a fresh permutation per pass; rho_t: the visit weight of adam_visit (agent design_adam_sparse). No inverse
before 8 secant updates (gradient steps m/L_mean until then); the inverse is refreshed 8 times per pass.

Which of Adam's recurrences survive: the first moment (beta1 = 0.9, bias-corrected) and the second-moment recurrence
V_t = beta2 V_{t-1} + (1 - beta2) S_t. NOT Adam's: S_t is the outer product of the CHANGE of the table correction
between two consecutive batches (a secant statistic), not the square of g_t; V is a matrix; it enters with exponent
ONE (not one half), normalised by the scalar average sigma and damped at the level of its trace; the step is
constant. The method must not be called Adam without these words.

Tuned (two): lr and eps_rel, box centred on (0.3, 0.01): the best region of the grids of Section 6.4 (seed 0:
ADJUSTED ON THESE DATASETS). Default rule: the centre. Constants: beta1 = 0.9 (Adam's default); memory 5 passes
(2, 5, 15 tried); centring by differences (the mean-centred form is worse on 6 datasets of 7); KMIN = 8;
FULL_MAX = 1300.
Charged: one pass for the table, then |B_t| gradients per update. No matrix pass: the statistic is the outer
product of a vector the estimator has already computed; no row of the data is read for it.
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
         "mem_passes": 5.0, "center": "diff", "eps_rel": 0.01}

SPEC = {
    "name": "fc_secmat",
    "hypers": {"lr": {"center": 0.3, "kind": "log"}, "eps_rel": {"center": 0.01, "kind": "log"}},
    "fixed": FIXED,
    "default": lambda prob: {"lr": 0.3, "eps_rel": 0.01},
    "source": "second round of the Adam study, paper/adam/notes/v2_freecurv.md; Adam: Kingma and Ba, "
              "arXiv:1412.6980v9, Algorithm 1 (as read for adam.py); visit weights: adam_visit, "
              "paper/adam/notes/v2_design_adam_sparse.md",
    "needs_dense": True,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _fc_sec.run_fc(prob, cfg, seed, rec, SPEC["fixed"])
