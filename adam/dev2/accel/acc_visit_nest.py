"""acc_visit_nest: adam_visit (agent design_adam_sparse) with the momentum law of the lineage accel: Nesterov's
look-ahead, Nesterov's schedule for beta1 and a restart decided by the table estimator. Second-round development
method (protocol, Amendments 4 to 6); LABEL: strict. Engine: _acc_tas.py (the loop of _tas.py plus the class
AccelLaw; with accel "none" it is _tas.py to the last bit, hence plain Adam with the setting PLAIN: checked by
work/check_acc.py, note paper/adam/notes/v2_accel.md).

    Y_t = W_t - eta_t beta_t dir_{t-1}                               the look-ahead point (Nesterov)
    g_t = Gbar_t + lam Y_t + rho_t (1/|B_t|) sum_{i in B_t} (r_i(Y_t) - T_i) x_i^T    visit-weighted table estimator
    m_t = beta_t m_{t-1} + (1 - beta_t) g_t,   beta_t = min(1 - b/n, (k + 27)/(k + 30)),  k = updates since restart
    V_t = beta2 V_{t-1} + (1 - beta2) S_t,     S_t = second moment of the table (as adam_visit), beta2 = 0.99
    W_{t+1} = W_t - eta_t dir_t,   dir_t = gauge(m^_t / (sqrt(V^_t) + eps_t)),   eta_t = lr * 0.1 / (1 - beta_t)
    restart (m = 0, k = 0, no look-ahead at the next update) when <g_t, dir_{t-1}> < 0.

Which of Adam's recurrences survive: all three (first moment, second moment, step with the exponent 1/2). Changed
relative to adam_visit: where g_t is evaluated (Y_t, not W_t), the law of beta1 (0.9 rising to 1 - b/n, back to 0.9
at a restart, m zeroed), the law of eta_t (the step per unit of fresh gradient, eta_t (1 - beta_t) = lr/10, is
constant), no bias correction of m after the first restart. Everything else is adam_visit (its docstring).
Tuned (two): lr and eps_rel, the box of adam_visit, centre (0.4, 1). Default rule: (0.4, 1).
Constants: beta at a restart 0.9 (Adam's default); cap 1 - b/n (momentum horizon = one pass, the age of the table;
a cap of 0.99 gave the same figures on the tuning seeds); Nesterov's schedule k/(k + 3) shifted to start at 0.9.
None was adjusted to make this method win: on the tuning seeds it is NOT better than adam_visit (note, Section 2).
Charged: |B_t| gradients per update; no matrix pass. Memory: adam_visit's plus one K x d array (dir_{t-1}).
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _acc_tas  # noqa: E402

FIXED = {"est": "visit", "init": "zero", "order": "rr", "second": "fisher", "expo": 0.5, "beta1": 0.9, "beta2": 0.99,
         "bias": True, "vmax": False, "eps": 0.0, "eps_anchor": "running", "gauge": True, "sched": "geo",
         "rho_pow": 1.0, "accel": "nag", "blaw": "nesterov", "beta_max": "pass", "beta_ref": 0.9, "couple": True,
         "restart": "est", "anchor": 0.0, "catalyst": 0.0, "pjump": 0.0, "pjump_restart": True, "kat": 0.0,
         "kat2": 0.5}

SPEC = {
    "name": "acc_visit_nest",
    "hypers": {"lr": {"center": 0.4, "kind": "log"}, "eps_rel": {"center": 1.0, "kind": "log"}},
    "fixed": FIXED,
    "default": lambda prob: {"lr": 0.4, "eps_rel": 1.0},
    "source": "second round of the Adam study, paper/adam/notes/v2_accel.md; base method adam_visit "
              "(paper/adam/notes/v2_design_adam_sparse.md); Adam: Kingma and Ba, arXiv:1412.6980v9, Algorithm 1, "
              "page 2 (as read for adam.py)",
    "needs_dense": False,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _acc_tas.run_tas(prob, cfg, seed, rec, SPEC["fixed"])
