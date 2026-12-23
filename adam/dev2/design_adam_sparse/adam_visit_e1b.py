"""adam_visit (second round, development): Adam fed by a reshuffled table with visit weights, second moment read
off the table. PROVISIONAL FILE of the design agent design_adam_sparse; description, ladder and figures in
paper/adam/notes/v2_design_adam_sparse.md. Engine: _tas.py (the switches are documented there).

    g_t = Gbar_t + lam W_t + rho_t (1/|B_t|) sum_{i in B_t} (r_i(W_t) - T_i) x_i^T      table estimator, visit weights
    m_t = beta1 m_{t-1} + (1 - beta1) g_t                                               beta1 = 0.5 (VARIANT b)
    V_t = beta2 V_{t-1} + (1 - beta2) S_t,  S_t = (1/n_seen) sum_i (T_i o T_i)^T (x_i o x_i)   beta2 = 0.99
    W_{t+1} = W_t - lr * gauge( m^_t / (sqrt(V^_t) + eps_t) ),  eps = eps_rel * sqrt(mean of V^_1), kept (VARIANT e1)

B_t: consecutive blocks of a fresh permutation per pass; rho_t = share of the rows not yet visited in the running
pass; table T = 0 at the start, no initial pass. Constant step (no cooldown). Tuned: lr and eps_rel."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _tas  # noqa: E402

FIXED = {"est": "visit", "init": "zero", "order": "rr", "second": "fisher", "expo": 0.5, "beta1": 0.5, "beta2": 0.99,
         "bias": True, "eps": 0.0, "eps_anchor": "first", "gauge": True, "sched": "geo"}

SPEC = {
    "name": "adam_visit_e1b",
    "hypers": {"lr": {"center": 0.4, "kind": "log"}, "eps_rel": {"center": 0.1, "kind": "log"}},
    "fixed": FIXED,
    "default": lambda prob: {"lr": 0.4, "eps_rel": 0.1},
    "source": "second round of the Adam study (paper/adam/notes/v2_design_adam_sparse.md); Adam: Kingma and Ba, "
              "arXiv:1412.6980v9, Algorithm 1, page 2 (read by the authors of adam.py)",
    "needs_dense": False,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _tas.run_tas(prob, cfg, seed, rec, SPEC["fixed"])
