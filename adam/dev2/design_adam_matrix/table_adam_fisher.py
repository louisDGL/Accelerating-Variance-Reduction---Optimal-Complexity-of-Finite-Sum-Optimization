"""Table-fed Adam with a matrix second moment read as a Fisher statistic (second-round design "adam_matrix").

DEVELOPMENT METHOD (protocol, Amendments 4 and 5): designed on the stage A datasets; every figure it obtains on them
is a development result. Engine: adam/bench/methods/_amat.py (switches documented there; its DEFAULTS are plain
minibatch Adam, the arithmetic of adam.py). This file fixes the switches below and tunes two numbers.

The three recurrences, as changed (K x d parameter W, batch B_t of b rows, t = 1, 2, ...):
  g_t   first pass (permutation order, the table R of the n x K residuals is being filled): the minibatch gradient
        of F, as in Adam. Afterwards the table estimator, written for a permutation pass:
          g_t = Gbar + lam W + (1 - pos/n) (cur - old)^T X_B / |B| + (pos/n) Ct (W_t - Wbar) Ahat,
        pos = rows already visited in this pass, Wbar = mean of the iterates at which they were visited, Ahat the
        second moment below: the rows not yet visited are corrected by a fresh batch, the visited ones to first order.
  m_t = beta1 m_{t-1} + (1 - beta1) g_t,   beta1 = 0.9, bias-corrected.
  V_t = (A_t, s_t):
        A_t = beta2 A_{t-1} + (1 - beta2) S_t on the updates where S_t is computed (d x d, feature side),
          S_t = (1/b) sum_i w_i x_i x_i^T, w_i the largest eigenvalue of diag(p_i) - p_i p_i^T (K = 2: its trace,
          and S_t is then the Hessian of the data term): the second moment of the per-sample gradients r_i x_i^T
          with the label averaged under the model, bounded from above on the class side;
          first pass: the rows of the current batch; afterwards b rows drawn from the table in proportion to w_i;
          A_0 = the same statistic at W_0 = 0 on min(n, 10 d) rows; beta2 = max(0.5, 1 - b/(10 d));
        s_t = beta2s s_{t-1} + (1 - beta2s) <g_t, P_t g_t>, beta2s = 0.9, bias-corrected (a scalar).
  step  P_t = (A_t + delta_t I)^-1 on the feature side, delta_t = lam + rho * trace(A_t)/d  (exponent 1, not 1/2);
        W_{t+1} = W_t - lr_t * min(1, <mhat, P mhat>/shat) / sqrt(1 + shat/tau^2) * mhat P_t,  projected on 1^T S = 0;
        lr_t = 1/(1 + t/8) in the first pass, lr afterwards (no cooldown).
Charges: passes through prob.residuals only (no pass before the first update); matrix passes through
prob.weighted_gram only: min(n, 10 d)/n for A_0 and b/n per computed S_t.

Tuned (two): rho (damping in units of the mean eigenvalue of A_t) and lr. Default rule: rho = 0.125, lr = 0.5.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _amat  # noqa: E402

FIXED = {"est": "lazy", "order": "rr", "shape": "kron", "stat": "fisher", "expo": 1.0, "beta1": 0.9, "beta2": "rule",
         "win_rows": 10.0, "beta2_min": 0.5, "bias": True, "sched": "two", "lr1": 1.0, "t0_updates": 8.0, "T0": 0.0,
         "gauge": True, "growth": 1.2, "cap_passes": 0.5, "lag": 1.0, "short": True, "init_rows": 10, "tau": 1.0,
         "cls": "max", "beta2s": 0.9, "snr": True, "permw": True, "taylor": True, "tabw": True, "fast": True}

SPEC = {
    "name": "table_adam_fisher",
    "hypers": {"rho": {"center": 0.35, "kind": "log", "ratio": 8.0},
               "lr": {"center": 0.7, "kind": "log", "ratio": 2.0}},
    "fixed": FIXED,
    "default": lambda prob: {"rho": 0.125, "lr": 0.5},
    "source": "second-round design of the study (paper/adam/notes/v2_design_adam_matrix.md), engine _amat.py; Adam: "
              "Kingma and Ba, arXiv:1412.6980v9, Algorithm 1 (read for adam.py); not a published method",
    "needs_dense": True,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _amat.run_amat(prob, cfg, seed, rec, FIXED)
