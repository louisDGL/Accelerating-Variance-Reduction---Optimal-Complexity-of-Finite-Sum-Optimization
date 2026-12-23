"""Table-fed Adam with a matrix second moment read as a Fisher statistic (second-round design "adam_matrix").

DEVELOPMENT METHOD (protocol, Amendments 4 and 5): designed on the stage A datasets; every figure it obtains on them
is a development result. Engine: adam/bench/methods/_amat.py (switches documented there; its DEFAULTS are plain
minibatch Adam, the arithmetic of adam.py). This file fixes the switches below and tunes two numbers.

The three recurrences, as changed (K x d parameter W, batch B_t of b rows in permutation order, t = 1, 2, ...):
  g_t   first pass (the table R of the n x K residuals is being filled): the minibatch gradient of F, as in Adam.
        Afterwards the table estimator, written for a permutation pass:
          g_t = Gbar + lam W + (1 - pos/n) (cur - old)^T X_B / |B|,
        pos = rows already visited in this pass (the weight 1 of SAGA counts the rows not yet visited n/(n - pos)
        times, given the past).
  m_t = beta1 m_{t-1} + (1 - beta1) g_t,   beta1 = 0.9, bias-corrected.
  V_t = (A_t^1, ..., A_t^K, s_t):
        A_t^k = beta2 A_{t-1}^k + (1 - beta2) S_t^k on the updates where S_t is computed (d x d, one per class),
          S_t^k = (1/b) sum_i 2 p_ik (1 - p_ik) x_i x_i^T: twice the class-diagonal block of the second moment of
          the per-sample gradients r_i x_i^T, the label being averaged under the model (the Fisher matrix, here the
          Hessian of the data term). diag(p) - p p^T <= 2 diag(p_k (1 - p_k)), so the blocks bound it from above;
          for K = 2 the blocks are equal and exact on the gauge subspace, and one matrix is kept.
          First pass: the rows of the current batch; afterwards, for each k, b rows drawn from the table in
          proportion to p_ik (1 - p_ik). A_0^k: the same statistic at W_0 = 0 on min(n, 10 d) rows.
          Memory: each matrix holds R = min(10 d, 0.1 n / (number of matrices)) rows, beta2 = max(0.5, 1 - b/R);
          S_t is computed at updates 1, 2, ... spaced geometrically (ratio 1.2), at most min(n/(2b), n/R) apart.
        s_t = beta2s s_{t-1} + (1 - beta2s) <g_t, P_t g_t>, beta2s = 0.9, bias-corrected (a scalar).
  step  P_t: row k of M P_t is M_k (A_t^k + delta_k I)^-1, delta_k = lam + rho * trace(A_t^k)/d  (exponent 1, not 1/2);
        W_{t+1} = W_t - lr_t * min(1, <mhat, P mhat>/shat) / sqrt(1 + shat/tau^2) * mhat P_t,  projected on 1^T S = 0;
        lr_t = 1/(1 + t/8) in the first pass; afterwards lr / (1 + 5 s b/n), s = updates made in the current pass
        (a harmonic decay to lr/6, restarted at each pass).
Charges: passes through prob.residuals only (no pass before the first update); matrix passes through
prob.weighted_gram only: min(n, 10 d)/n for A_0 and b/n per matrix and per computed S_t.

Tuned (two): rho (damping in units of the mean eigenvalue of A_t^k) and lr. Default rule: rho = 0.125, lr = 0.5.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _amat  # noqa: E402

FIXED = {"est": "lazy", "order": "rr", "shape": "kron", "stat": "fisher", "expo": 1.0, "beta1": 0.9, "beta2": "rule",
         "win_rows": 10.0, "beta2_min": 0.5, "bias": True, "sched": "two", "lr1": 1.0, "t0_updates": 8.0, "T0": 0.0,
         "gauge": True, "growth": 1.2, "cap_passes": 0.5, "lag": 1.0, "short": True, "init_rows": 10, "tau": 1.0,
         "cls": "blocks", "beta2s": 0.9, "snr": True, "permw": True, "taylor": False, "tabw": True, "fast": True,
         "restart": 0.2, "share": 0.1}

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
