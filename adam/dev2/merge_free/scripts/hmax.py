"""Diagnostic (not a method): top eigenvalue of the feature covariance Sigma = X^T X / n of the dense datasets and
the constant c = lr * (lam_max(Sigma)/K + lam)^(1 - p) for the lr that the registered tune selected, p = 1 - psi/2."""
import sys

import numpy as np

sys.path.insert(0, "adam/bench")
import core  # noqa: E402

LRS = {"mushrooms": 0.617, "phishing": 0.0917, "codrna": 0.0459, "shuttle": 1.234, "ijcnn1": 0.0545,
       "protein": 0.0162, "w8a": 0.0771, "seismic": 0.0917, "connect4": 0.0229, "sensorless": 0.26}
for ds, lr in LRS.items():
    prob = core.load_problem(ds, "main", "scaled")
    r2 = prob.feature_stats()[0]
    psi = 1.0 - r2.mean() ** 2 / (r2 * r2).mean()
    p = 1.0 - psi / 2
    S = prob.weighted_gram(None, None) / prob.n
    h = np.linalg.eigvalsh(S)
    hm = h[-1] / prob.K + prob.lam
    print(f"{ds:11s} n {prob.n:6d} d {prob.d:4d} K {prob.K:2d} psi {psi:.3f} p {p:.3f} lam_max(Sigma) {h[-1]:9.3f} "
          f"trace {h.sum():7.1f} hmax {hm:8.3f} lr {lr:.4f} c = lr*hmax^(1-p) {lr * hm ** (1 - p):.4f}  "
          f"lr*hmax^(1-p)/(1-p)... lr*sqrt(d)^(1-p) {lr * prob.d ** ((1 - p) / 2):.4f}  0.03*2^psi {0.03 * 2 ** psi:.4f}", flush=True)
