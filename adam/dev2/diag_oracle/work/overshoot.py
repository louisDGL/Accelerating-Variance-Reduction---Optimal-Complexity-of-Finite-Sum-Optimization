"""lambda_max of H_ref^{-1} H(0) on the gauge subspace: how much stronger the curvature at W = 0 is, in the metric of
the solution (the overshoot factor of a Newton-at-the-solution step taken at W = 0). Derived."""
import sys
import numpy as np
sys.path.insert(0, "work")
import oracle_lib as ol
for ds in sys.argv[1].split(","):
    prob, X, y, W = ol.load(ds)
    n, d = X.shape
    K, lam = prob.K, prob.lam
    Qf = ol.gauge_full(K, d)
    H = Qf.T @ ol.hessian_full(X, ol.probs(X, W), lam) @ Qf
    H0 = Qf.T @ ol.hessian_full(X, np.full((n, K), 1.0 / K), lam) @ Qf
    L = np.linalg.cholesky(H)
    Li = np.linalg.inv(L)
    ev = np.linalg.eigvalsh(Li @ H0 @ Li.T)
    print(f"{ds}: lambda_max(H_ref^-1 H(0)) = {ev[-1]:.4g}, lambda_min = {ev[0]:.4g}", flush=True)
