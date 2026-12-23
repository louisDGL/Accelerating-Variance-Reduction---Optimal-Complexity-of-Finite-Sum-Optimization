"""Continuation of diag_cond.py: two cheaper NON-diagonal curvature metrics at W* (diagnostic).
(a) I_K (x) (Sigma_kappa + lam I): the feature Gram weighted by kappa_i = 1 - |p_i|^2 (trace of D_i, the 'curv'
    weight of _wcs.py) divided by... normalized as (1/n) sum_i kappa_i x_i x_i^T / (K-1)*... (scale is irrelevant for
    the condition number up to lam); one weighted Gram (one matrix pass);
(b) block diagonal over the classes: blocks H*_kk (K weighted Grams), the class coupling dropped;
(c) the exact Newton metric: 1."""
import sys
sys.path.insert(0, "adam/bench")
import numpy as np, core
for ds in sys.argv[1:]:
    prob = core.load_problem(ds)
    X, y, n, d, K, lam = prob._X, prob._y, prob.n, prob.d, prob.K, prob.lam
    W = np.load(core.ref_path(ds, "main", "scaled").with_suffix(".npz"))["W"]
    Z = X @ W.T; Z -= Z.max(axis=1, keepdims=True); P = np.exp(Z); P /= P.sum(axis=1, keepdims=True)
    H = np.zeros((K, d, K, d))
    for k in range(K):
        for j in range(K):
            w = (P[:, k] * ((k == j) - P[:, j])) / n
            H[k, :, j, :] = (X * w[:, None]).T @ X
    Hb = np.zeros_like(H)
    for k in range(K):
        Hb[k, :, k, :] = H[k, :, k, :]
    H = H.reshape(K * d, K * d); H[np.diag_indices_from(H)] += lam
    Hb = Hb.reshape(K * d, K * d); Hb[np.diag_indices_from(Hb)] += lam
    G = np.kron(core.gauge_basis(K), np.eye(d))
    kap = 1.0 - (P * P).sum(axis=1)
    Sk = (X * (kap / n)[:, None]).T @ X
    # scale so that the metric matches H on average along the gauge (scale does not change the condition number
    # except through lam; use the factor that equates traces of the data parts)
    tr_h = np.trace(G.T @ (H - lam * np.eye(K * d)) @ G); tr_m = np.trace(np.kron(np.eye(K - 1), Sk))
    Sk *= tr_h / tr_m
    out = []
    def cond(Minv, name):
        ev = np.linalg.eigvals(G.T @ Minv @ H @ G); re = np.real(ev)
        out.append(f"{name} {re.max()/re.min():.3g}" + ("" if np.abs(np.imag(ev)).max() < 1e-8 * re.max() else "(c)"))
    cond(np.kron(np.eye(K), np.linalg.inv(Sk + lam * np.eye(d))), "I(x)Sigma_kappa")
    cond(np.linalg.inv(Hb), "blockdiag_classes")
    print(f"{ds:10s} K={K:2d} d={d:4d}: " + "; ".join(out), flush=True)
