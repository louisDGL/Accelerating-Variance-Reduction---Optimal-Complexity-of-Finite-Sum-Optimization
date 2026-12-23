"""Per-sample curvature at the reference optimum W* (diagnostic, development data): in the Euclidean metric and in the
metric of the exact Hessian H* = (1/n) sum_i hess f_i(W*) + lam I (the metric a perfect Newton-type preconditioner
would use). L_i^E = lambda_max(hess f_i(W*)) = lambda_max(D_i) |x_i|^2, L_i^H = lambda_max(H*^{-1/2} hess f_i H*^{-1/2}),
D_i = diag(p_i) - p_i p_i^T. SAGA with uniform sampling and batch b needs a step of order 1/(L + L_max/b) (expected
smoothness, Gower et al. 2019); with importance sampling half uniform, half proportional to L_i: 1/(L + 2 mean(L_i)/b)."""
import sys
sys.path.insert(0, "adam/bench")
import numpy as np, core
b = 128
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
    H = H.reshape(K * d, K * d); Hd = H.copy(); H[np.diag_indices_from(H)] += lam
    ev = np.linalg.eigvalsh(H); LF = ev[-1]
    Hinv = np.linalg.inv(H).reshape(K, d, K, d)
    G = np.empty((n, K, K))
    for k in range(K):
        for j in range(k, K):
            g = np.einsum("ij,ij->i", X @ Hinv[k, :, j, :], X)
            G[:, k, j] = g; G[:, j, k] = g
    Dm = np.einsum("ik,kl->ikl", P, np.eye(K)) - np.einsum("ik,il->ikl", P, P)
    # lambda_max(D^{1/2} G D^{1/2}) = lambda_max(G^{1/2} D G^{1/2}); use symmetric square root of D
    wD, VD = np.linalg.eigh(Dm); wD = np.clip(wD, 0, None)
    Ds = np.einsum("ikl,il,iml->ikm", VD, np.sqrt(wD), VD)
    M = np.einsum("ikl,ilm,imn->ikn", Ds, G, Ds)
    LH = np.linalg.eigvalsh(M)[:, -1]
    LE = wD[:, -1] * (X * X).sum(axis=1)
    deff = float(np.trace(np.linalg.solve(H, Hd)))
    q = lambda a, t: float(np.quantile(a, t))
    print(f"{ds:10s} K={K:2d} d={d:4d}  L_F={LF:.4g}  lam={lam:.3g} cond={LF/ev[0]:.3g} | Euclid: max L_i={LE.max():.4g} "
          f"mean={LE.mean():.4g} max/mean={LE.max()/LE.mean():.4g}; uniform factor (L_F+max/b)/L_F={(LF+LE.max()/b)/LF:.3g}, "
          f"IS factor (L_F+2mean/b)/L_F={(LF+2*LE.mean()/b)/LF:.3g} | Newton metric: max L_i^H={LH.max():.4g} "
          f"q999={q(LH,0.999):.4g} mean={LH.mean():.4g} d_eff={deff:.4g}; uniform factor 1+max/b={1+LH.max()/b:.3g}, "
          f"IS factor 1+2mean/b={1+2*LH.mean()/b:.3g}", flush=True)
