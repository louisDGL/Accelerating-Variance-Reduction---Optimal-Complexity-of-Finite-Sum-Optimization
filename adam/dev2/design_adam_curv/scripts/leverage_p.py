"""Analysis (not a method; it reads the data matrix directly): at a point W close to the solution, the largest
per-sample curvature in the preconditioned variables, relative to the largest curvature of the full objective, for
the preconditioner (H + lam I)^(-p), p in {0, 1/2, the rule 1 - psi/2, 1}, with H the exact Hessian on the gauge
subspace. For each p:
    R(p) = max_i lambda_max(P^(1/2) H_i P^(1/2)) / lambda_max(P^(1/2) (H + lam I) P^(1/2)),   P = (H + lam I)^(-p),
    the factor 1 + R(p)/b by which uniform batches of b rows shrink the step of a table method (the quantity of
    the note v2_diag_winners.md, finding 2), and the condition number left, (h_max / h_min)^(1 - p).
W is the last iterate of adam_curv_psi at the stored selected lr (seed 0) run to a relative gap of 1e-9.
Usage (root of the private copy): bash adam/tools/calc.sh -t 8 python3 work/leverage_p.py dataset [dataset ...]"""
import json, os, sys
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np
here = os.path.dirname(os.path.abspath(__file__))
root = os.path.abspath(os.path.join(here, ".."))
sys.path.insert(0, os.path.join(root, "adam", "bench"))
sys.path.insert(0, os.path.join(sys.path[0], "methods"))
import core, run as R
mod = R.load_method("adam_curv_psi")
for ds in sys.argv[1:]:
    prob = core.load_problem(ds)
    n, d, K, b, lam = prob.n, prob.d, prob.K, prob.b, prob.lam
    f = os.path.join(root, "adam", "results", "bench", "scaled", "main", ds, "adam_curv_psi.json")
    cfg = json.load(open(f))["tuned"]["selected"] if os.path.exists(f) else mod.SPEC["default"](prob)
    rec = core.Recorder(prob, budget=100, stop_gap=1e-9)
    W = np.array(mod.run(prob, cfg, 0, rec)); rec.finish()
    gap = rec.points[-1][2]
    X = np.asarray(prob._X.todense()) if prob.sparse else np.asarray(prob._X)
    Z = X @ W.T
    Z -= Z.max(axis=1, keepdims=True)
    P = np.exp(Z); P /= P.sum(axis=1, keepdims=True)
    Q = core.gauge_basis(K); K1 = K - 1
    PQ = P @ Q
    C = np.einsum("ik,ka,kc->iac", P, Q, Q) - PQ[:, :, None] * PQ[:, None, :]          # n x K1 x K1
    H = np.zeros((K1, d, K1, d))
    for a in range(K1):
        for c in range(a, K1):
            Bm = X.T @ (X * (C[:, a, c] / n)[:, None])
            H[a, :, c, :] = Bm
            H[c, :, a, :] = Bm.T
    D = K1 * d
    h, E = np.linalg.eigh(H.reshape(D, D) + lam * np.eye(D))
    r2 = (X * X).sum(axis=1)
    psi = 1.0 - r2.mean() ** 2 / (r2 * r2).mean()
    out = []
    for p in (0.0, 0.5, 1.0 - 0.5 * psi, 1.0):
        Pm = ((E * h ** -p) @ E.T).reshape(K1, d, K1, d)
        G = np.empty((n, K1, K1))
        for a in range(K1):
            for c in range(K1):
                G[:, a, c] = np.einsum("ij,ij->i", X @ Pm[a, :, c, :], X)
        Li = np.linalg.eigvals(C @ G).real.max(axis=1)        # lambda_max(C_i^(1/2) G_i C_i^(1/2)) = lambda_max(C_i G_i)
        Rp = float(Li.max() / h.max() ** (1.0 - p))
        out.append(f"p = {p:.3f}: R = {Rp:9.4g}, 1 + R/b = {1 + Rp / b:8.4g}, mean_i/max = {float(Li.mean() / h.max() ** (1 - p)):8.3g}, "
                   f"condition left {float((h.max() / h.min()) ** (1.0 - p)):9.3g}")
    print(f"{ds}: n {n}, d {d}, K {K}, lam {lam:.3e}, psi {psi:.3f}, W at gap {gap:.2e} (lr {cfg['lr']:.4g}); eigenvalues of "
          f"H + lam I from {h.min():.3e} to {h.max():.3e}")
    for o in out:
        print("   " + o, flush=True)
