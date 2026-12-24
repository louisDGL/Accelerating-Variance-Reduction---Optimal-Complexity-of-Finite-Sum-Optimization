"""Which rows make the noise of a table of gradients? (orchestrator, 24 Dec 2026; numbers taken AT THE MINIMIZER: a diagnosis, not a method)
M_i = S^(-1/2) H_i S^(-1/2), S = H + lam I.  Noise of a pass, averaged over the directions: r1 = (1/n^2) sum_i tr(M_i)^2 / Deff.
Table: 1/r1 of the rows that remain when a fraction f of the rows no longer makes noise (their curvature is stored, or they are visited very often),
the rows being ranked by tr(M_i) (needs one product with a matrix per row) or by a_i = (1-|p_i|^2)|x_i|^2 (free).
Usage: python3 heavy.py dataset..."""
import os, sys, time
import numpy as np
ROOT = os.environ.get("RS_ROOT") or os.path.join(os.path.expanduser("~"), "projetSTATS")
sys.path.insert(0, os.path.join(ROOT, "adam", "bench"))
import core  # noqa: E402
FR = (0.0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3)
print("fractions f:", FR, flush=True)
for ds in sys.argv[1:]:
    t0 = time.time()
    p = core.load_problem(ds, need_ref=False)
    W = np.load(core.ref_path(ds, "main", "scaled").with_suffix(".npz"))["W"]
    n, K, d, lam = p.n, p.K, p.d, p.lam
    X = p._X
    Z = X @ W.T; Z -= Z.max(1, keepdims=True)
    P = np.exp(Z); P /= P.sum(1, keepdims=True)
    Q = core.gauge_basis(K); m = K - 1; D = m * d
    H = np.zeros((D, D)); PQ = P @ Q
    for a in range(m):
        for c in range(a, m):
            w = (P * (Q[:, a] * Q[:, c])).sum(1) - PQ[:, a] * PQ[:, c]
            B = (X * w[:, None]).T @ X / n
            H[a * d:(a + 1) * d, c * d:(c + 1) * d] = B; H[c * d:(c + 1) * d, a * d:(a + 1) * d] = B.T
    h, E = np.linalg.eigh(H); h = np.maximum(h, 0); Deff = float((h / (h + lam)).sum())
    F = E * (h + lam) ** -0.5                                      # S^(-1/2) up to a rotation
    tr = np.zeros(n); bs = max(1, int(4e7 / (K * D)))
    for s in range(0, n, bs):
        idx = slice(s, min(n, s + bs)); Pi = P[idx]; Xi = X[idx]; sq = np.sqrt(Pi)
        L = np.einsum("ka,ik->iak", Q, sq) - np.einsum("ia,ik->iak", PQ[idx], sq)
        A = np.einsum("iak,ij->ikaj", L, Xi).reshape(len(Xi) * K, D) @ F
        tr[idx] = (A ** 2).sum(1).reshape(len(Xi), K).sum(1)
    a = (1 - (P ** 2).sum(1)) * (X ** 2).sum(1)
    hj = np.stack([np.diag(H)[j * d:(j + 1) * d] for j in range(m)]).sum(0)                 # curvature of a feature, summed over the classes
    dg = (1 - (P ** 2).sum(1)) * ((X ** 2) @ (m / np.maximum(hj, 1e-300) * (hj > 0)))        # leverage in the metric of the diagonal (free)
    out = {}
    for nm, key in (("trace", tr), ("a_i", a), ("diag", dg)):
        o = np.argsort(-key); cs = np.cumsum(tr[o][::-1] ** 2)[::-1]
        out[nm] = [n * n * Deff / max(cs[int(round(f * n))], 1e-300) for f in FR]
    psi = 1 - a.mean() ** 2 / (a ** 2).mean()
    print(f"{ds:15s} n {n:6d} D {D:5d} Deff {Deff:6.1f} n/Deff {n / Deff:7.1f} | 1/r1, rows by trace: " + " ".join(f"{v:7.1f}" for v in out["trace"]) +
          " | rows by a_i: " + " ".join(f"{v:7.1f}" for v in out["a_i"]) + " | by diagonal leverage: " + " ".join(f"{v:7.1f}" for v in out["diag"]) + f" | corr {np.corrcoef(np.log(tr + 1e-12), np.log(a + 1e-12))[0, 1]:.2f} psi(a) {psi:.2f} [{time.time() - t0:.0f}s]", flush=True)
