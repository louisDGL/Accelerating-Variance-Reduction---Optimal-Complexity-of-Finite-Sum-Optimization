"""Test of a reading: on syn26 at the small ridge, does the largest-first payment leave V too small in WEAK directions, and is this hidden by a ridge of 1/n?
Held H against the exact mean curvature He at the table points (recomputed from all rows). Generalized eigenvalues of (H + lam) against (He + lam): 1 = right."""
from common import *
import _ct_adam8 as v8, _ct_adam10 as v10, rob7, scipy.linalg as sl
def exact(T, p):
    P = np.exp(T.l); X = p._X; K, d = p.K, p.d; Q = T.Q; q = P @ Q
    H = -(lambda Z: Z.T @ Z)((q[:, :, None] * X[:, None, :]).reshape(p.n, -1)) / p.n
    for a in range(K): H += np.kron(np.outer(Q[a], Q[a]), (X * P[:, a:a + 1]).T @ X) / p.n
    return H, T.norm2 * (1 - (P ** 2).sum(1))
for ds, lam in (("syn26", "ill"), ("syn26", "main"), ("syn10", "ill")):
    for name, e, o in (("draw", v8, {"backlog": 0}), ("largest", v10, {})):
        for seed in (20, 21):
            p = rob7.problem(ds, lam, ""); rec = core.Recorder(p, budget=9, stop_gap=0.0); f = e.feed(p, seed, rec, o or None); T = f.T; marks = [4.0, 8.0]; out = []; a = rec.after_update
            def after(W):
                a(W)
                if marks and p.grads / p.n >= marks[0]:
                    marks.pop(0); He, ce = exact(T, p); I = p.lam * np.eye(len(He)); r = sl.eigh(T.H + I, He + I, eigvals_only=True); w, E = np.linalg.eigh(He); s = np.einsum("ij,ij->j", E, T.H @ E) / np.maximum(w, 1e-300)
                    big = w > 10 * p.lam; hi = 2 * T.U.sum(1) * T.norm2; o_ = np.argsort(ce); m = np.cumsum(ce[o_]) <= 0.25 * ce.sum()
                    out.append("at %.0f: ratio min %.3f 5%% %.3f median %.3f max %.3f; held/exact along eigenvectors of He, strongest third %.2f middle %.2f weakest %.2f; rows with the smallest curvature (a quarter of the total, %d%% of the rows) %.2f, the others %.2f"
                               % (p.grads / p.n, r[0], np.quantile(r, .05), np.median(r), r[-1], *(np.median(x) for x in np.array_split(s[::-1], 3)), 100 * m.mean(), hi[o_][m].sum() / ce[o_][m].sum(), hi[o_][~m].sum() / ce[o_][~m].sum()))
            rec.after_update = after; e.adam(p, rec, f); print(ds, lam, name, seed, "|", " | ".join(out), flush=True)
