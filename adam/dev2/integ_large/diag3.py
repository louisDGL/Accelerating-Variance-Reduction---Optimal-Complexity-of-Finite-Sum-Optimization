"""python3 work/diag3.py DATASET SEED BUDGET T0 T1 EVERY OPTS: the engine _al update by update between passes T0 and T1 (diagnosis: reads the data without charge)."""
import os, sys, json, math
B = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "adam", "bench")
sys.path.insert(0, B); sys.path.insert(0, os.path.join(B, "methods"))
import numpy as np, scipy.linalg
import core, importlib; eng = importlib.import_module(os.environ.get("ENGINE", "_al"))
ds, seed, budget, T0, T1, every = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), int(sys.argv[6]); opts = json.loads(sys.argv[7])
prob = core.load_problem(ds, "main"); rec = core.Recorder(prob, budget=budget, stop_gap=1e-9)
n, K, d, lam = prob.n, prob.K, prob.d, prob.lam; Q = core.gauge_basis(K); rows2 = (prob._X ** 2).sum(1); m2 = rows2.mean(); D = (K - 1) * d
ia, ic = np.triu_indices(K, 1); qs = Q[ia] - Q[ic]; age = np.zeros(n); last = [1.0]; cf = [None]


def hook(L):
    t, idx, W, Y, g, R, Gbar, op, S, lr, w, Dn, rho, kap, q2 = (L[k] for k in ("t", "idx", "W", "Y", "g", "R", "Gbar", "op", "S", "lr", "w", "Dn", "rho", "kap", "q2"))
    ps = prob.grads / n
    if T0 <= ps <= T1 and t % every == 0:
        P = core.softmax_rows(prob._X @ Y.T); r = P.copy(); r[np.arange(n), prob._y] -= 1.0; gt = r.T @ prob._X / n + lam * Y
        if cf[0] is None or t % (20 * every) == 0:
            H = np.zeros((D, D))
            for l in range(len(ia)): H += np.kron(np.outer(qs[l], qs[l]), (prob._X * (P[:, ia[l]] * P[:, ic[l]])[:, None]).T @ prob._X / n)
            cf[0] = (scipy.linalg.cho_factor(H + lam * np.eye(D)), H)
        nm = lambda G: float((Q.T @ G).ravel() @ scipy.linalg.cho_solve(cf[0][0], (Q.T @ G).ravel()))
        gap = (prob.objective(W - S) - prob.fref) / rec.scale; ev = np.linalg.eigvals(op @ cf[0][1]).real
        Xb = prob._X[idx]; lev = np.einsum("ij,jk,ik->i", Xb, op[:d, :d], Xb) if K == 2 else np.zeros(len(idx)); own = lr * w * lev * (2.0 if K == 2 else 1.0) / 1.0
        c = np.abs(w[:, None] * Dn).max(1) * np.sqrt(np.maximum(lev, 1e-300) if K == 2 else rows2[idx]); j = np.argsort(-c)[:3]
        et = (R - r).T @ prob._X / n
        print(f"t {t} pass {ps:.2f} gap {gap:.1e}{' JUMP' if gap > 1.3 * last[0] else ''} |grad|^2 {nm(gt):.1e} err g {nm(g - gt):.1e} err table {nm(et):.1e} lr*ev max {lr * ev.max():.2f} step {np.sqrt(np.vdot(S @ L['Sigma'], S)):.3f} | "
              + "; ".join(f"i{idx[i]} |x|2 {rows2[idx[i]] / m2:.1f} q {q2[idx[i]] / m2:.1f} true lev/pbar {lev[i] / L['pbar'] / m2:.1f} w*b {w[i] * prob.b:.2f} D {np.abs(Dn[i]).max():.2f} rho used {rho[i]:.2f} true {own[i]:.2f} k {kap[idx[i]]:.0e} age {t - age[idx[i]]:.0f}" for i in j), flush=True)
        last[0] = gap
    age[idx] = t


eng.HOOK = hook
with np.errstate(all="ignore"): eng.run_mc(prob, {}, seed, rec, opts)
rec.finish(); print(" ".join(f"{p[0] + p[3]:.1f}:{p[2]:.0e}" for p in rec.points))
