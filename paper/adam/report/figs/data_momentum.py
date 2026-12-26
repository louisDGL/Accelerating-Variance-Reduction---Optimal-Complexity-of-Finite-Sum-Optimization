"""Numbers of the figure "the table is a momentum" (make_fig_momentum.py), kept in fig_momentum.json next to it. Nothing is read: made-up least squares, theory of report/theory (labels go2-).

Problem: f_i(x) = (a_i . x - b_i)^2 / 2, |a_i| = 1, n = 400 rows in dimension 4; the Hessian is diagonal, its eigenvalues are q/n with q = 1, 0.2, 0.03 and the rest (the trace is 1). The residuals at the
minimizer x* = 0 are +1/2 or -1/2 (they do not vanish). Start: 1 in every coordinate, table at zero.
Equations of RampSAGA with rows drawn independently, one at a time: at time t (passes) the drift step is u = c (1 + t), c = 1/3, the own step w = max(u/2, u - 0.6), both in units of 1/L (L = 1);
    v = x - u J;   m = (a_j . v - b_j - s_j) / (1 + w);   x = v - w m a_j;   s_j += m;   J += m a_j / n                      (table frozen at zero: s = 0 and J = 0 for ever)
Mean of the runs, per coordinate, against the limit of many rows (Proposition go2-lim): d' = (e - d)/(1 + w), e' = -q (u d + w d'), e(0) = 1, d(0) = 0; frozen table: e' = -q e w/(1 + w).
Second part: exponent. For a slope c, V(T) = sup over q of q e(T)^2, the value of the mean point in the worst least-squares problem, by the exact recursion of the mean (Proposition go2-mean, equation go2-rec);
exponent = - log(V(T2)/V(T1)) / log(T2/T1); the same with the table frozen.

  python3 data_momentum.py [--runs 40000] [--procs 8]"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(_v, "1")
import argparse, json, time
from multiprocessing import get_context
import numpy as np
from scipy.integrate import solve_ivp

n, Q, T, C, SIGMA = 400, (1.0, 0.2, 0.03), 40, 1 / 3, 0.5
OWN = lambda u: np.maximum(u / 2, u - 0.6)
sign = lambda b: np.where((np.arange(n) >> b) & 1, 1.0, -1.0)
A = np.stack([np.full(n, np.sqrt(1 - sum(Q) / n))] + [sign(b) * np.sqrt(q / n) for b, q in enumerate(Q)], 1)
B = SIGMA * sign(0) * sign(1) * sign(2)                                                  # orthogonal to the columns of A: x* = 0
AT = [k * n // 2 for k in range(2 * T + 1)]                                              # every half pass


def runs(job):
    seed, R, frozen = job; rng = np.random.default_rng([19, seed, frozen]); x = np.ones((R, 4)); s = np.zeros((R, n)); J = np.zeros((R, 4)); r = np.arange(R); out = [x.copy()]
    for k in range(T * n):
        u = C * (1 + k / n); w = float(OWN(u)); j = rng.integers(0, n, R); a = A[j]
        if frozen: m = ((a * x).sum(1) - B[j]) / (1 + w); x -= (w * m)[:, None] * a
        else:
            v = x - u * J; m = ((a * v).sum(1) - B[j] - s[r, j]) / (1 + w); x = v - (w * m)[:, None] * a; s[r, j] += m; J += (m / n)[:, None] * a
        if (k + 1) % (n // 2) == 0: out.append(x.copy())
    return np.array(out)[:, :, 1:].astype(np.float32)


def limit(q, t):
    def f(t, z): u = C * (1 + t); w = OWN(u); dd = (z[0] - z[1]) / (1 + w); return [-q * (u * z[1] + w * dd), dd]
    return solve_ivp(f, (0, T), [1.0, 0.0], t_eval=t, rtol=1e-10, atol=1e-12, method="LSODA", max_step=0.05).y[0]


def frozen(q, t):
    return solve_ivp(lambda t, z: [-q * z[0] * OWN(C * (1 + t)) / (1 + OWN(C * (1 + t)))], (0, T), [1.0], t_eval=t, rtol=1e-10, atol=1e-12, max_step=0.05).y[0]


def worst(job):
    """V(T) at the times `times` for the slope c, by the exact recursion with N rows."""
    c, times, N = job; q = np.logspace(-10, np.log10(N), 1200); e, d, z = np.ones_like(q), np.zeros_like(q), np.ones_like(q); V, Z, at = [], [], []
    for k in range(int(times[-1] * N)):
        u = c * (1 + k / N); w = float(OWN(u)); y = e - q / N * u * d; D = (y - d) / (1 + w); e = y - q / N * w * D; d = d + D / N; z = z * (1 - q / N * w / (1 + w))
        if (k + 1) % N == 0 and (k + 1) // N in times: i = np.argmax(q * e * e); V.append(float((q * e * e)[i])); at.append(float(q[i])); Z.append(float((q * z * z).max()))
    return c, V, at, Z


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--runs", type=int, default=40000); a.add_argument("--procs", type=int, default=8); a.add_argument("--out", default="fig_momentum.json"); a = a.parse_args(); t0 = time.time()
    H = A.T @ A / n; assert np.abs(H - np.diag(np.diag(H))).max() < 1e-15 and np.abs(A.T @ B).max() < 1e-12 and np.allclose((A * A).sum(1), 1)
    part = 1000; k = max(1, a.runs // part); TIMES = [100, 400, 1600, 6400]; slopes = [1 / 8, 1 / 6, 1 / 5, 1 / 4, 0.29, 1 / 3, 0.4, 0.5, 0.6, 0.7, 0.85, 1.0]
    with get_context("fork").Pool(a.procs) as pool:
        E = pool.map_async(worst, [(c, TIMES, 50) for c in slopes], chunksize=1); X = np.concatenate(pool.map(runs, [(s, part, 0) for s in range(k)], chunksize=1), 1); Y = np.concatenate(pool.map(runs, [(s, part, 1) for s in range(k)], chunksize=1), 1); E = E.get()
    t = np.array(AT) / n; fine = np.linspace(0, T, 401); N = X.shape[1]
    out = {"n": n, "q": Q, "slope": C, "runs": N, "times": t.tolist(), "fine": fine.tolist(), "modes": []}
    for i, q in enumerate(Q):
        x, y = X[:, :, i].astype(float), Y[:, :, i].astype(float); m = dict(q=q, mean=x.mean(1), error=x.std(1) / np.sqrt(N), low=np.quantile(x, 0.1, 1), high=np.quantile(x, 0.9, 1), limit=limit(q, fine), frozen_mean=y.mean(1), frozen_error=y.std(1) / np.sqrt(N), frozen=frozen(q, fine))
        out["modes"].append({k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in m.items()})
        dl, df = m["mean"] - limit(q, t), m["frozen_mean"] - frozen(q, t)
        print(f"q {q}: largest difference mean of {N} runs - limit {np.abs(dl).max():.4f} (largest standard error {m['error'].max():.4f}); frozen table {np.abs(df).max():.4f} ({m['frozen_error'].max():.4f}); at T = {T}: limit {m['limit'][-1]:.3f}, frozen {m['frozen'][-1]:.3f}; 10-90 % of the runs {m['low'][-1]:.2f} {m['high'][-1]:.2f}")
    V = lambda Z: [-np.log(Z[j + 1] / Z[j]) / np.log(TIMES[j + 1] / TIMES[j]) for j in range(len(TIMES) - 1)]
    out["exponent"] = {"times": TIMES, "rows": 50, "points": [{"c": c, "value": v, "q": q, "frozen": z} for c, v, q, z in E]}
    for c, v, q, z in E: print(f"c {c:.3f} r {1/c-1:.2f}: exponents between {TIMES}: " + " ".join("%.3f" % x for x in V(v)) + f" | formula {min(2, (1 + 1 / c) / 2):.3f} | T^2 V: " + " ".join("%.2f" % (x * s * s) for x, s in zip(v, TIMES)) + " | frozen " + " ".join("%.3f" % x for x in V(z)) + f" | worst q T {q[-1] * TIMES[-1]:.2f}")
    json.dump(out, open(a.out, "w")); print("seconds", round(time.time() - t0))
