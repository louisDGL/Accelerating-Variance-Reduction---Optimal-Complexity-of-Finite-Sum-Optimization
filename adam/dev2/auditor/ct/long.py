"""Very long rows (log-normal or Student lengths), version 2, lam = 1/n and 1e-2/n, 10 seeds, to 1e-9; reference by exact Newton."""
from common import *
import multiprocessing as mp
import _ct_adam2 as v2, edge2
core.checkpoint_grid = lambda b: [1.5 + 0.125 * i for i in range(int(8 * b) - 12)]
def data(n, d, K, kind, sig, s):
    rng = np.random.default_rng([99, n, d, K]); r = np.exp(2.0 * rng.standard_normal((n, 1))) if kind == "lognormal2" else np.abs(rng.standard_t(2, (n, 1))) + 0.1
    X = rng.standard_normal((n, d)) * r; X /= np.sqrt((X * X).mean(0)); T = rng.standard_normal((K, d)) * sig; y = np.unique((X @ T.T + rng.gumbel(size=(n, K))).argmax(1), return_inverse=True)[1]
    return core.Problem("long", X, y, s / n)
def one(t):
    (c, seed) = t; p = data(*c); r = edge2.newton(p); p.set_reference(r["fref"], r["cert"]); rec = core.Recorder(p, budget=40, stop_gap=1e-9)
    with np.errstate(all="ignore"): v2.run(p, seed, rec)
    rec.finish(); q = rec.points; f = lambda g: next((round(x[0] + x[3], 2) for x in q if x[2] <= g), np.inf); return c, seed, f(1e-6), f(1e-9), min(x[2] for x in q), rec.status, r["cert"] / rec.scale
if __name__ == "__main__":
    C = [(n, d, K, k, 1.0, s) for (n, d, K) in ((20000, 8, 2), (20000, 6, 6), (3000, 10, 3)) for k in ("lognormal2", "student2") for s in (1.0, 0.01)]
    with mp.Pool(len(os.sched_getaffinity(0))) as pool: R = pool.map(one, [(c, s) for c in C for s in range(20, 30)], chunksize=1)
    for c in C:
        r = [x for x in R if x[0] == c]; print(c, "1e-6 median %.2f worst %.2f | 1e-9 median %.2f worst %.2f" % (np.median([x[2] for x in r]), max(x[2] for x in r), np.median([x[3] for x in r]), max(x[3] for x in r)), "missed 1e-9:", [(x[1], "%.0e" % x[4], x[5]) for x in r if x[3] == np.inf], "cert %.0e" % r[0][6], flush=True)
