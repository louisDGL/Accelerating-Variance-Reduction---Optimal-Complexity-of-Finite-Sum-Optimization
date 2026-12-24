"""Wide shape of version 6 (it applies by itself: D = 1200 or 1500): both lam, three kinds of features, 5 seeds, to 1e-9; reference by exact Newton."""
from common import *
import multiprocessing as mp, edge2
import _ct_adam10 as v6
core.checkpoint_grid = lambda b: [1.5 + 0.125 * i for i in range(int(8 * b) - 12)]
def one(t):
    n, d, K, kind, s = t; p = synth(n, d, K, 0, kind, lam=s / n, scale=2.0); r = edge2.newton(p); p.set_reference(r["fref"], r["cert"]); out = []
    for seed in range(20, 25):
        rec = core.Recorder(p, budget=40, stop_gap=1e-9)
        with np.errstate(all="ignore"): v6.run(p, seed, rec)
        rec.finish(); q = rec.points; f = lambda g: next((round(x[0] + x[3], 2) for x in q if x[2] <= g), None); out.append((f(1e-6), f(1e-9), "%.0e" % q[-1][2], rec.status[:12]))
    return t, "D", (K - 1) * d, "cert/scale %.0e" % (r["cert"] / (p.f0 - p.fref)), out
if __name__ == "__main__":
    C = [(n, d, K, k, s) for (n, d, K) in ((8000, 600, 3), (6000, 1500, 2)) for k in ("gauss", "heavy", "binary") for s in (1.0, 0.01)]
    with mp.Pool(len(os.sched_getaffinity(0))) as pool:
        for x in pool.imap_unordered(one, C, chunksize=1): print(*x, flush=True)
