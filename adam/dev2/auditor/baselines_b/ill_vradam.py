"""VRADAM (stored residuals) at lam = 1e-2/n, not run in the evaluation: a small grid, seeds 0 and 1, 60 passes."""
import sys, numpy as np
from multiprocessing import Pool
sys.path.insert(0, 'adam/bench'); sys.path.insert(0, 'adam/bench/methods')
import core, zv_vradam
def one(a):
    ds, lr, g = a; p = core.load_problem(ds, 'ill', 'scaled'); t = {1e-3: [], 1e-6: [], 1e-9: []}
    for s in (0, 1):
        r = core.Recorder(p, budget=60, stop_gap=1e-9, stall=True)
        with np.errstate(all='ignore'): zv_vradam.run(p, {'lr': lr, 'gamma': g}, s, r, stored=True)
        r.finish(); [t[k].append(core.passes_to(r.points, k) or np.inf) for k in t]
    return ds, lr, g, {k: max(v) for k, v in t.items()}
if __name__ == '__main__':
    with Pool(2) as pool:
        R = pool.map(one, [(ds, lr, g) for ds in sys.argv[1:] for lr in (.001, .004, .016, .064, .256) for g in (.6, .8, .9)], chunksize=1)
    for ds in sys.argv[1:]:
        print(ds, {k: min((r[3][k], r[1], r[2]) for r in R if r[0] == ds) for k in (1e-3, 1e-6, 1e-9)})
