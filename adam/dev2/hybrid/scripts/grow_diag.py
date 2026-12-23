"""Diagnostic driver of the lineage hybrid (not a method): runs an engine function with a recorder that computes
the relative gap after EVERY update (uncounted objective evaluations, as the harness does at its checkpoints) and
prints, per run, the cost (passes, matrix passes) at the first update whose gap is below 1e-3, 1e-6, 1e-9.
Usage (from the root of the private copy, inside a cluster job):
  python3 work/grow_diag.py --datasets codrna,ijcnn1 --seeds 0,1 --cfgs '[{"phi":0.25}, ...]' [--engine _hyb_grow:run_grow] [--verbose]
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, json, sys, time, importlib
from multiprocessing import Pool
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench"))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench", "methods"))
import core

class FullRecorder(core.Recorder):
    def __init__(self, prob, stop_at=1e-9, **kw):
        super().__init__(prob, **kw)
        self.log = []
        self.stop_at = stop_at
    def after_update(self, W):
        self.updates += 1
        self._last_W = W
        self.elapsed += time.perf_counter() - self._t0
        gap = (self.prob.objective(W) - self.prob.fref) / self.scale
        self.log.append((self.prob.grads / self.prob.n, self.prob.matrix, gap, self.elapsed))
        if gap <= self.stop_at or self.prob.grads >= self._limit or not np.isfinite(gap):
            self.stop = True
        self._t0 = time.perf_counter()

PROBS = {}
def work(task):
    ds, lam, cfg, seed, eng, budget, stop_at = task
    key = (ds, lam)
    if key not in PROBS:
        PROBS[key] = core.load_problem(ds, lam, "scaled")
    prob = PROBS[key]
    modname, fn = eng.split(":")
    f = getattr(importlib.import_module(modname), fn)
    rec = FullRecorder(prob, stop_at=stop_at, budget=budget)
    trace = []
    try:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            f(prob, dict(cfg), seed, rec, None, trace)
        err = ""
    except Exception as e:  # diagnostic only
        err = "%s: %s" % (type(e).__name__, e)
    firsts = {}
    for t in (1e-3, 1e-6, 1e-9):
        hit = next(((p, m, s) for (p, m, g, s) in rec.log if g <= t), None)
        firsts[t] = hit
    return ds, lam, cfg, seed, firsts, rec.log, trace, err, (prob.n, prob.d, prob.K)

def fmt(h):
    return "      -      " if h is None else "%5.2f+%5.2f=%5.2f" % (h[0], h[1], h[0] + h[1])

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", required=True)
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--cfgs", default="[{}]")
    ap.add_argument("--lam", default="main")
    ap.add_argument("--engine", default="_hyb_grow:run_grow")
    ap.add_argument("--budget", type=float, default=60)
    ap.add_argument("--stop-at", type=float, default=1e-9)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    cfgs = json.loads(a.cfgs)
    tasks = [(ds, a.lam, c, int(s), a.engine, a.budget, a.stop_at) for ds in a.datasets.split(",") for c in cfgs
             for s in a.seeds.split(",")]
    nw = min(len(tasks), len(os.sched_getaffinity(0)))
    with Pool(nw) as pool:
        res = pool.map(work, tasks, chunksize=1)
    print("dataset cfg seed | to 1e-3 (passes+matrix=sum) | to 1e-6 | to 1e-9 | tail 1e-3->1e-6 | seconds to 1e-6 | updates")
    for ds, lam, cfg, seed, firsts, log, trace, err, shape in res:
        h3, h6, h9 = firsts[1e-3], firsts[1e-6], firsts[1e-9]
        tail = "-" if (h3 is None or h6 is None) else "%.2f" % (h6[0] + h6[1] - h3[0] - h3[1])
        bt = sum(int(t.get("trials", 1)) - 1 for t in trace)
        print("%-10s %s s%d | %s | %s | %s | tail %s | %s s | %d upd | bt %d | last gap %.2e %s" % (
            ds, json.dumps(cfg, sort_keys=True), seed, fmt(h3), fmt(h6), fmt(h9), tail,
            "-" if h6 is None else "%.2f" % h6[2], len(log), bt, log[-1][2] if log else float("nan"), err))
        if a.verbose:
            for i, (p, m, g, s) in enumerate(log):
                tr = trace[i] if i < len(trace) else {}
                print("     upd %2d passes %6.3f matrix %6.3f gap %.3e  %s" % (
                    i + 1, p, m, g, " ".join("%s=%.3g" % (k, v) for k, v in tr.items() if k in ("m", "alpha", "trials"))))
