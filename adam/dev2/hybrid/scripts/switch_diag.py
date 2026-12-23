"""Diagnostic of the lineage hybrid (not a method): hybrid (i) of the task. Head = adam_curv_psi of the lineage
design_adam_curv (its submitted files, unchanged, with the learning rate that the evaluator's tuning selected on
the dataset), stopped by a proxy recorder once h passes of component gradients are spent; tail = the engine of
hyb_grow2 (version 5) started at the head's iterate on all the rows (no growth, no base memory), which pays one
pass for its first gradient. Recorder of the harness (checkpoints), target 1e-6; printed: passes + matrix passes
at the first checkpoint below 1e-6, per seed. h = inf is adam_curv_psi alone.
Usage: python3 work/switch_diag.py --datasets w8a,phishing --seeds 0,1"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, sys, json
from multiprocessing import Pool
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench"))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench", "methods"))
import core
import _curv
import adam_curv_psi as ACP
import _hyb_grow_v5 as E5

LR = {"w8a": 0.04585020216023356, "phishing": 0.09170040432046712, "protein": 0.016210494433137622,
      "mushrooms": 0.6168843301631763, "seismic": 0.10905077326652578, "connect4": 0.02292510108011678,
      "shuttle": 1.2337686603263527, "sensorless": 0.25936791093020195}


class Proxy:
    """Forwards to the recorder of the harness and says stop once h passes are spent."""
    def __init__(self, rec, prob, h):
        self.rec, self.prob, self.h, self.W = rec, prob, h, None
    @property
    def stop(self):
        return self.rec.stop or self.prob.grads >= self.h * self.prob.n
    def after_update(self, W):
        self.W = W
        self.rec.after_update(W)
    def room(self, c):
        return self.rec.room(c)
    def note_memory(self, x):
        self.rec.note_memory(x)
    def passes(self):
        return self.rec.passes()


PROBS = {}
def work(task):
    ds, seed, h, phi = task
    if ds not in PROBS:
        PROBS[ds] = core.load_problem(ds, "main", "scaled")
    prob = PROBS[ds]
    rec = core.Recorder(prob, stop_gap=1e-6)
    px = Proxy(rec, prob, h)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        try:
            W = _curv.run_curv(prob, {"lr": LR[ds]}, seed, px, ACP.FIXED)
            switch_gap = None
            if not rec.stop and np.isfinite(h):
                switch_gap = (prob.objective(W) - prob.fref) / (prob.f0 - prob.fref)
                sw = (prob.grads / prob.n, prob.matrix)
                E5.run_grow(prob, {"stages": 0, "W0": W, "phi": phi, "hmem": 0.0}, seed, rec, None, None)
            err = ""
        except Exception as e:
            err, switch_gap = "%s: %s" % (type(e).__name__, e), None
    rec.finish()
    hit = next(((p[0], p[3]) for p in rec.points if p[2] <= 1e-6), None)
    return ds, seed, h, phi, hit, switch_gap, rec.points[-1][2], err


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", required=True)
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--hs", default="2,3,4,6,8,12")
    a = ap.parse_args()
    tasks = []
    for ds in a.datasets.split(","):
        for s in a.seeds.split(","):
            tasks.append((ds, int(s), float("inf"), 0.0))
            for h in a.hs.split(","):
                for phi in (0.25, 1.0):
                    tasks.append((ds, int(s), float(h), phi))
    with Pool(min(len(tasks), len(os.sched_getaffinity(0)))) as pool:
        res = pool.map(work, tasks, chunksize=1)
    print("dataset seed h(passes of head) tail-phi | passes + matrix = sum to 1e-6 | gap at the switch | last gap")
    for ds, seed, h, phi, hit, sg, last, err in res:
        print("%-10s s%d h=%-4s phi=%-4s | %s | switch gap %s | last %.2e %s" % (
            ds, seed, "inf" if not np.isfinite(h) else "%g" % h, "-" if not np.isfinite(h) else phi,
            "FAIL" if hit is None else "%.2f + %.2f = %.2f" % (hit[0], hit[1], hit[0] + hit[1]),
            "-" if sg is None else "%.1e" % sg, last, err))
