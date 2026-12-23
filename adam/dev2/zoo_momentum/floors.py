"""Lineage zoo_momentum: where the published minibatch variants stop. For each law of _zm_pub (and "adam" = adam.py),
each dataset given, and lr = lr_adam(dataset) * {1/16, 1/4, 1, 4, 16} (lr_adam = the stored tuned lr_0 of adam.py on
that dataset; Lion: lr_adam / 10 * the same factors), one run of seed 0 (a tuning-free seed below 10) for the full
budget of 100 passes without stopping; prints the gap at 100 passes, the smallest recorded gap and the passes to 1e-3.
Usage: python3 work/floors.py d1,d2,...   (pool of len(sched_getaffinity) workers)"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench"))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench", "methods"))
import core  # noqa: E402
import _zm_pub  # noqa: E402

LAWS = ["adam", "nadam", "amsgrad", "adabelief", "adan", "adopt", "ademamix", "lion"]
FACT = [1 / 16, 1 / 4, 1, 4, 16]


# stored tuned lr_0 of adam.py (repository, adam/results/bench/scaled/main/<dataset>/adam.json, tuned.selected)
LR_ADAM = {"codrna": 0.39480597130443285, "connect4": 0.0018340080864093424, "ijcnn1": 0.020749432874416156,
           "mnist": 0.017448123722644125, "mushrooms": 0.049350746413054106, "phishing": 0.024675373206527053,
           "protein": 0.0021810154653305156, "rcv1": 0.024675373206527053, "realsim": 0.014672064691274739,
           "seismic": 0.04149886574883231, "sensorless": 0.0697924948905765, "shuttle": 0.39480597130443285,
           "w8a": 0.006168843301631763}


def lr_adam(ds):
    return LR_ADAM[ds]


def one(job):
    law, ds, lr = job
    prob = core.load_problem(ds)
    prob.b = 128
    rec = core.Recorder(prob, budget=100, stop_gap=0.0)
    with np.errstate(all="ignore"):
        _zm_pub.run_pub(prob, {"lr": lr}, 0, rec, law)
    rec.finish()
    pts = rec.points
    hit = [p[0] for p in pts if p[2] <= 1e-3]
    gaps = [p[2] for p in pts if np.isfinite(p[2])]
    return job, pts[-1][0], pts[-1][2], (min(gaps) if gaps else float("nan")), (hit[0] if hit else None), pts[-1][1]


if __name__ == "__main__":
    dss = sys.argv[1].split(",")
    jobs = []
    for ds in dss:
        la = lr_adam(ds)
        for law in LAWS:
            base = la / 10 if law == "lion" else la
            for f in FACT:
                jobs.append((law, ds, base * f))
    jobs.sort(key=lambda j: j[1] in ("w8a", "mnist", "sensorless", "protein", "rcv1", "realsim"), reverse=True)
    with ProcessPoolExecutor(len(os.sched_getaffinity(0))) as ex:
        for job, ps, last, best, p3, sec in ex.map(one, jobs):
            print(f"FLOOR {job[1]:<10} {job[0]:<9} lr {job[2]:.4g}: gap at {ps:.1f} passes {last:.3e}, smallest {best:.3e}, "
                  f"passes to 1e-3 {p3}, loop s {sec:.2f}", flush=True)
