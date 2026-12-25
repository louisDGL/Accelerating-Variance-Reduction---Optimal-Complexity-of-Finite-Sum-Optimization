"""Table 2: loop seconds to 1e-3 and 1e-6 of the selected configurations, one process, one BLAS thread, seed 10, three repetitions, all methods of a
dataset one after the other in the same process on a machine of its own. Same functions as `run.py time` (run.execute), but it stops at 1e-6 and leaves
the default track out. python3 work/timing.py LAM B OUT.json dataset,dataset... method,method..."""
import os
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k] = "1"
import argparse, json, sys, time
sys.path.insert(0, "adam/bench"); sys.path.insert(0, "adam/tools")
import numpy as np, core, run, hostlabel
lam, b, out, ds, ms = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4].split(","), sys.argv[5].split(",")
REPO = os.path.expanduser("~/projetSTATS"); EV = os.path.expanduser("~/adam-study-v2/evaluator")
suf = ".json" if b == 128 else f"__b{b}.json"
def cfg_of(d, m):
    for root in (".", EV, REPO):
        f = f"{root}/adam/results/bench/scaled/{lam}/{d}/{m}{suf}"
        if os.path.exists(f): return json.load(open(f))["tuned"]["selected"]
    return None
res = {"node": hostlabel.label(), "processor": hostlabel.cpu(), "lam": lam, "b": b, "seed": 10, "load_at_start": os.getloadavg(), "cells": {}}
for d in ds:
    prob = core.load_problem(d, lam, "scaled"); prob.b = b
    res["cells"][d] = {}
    for m in ms:
        cfg = cfg_of(d, m)
        if cfg is None: print(d, m, "no cell"); continue
        mod = run.load_method(m)
        only3 = m == "adam" or m.endswith("_t3")
        reps = [run.execute(prob, mod, cfg, 10, stop_gap=1e-3 if only3 else 1e-6)["_rec"].points for _ in range(3)]
        e = {"cfg": cfg}
        for t in ([1e-3] if only3 else [1e-3, 1e-6]):
            s = [core.passes_to(p, t, 100, col=1) for p in reps]
            e[f"{t:g}"] = {"seconds": s, "median": float(np.median(s)) if None not in s else None, "passes": core.passes_to(reps[0], t, 100, col=0)}
        e["seconds_per_pass"] = float(np.median([p[-1][1] / p[-1][0] for p in reps]))
        res["cells"][d][m] = e
        print(d, m, {k: (v["median"], v["passes"]) for k, v in e.items() if isinstance(v, dict) and "median" in v}, flush=True)
        json.dump(res, open(out, "w"), indent=1)
    res["load_at_end"] = os.getloadavg(); json.dump(res, open(out, "w"), indent=1)
