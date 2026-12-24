"""How stable is a cell under a change of lr that means nothing? (auditor, 24 Dec 2026)

Reads the selected configuration of each method and dataset in a tree of cells, multiplies lr by factors next to 1
(0.99, 0.999, 1.001, 1.01: far below the ratio 1.19 of the tuning grid) and by 1.5, and runs seeds 2 to 9 to 1e-6.
Prints the median of passes + matrix passes per factor, then over the runs of the four small factors together: the
median, the 90th percentile, the share of runs that do not reach 1e-6 in 100 passes and the share above twice the
median.

  python3 adam/tools/cluster.py submit -c 8 -t 45 -n audit_new-jit -- python3 <this file> --cells <root of the
          tree of cells> --methods a,b --datasets mushrooms,shuttle
"""
import argparse
import json
import math
import os
import sys
from multiprocessing import Pool

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.path.insert(0, os.path.join(os.getcwd(), "adam", "bench"))
sys.path.insert(0, os.path.join(os.getcwd(), "adam", "bench", "methods"))

import core  # noqa: E402
import run as harness  # noqa: E402

PROB = None
SMALL = (0.99, 0.999, 1.001, 1.01)


def q(v, a):
    v = sorted(v)
    return v[min(len(v) - 1, int(math.ceil(a * len(v))) - 1)]


def med(v):
    v = sorted(v)
    k = len(v)
    return v[k // 2] if k % 2 else 0.5 * (v[k // 2 - 1] + v[k // 2])


def one(job):
    method, cfg, seed = job
    r = harness.execute(PROB, harness.load_method(method), dict(cfg), seed, stop_gap=1e-6)
    return next((float(p[0]) + float(p[3]) for p in r["_rec"].points if float(p[2]) <= 1e-6), math.inf)


def main():
    global PROB
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", required=True)
    ap.add_argument("--methods", required=True)
    ap.add_argument("--datasets", required=True)
    ap.add_argument("--factors", default="0.99,0.999,1.001,1.01,1.5")
    a = ap.parse_args()
    F = [float(x) for x in a.factors.split(",")]
    S = list(range(2, 10))
    for ds in a.datasets.split(","):
        PROB = core.load_problem(ds, "main", "scaled")
        PROB.b = 128
        plan = []
        for m in a.methods.split(","):
            f = os.path.join(a.cells, "adam", "results", "bench", "scaled", "main", ds, m + ".json")
            sel = json.load(open(f))["tuned"]["selected"]
            plan.append((m, sel))
        jobs = [(m, dict(sel, lr=sel["lr"] * f), s) for m, sel in plan for f in F for s in S]
        with Pool(len(os.sched_getaffinity(0))) as pool:
            res = pool.map(one, jobs, chunksize=1)
        for i, (m, sel) in enumerate(plan):
            r = res[i * len(F) * len(S):(i + 1) * len(F) * len(S)]
            per = {f: r[j * len(S):(j + 1) * len(S)] for j, f in enumerate(F)}
            pooled = [x for f in F if f in SMALL for x in per[f]]
            c = med(pooled)
            print(f"{ds:10s} {m:15s} lr {sel['lr']:.4g} medians "
                  + ", ".join(f"x{f:g}: {med(per[f]):.4g} ({sum(x < math.inf for x in per[f])}/8)" for f in F)
                  + f" | small factors pooled ({len(pooled)} runs): median {c:.4g}, p90 {q(pooled, 0.9):.4g}, fail "
                  f"{sum(x == math.inf for x in pooled)}, above twice the median {sum(x > 2 * c for x in pooled)}",
                  flush=True)


if __name__ == "__main__":
    main()
