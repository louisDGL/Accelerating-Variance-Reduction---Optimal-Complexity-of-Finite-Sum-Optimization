"""Two or more methods at EQUAL configurations, ten seeds (auditor of the second round, 24 Dec 2026).

Finding 12 of the audit: a gain measured between two tuned cells can be the selected lr and not the change. This
script runs every method at every lr of a list on the same seeds, in one pool on one node, to 1e-9 or to the budget
of 100 passes, and prints per (dataset, lr, method): the median over the seeds of passes + matrix passes at the
first checkpoint at or below 1e-6 (a failure counts as infinite), its smallest and largest value, the seeds that
reach, the seeds whose run ends above 1e-6, the seeds that reach 1e-9, and the scalar diagnostics the engine leaves
(for a gated first moment: the restarts per update).

  python3 adam/tools/cluster.py submit -c 8 -t 30 -n audit_new-eq -- python3 <this file> --methods a,b
          --plan '{"w8a": [0.0771, 0.1297]}' [--seeds 10,...,19] [--engines _acc_ms_gate,_ms_one_v2]
"""
import argparse
import importlib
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


def med(v):
    v = sorted(v)
    k = len(v)
    return v[k // 2] if k % 2 else 0.5 * (v[k // 2 - 1] + v[k // 2])


def one(job):
    method, engine, cfg, seed, stop = job
    r = harness.execute(PROB, harness.load_method(method), dict(cfg), seed, stop_gap=stop)
    pts = r["_rec"].points
    out = {}
    for g in (1e-6, 1e-9):
        h = next(((float(p[0]), float(p[3])) for p in pts if float(p[2]) <= g), None)
        out[g] = sum(h) if h else math.inf
    last = {}
    if engine:
        last = {k: v for k, v in dict(getattr(importlib.import_module(engine), "LAST", {})).items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)}
    fg = r["final_gap_full"]
    fg = math.inf if fg is None else float(fg)
    return method, json.dumps(cfg), seed, out[1e-6], out[1e-9], (fg if fg == fg else math.inf), r["updates"], last


def main():
    global PROB
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", required=True)
    ap.add_argument("--engines", default="")
    ap.add_argument("--plan", required=True, help="JSON {dataset: [lr or cfg, ...]}")
    ap.add_argument("--seeds", default="10,11,12,13,14,15,16,17,18,19")
    ap.add_argument("--lam", default="main")
    ap.add_argument("--stop-gap", type=float, default=1e-9)
    a = ap.parse_args()
    methods = a.methods.split(",")
    engines = a.engines.split(",") if a.engines else [""] * len(methods)
    seeds = [int(s) for s in a.seeds.split(",")]
    for ds, cfgs in json.loads(a.plan).items():
        PROB = core.load_problem(ds, a.lam, "scaled")
        PROB.b = 128
        cfgs = [c if isinstance(c, dict) else {"lr": c} for c in cfgs]
        jobs = [(m, e, c, s, a.stop_gap) for c in cfgs for m, e in zip(methods, engines) for s in seeds]
        with Pool(len(os.sched_getaffinity(0))) as pool:
            res = pool.map(one, jobs, chunksize=1)
        for c in cfgs:
            for m in methods:
                rr = [r for r in res if r[0] == m and r[1] == json.dumps(c)]
                v6, v9 = [r[3] for r in rr], [r[4] for r in rr]
                fin = [v for v in v6 if v < math.inf]
                keys = sorted({k for r in rr for k in r[7]})
                dg = {k: [round(r[7].get(k, 0) / max(1, r[6]), 3) for r in rr] for k in keys if k in
                      ("restarts", "clipped", "floored")}
                print(f"{ds:11s} {json.dumps(c)} {m:15s} 1e-6: median {med(v6):7.4g} [{min(v6):.4g}, "
                      f"{max(fin) if fin else math.inf:.4g}] {len(fin)}/{len(v6)}; ends above 1e-6: "
                      f"{sum(1 for r in rr if not r[5] <= 1e-6)}; 1e-9: median {med(v9):.4g} "
                      f"{sum(1 for v in v9 if v < math.inf)}/{len(v9)}; per update {json.dumps(dg)}", flush=True)
                if len(fin) < len(v6) or max(fin) > 2 * med(v6):
                    print("              per seed: " + ", ".join(f"{r[2]}: {r[3]:.4g} (end {r[5]:.1e})" for r in rr),
                          flush=True)


if __name__ == "__main__":
    main()
