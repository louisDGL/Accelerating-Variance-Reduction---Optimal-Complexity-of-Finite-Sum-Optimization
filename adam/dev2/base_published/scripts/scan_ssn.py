"""Quick development scan (lineage base_published): runs (dataset, method, cfg, seed) cells with run.execute and
prints passes, matrix passes and their sum at the first checkpoint at or below 1e-6, the final gap, the seconds.
Usage: python3 work/scan_ssn.py --datasets a,b --methods m1,m2 --cs 1,4,16 --seeds 0,1 [--check]"""
import argparse, json, os, sys, time
from multiprocessing import Pool
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "adam", "bench"))
import numpy as np
import core, run  # noqa: E402

PROBS = {}


def prob_of(ds):
    if ds not in PROBS:
        p = core.load_problem(ds, "main", "scaled")
        p.b = 128
        PROBS[ds] = p
    return PROBS[ds]


def one(job):
    ds, meth, cfg, seed = job
    prob = prob_of(ds)
    prob.grads, prob.matrix = 0, 0.0
    mod = run.load_method(meth)
    t0 = time.time()
    r = run.execute(prob, mod, cfg, seed, budget=100, stop_gap=1e-6)
    pts = r["points"]
    hit = next((p for p in pts if p[2] <= 1e-6), None)
    out = {"ds": ds, "m": meth, "cfg": cfg, "seed": seed, "status": r["status"], "final_gap": pts[-1][2],
           "last_passes": pts[-1][0], "last_matrix": pts[-1][3], "wall": round(time.time() - t0, 1)}
    if hit:
        out.update({"passes": hit[0], "matrix": hit[3], "sum": round(hit[0] + hit[3], 3), "sec": hit[1]})
    if job_points:
        out["points"] = pts
    return out


job_points = False

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets"); ap.add_argument("--methods"); ap.add_argument("--cs", default="")
    ap.add_argument("--seeds", default="0,1"); ap.add_argument("--points", action="store_true")
    ap.add_argument("--key", default="c"); ap.add_argument("--grid", default="")
    a = ap.parse_args()
    job_points = a.points
    jobs = []
    for ds in a.datasets.split(","):
        for m in a.methods.split(","):
            if a.grid:
                cfgs = json.loads(a.grid)
            else:
                cs = [None] if not a.cs else [float(x) for x in a.cs.split(",")]
                cfgs = [{} if c is None else {a.key: c} for c in cs]
            for cfg in cfgs:
                for s in a.seeds.split(","):
                    jobs.append((ds, m, cfg, int(s)))
    # biggest datasets first
    w = len(os.sched_getaffinity(0))
    print(f"{len(jobs)} runs on {w} workers", flush=True)
    with Pool(w) as pool:
        for o in pool.imap_unordered(one, jobs):
            print(json.dumps(o), flush=True)
