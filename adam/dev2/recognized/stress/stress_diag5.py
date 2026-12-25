#!/usr/bin/env python3
"""Fifth diagnosis: the matrix shape (exact step, all curvature above its lower threshold) forced on the problem with d = 2,001 > n = 800, which the change of
shape at D = 1,024 sends to the wide shape.  python3 work/stress_diag5.py CAP"""
import json, os, sys
import multiprocessing as mp
import stress_diag as D
D.ARMS = {"matrix shape": None}
if __name__ == "__main__":
    D.R.CAP = float(sys.argv[1]); T = [(p, l, "matrix shape", s) for s in range(10, 16) for p, l in (("st_mc_wide", "main"), ("st_mc_wide", "ill"), ("sx_w_few", "main"))]
    with open(os.path.join(D.R.HERE, "out", "diag_w5.json"), "a") as f, mp.get_context("fork").Pool(len(os.sched_getaffinity(0))) as pool:
        for r in pool.imap_unordered(D.job, T): f.write(json.dumps(r) + "\n"); f.flush(); print(r["problem"], r["lam"], r["seed"], r["status"], r["points"][-1], flush=True)
