#!/usr/bin/env python3
"""Last runs: the cell sx_w_scales at lam = 1e-2/n, made again with the valid reference value of ref_newton.py; then kappa 1/2 and 2 on the first set
(matrix shape), b = 128.  python3 work/stress_run3.py CAP"""
import json, os, sys
import multiprocessing as mp
import stress_run2 as Q
R, S2 = Q.R, Q.S2
R.CAP = float(sys.argv[1])
c = ("sx_w_scales", "ill", 128)
T = [(*c, "ct", (q, s)) for q in (1.0, 0.5, 2.0) for s in R.SEEDS] + [(*c, w, None) for w in ("adamx", "saga", "lbfgs")]
skip = ("st_mc_k26", "st_mc_k46", "st_mc_wide", "st_mc_k20", "st_mnist3k")
T += [(p, l, 128, "ct", (q, s)) for p in S2.A.SETS if p not in skip for l in R.core.LAMS for q in (0.5, 2.0) for s in R.SEEDS]
with open(os.path.join(R.HERE, "out", "last_0of1.jsonl"), "a") as f, mp.get_context("fork").Pool(len(os.sched_getaffinity(0)), maxtasksperchild=40) as pool:
    for r in pool.imap_unordered(Q.task, T):
        f.write(json.dumps(r) + "\n"); f.flush(); print(r["problem"], r["lam"], r["what"], r["arg"], r["wall"], r.get("error", ""), flush=True)
