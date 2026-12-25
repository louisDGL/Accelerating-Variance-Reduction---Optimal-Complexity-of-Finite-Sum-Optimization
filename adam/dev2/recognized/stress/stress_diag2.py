#!/usr/bin/env python3
"""Second diagnosis: the cells of the wide shape that miss 1e-6, one internal constant changed at a time, seeds 10 to 15 (see stress_diag.py).
python3 work/stress_diag2.py CAP TAG problem:lam ..."""
import json, os, sys
import multiprocessing as mp
import stress_diag as D
D.ARMS = {"cg 30": {"cg": 30}, "matrix shape": None, "cg 100": {"cg": 100}, "tol 0.05": {"tol": 0.05}, "no own-row step": {"own": 0.0}}
if __name__ == "__main__":
    D.R.CAP = float(sys.argv[1]); cells = [x.split(":") for x in sys.argv[3:]]
    T = [(p, l, a, s) for a in D.ARMS for p, l in cells for s in range(10, 16)]
    with open(os.path.join(D.R.HERE, "out", f"diag_{sys.argv[2]}.json"), "a") as f, mp.get_context("fork").Pool(len(os.sched_getaffinity(0))) as pool:
        for r in pool.imap_unordered(D.job, T):
            if r: f.write(json.dumps(r) + "\n"); f.flush(); print(r["problem"], r["arm"], r["seed"], r["status"], r["points"][-1], flush=True)
