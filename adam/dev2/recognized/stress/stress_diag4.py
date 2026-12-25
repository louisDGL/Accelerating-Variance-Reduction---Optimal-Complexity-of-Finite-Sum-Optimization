#!/usr/bin/env python3
"""Fourth diagnosis: the two constants of the wide shape that differ from the matrix shape in what they lose: the threshold under which a change of
curvature is ignored (floor 1.0 in the wide shape, 0.1 in the matrix shape) and the 3 conjugate-gradient steps.
python3 work/stress_diag4.py CAP TAG SEEDS problem:lam ..."""
import json, os, sys
import multiprocessing as mp
import stress_diag as D
D.ARMS = {"floor .1, cg 30": {"floor": 0.1, "cg": 30}, "cg 30": {"cg": 30}, "floor .1": {"floor": 0.1}}
if __name__ == "__main__":
    D.R.CAP = float(sys.argv[1]); cells = [x.split(":") for x in sys.argv[4:]]
    T = [(p, l, a, s) for a in D.ARMS for p, l in cells for s in range(10, 10 + int(sys.argv[3]))]
    with open(os.path.join(D.R.HERE, "out", f"diag_{sys.argv[2]}.json"), "a") as f, mp.get_context("fork").Pool(len(os.sched_getaffinity(0))) as pool:
        for r in pool.imap_unordered(D.job, T):
            if r: f.write(json.dumps(r) + "\n"); f.flush(); print(r["problem"], r["arm"], r["seed"], r["status"], r["points"][-1], flush=True)
