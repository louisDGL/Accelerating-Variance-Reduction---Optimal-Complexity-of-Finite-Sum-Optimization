#!/usr/bin/env python3
"""Third diagnosis: the wide shape in double precision. The engine keeps V, the step and the conjugate gradients in single precision;
here the names float32 and ssymv that the engine sees are replaced by their double-precision versions (the file is not modified).
python3 work/stress_diag3.py CAP TAG SEEDS problem:lam ..."""
import json, os, sys, types
import multiprocessing as mp
import numpy as np
import stress_diag as D


class Double:
    """numpy, with float32 meaning float64"""
    def __getattr__(self, k):
        return np.float64 if k == "float32" else getattr(np, k)


def job(a):
    E = D.E; double = a[2].startswith("double")
    E.np = Double() if double else np
    E.blas = types.SimpleNamespace(ssymv=D.E._dsymv, dsymv=D.E._dsymv) if double else E._blas
    return D.job(a)


D.E._blas, D.E._dsymv = D.E.blas, D.E.blas.dsymv
D.ARMS = {"double": {}, "double, cg 30": {"cg": 30}}
if __name__ == "__main__":
    D.R.CAP = float(sys.argv[1]); cells = [x.split(":") for x in sys.argv[4:]]
    T = [(p, l, a, s) for p, l in cells for a in D.ARMS for s in range(10, 10 + int(sys.argv[3]))]
    with open(os.path.join(D.R.HERE, "out", f"diag_{sys.argv[2]}.json"), "a") as f, mp.get_context("fork").Pool(len(os.sched_getaffinity(0))) as pool:
        for r in pool.imap_unordered(job, T):
            if r: f.write(json.dumps(r) + "\n"); f.flush(); print(r["problem"], r["arm"], r["seed"], r["status"], r["points"][-1], flush=True)
