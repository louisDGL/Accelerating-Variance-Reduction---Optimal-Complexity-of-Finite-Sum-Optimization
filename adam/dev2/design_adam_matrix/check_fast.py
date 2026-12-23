"""Fast path (one inverse) against the eigenbasis path of _amat.py: same iterates up to rounding.
   bash adam/tools/calc.sh -t 5 python3 work/check_fast.py [dataset]"""
import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(ROOT, "adam", "bench"), os.path.join(ROOT, "adam", "bench", "methods")):
    sys.path.insert(0, p)
import core, _amat
ds = sys.argv[1] if len(sys.argv) > 1 else "phishing"
prob = core.load_problem(ds)
for extra in ({}, {"_beta2s": None}, {"_cls": "trace"}):
    out = []
    for fast in (True, False):
        rec = core.Recorder(prob, budget=4, stop_gap=0.0)
        W = _amat.RUN(prob, dict({"lr": 1.0, "rho": 0.1, "T": 1.0, "_fast": fast}, **extra), 0, rec).copy()
        rec.finish(); out.append((W, rec.updates, rec.points[-1][2], rec.elapsed))
    print(ds, extra, f"updates {out[0][1]}/{out[1][1]}, final gaps {out[0][2]:.6e} / {out[1][2]:.6e}, "
          f"largest |W_fast - W_eig| = {np.abs(out[0][0]-out[1][0]).max():.2e} (largest |W| {np.abs(out[0][0]).max():.2e}), "
          f"loop seconds {out[0][3]:.2f} / {out[1][3]:.2f}")
