import os, sys
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
B = "adam/bench"; sys.path.insert(0, B); sys.path.insert(0, B + "/methods")
import numpy as np, core, _ct_adam9 as E
seen = []
old = E.Table.known
def known(self):
    r = old(self); seen.append(round(r, 4)); return r
E.Table.known = known
for ds, lam in (("px_sensorless2k", "main"), ("px_connect2k", "main"), ("phishing", "ill")):
    seen.clear(); prob = core.load_problem(ds, lam); rec = core.Recorder(prob, budget=10, stop_gap=1e-9); E.run(prob, 0, rec); rec.finish()
    print(ds, lam, "ratio exact trace / trace of H:", seen[:12], "...", seen[-5:])
