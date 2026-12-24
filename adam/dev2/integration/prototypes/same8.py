import os, sys
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
B = "adam/bench"; sys.path.insert(0, B); sys.path.insert(0, B + "/methods")
import numpy as np, core, _ct_adam8 as A, _ct_adam11 as C
for ds, lam in (("mushrooms", "ill"), ("px_shuttle2k", "main"), ("px_connect2k", "main"), ("phishing", "main")):
    P = []
    for E, o in ((A, {"backlog": 1e9}), (C, {})):
        prob = core.load_problem(ds, lam); rec = core.Recorder(prob, budget=8, stop_gap=1e-9); W = E.run(prob, 11, rec, o); rec.finish(); P.append((W, rec.points[-1]))
    print(ds, lam, "difference", float(np.abs(P[0][0] - P[1][0]).max()), P[1][1][:4])
