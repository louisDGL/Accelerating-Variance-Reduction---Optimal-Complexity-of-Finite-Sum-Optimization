import os, sys
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
B = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "adam", "bench"); sys.path.insert(0, B); sys.path.insert(0, os.path.join(B, "methods"))
import numpy as np, core, importlib
a, b = (importlib.import_module(x) for x in sys.argv[1:3])
for ds in sys.argv[4:]:
    P = []
    for E in (a, b):
        prob = core.load_problem(ds, os.environ.get("LAM", "main")); rec = core.Recorder(prob, budget=float(sys.argv[3]), stop_gap=1e-9)
        W = E.run(prob, 10, rec); rec.finish(); P.append((W, [p[2] for p in rec.points], rec.points[-1][3]))
    print(ds, "difference of W", float(np.abs(P[0][0] - P[1][0]).max()), "same gaps", P[0][1] == P[1][1], "matrix passes", P[0][2], P[1][2])
