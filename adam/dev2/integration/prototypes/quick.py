import os, sys, time
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
B = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "adam", "bench"); sys.path.insert(0, B); sys.path.insert(0, os.path.join(B, "methods"))
import numpy as np, core, importlib
E = importlib.import_module(sys.argv[1]); prob = core.load_problem(sys.argv[2], os.environ.get("LAM", "main")); rec = core.Recorder(prob, budget=float(sys.argv[3]), stop_gap=1e-9)
t = time.time(); E.run(prob, 0, rec); rec.finish()
print(sys.argv[1:4], " ".join(f"{p[0]:.1f}+{p[3]:.1f}:{p[2]:.0e}" for p in rec.points[::4]), E.LAST, f"{time.time()-t:.0f} s")
