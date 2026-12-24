import os, sys, json, cProfile, pstats, io, time
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
B = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "adam", "bench"); sys.path.insert(0, B); sys.path.insert(0, os.path.join(B, "methods"))
import numpy as np, core, importlib
eng = importlib.import_module(sys.argv[1]); o = json.load(open(sys.argv[2]))[sys.argv[3]]; ds = sys.argv[4]; bud = float(sys.argv[5])
prob = core.load_problem(ds, "main"); rec = core.Recorder(prob, budget=bud, stop_gap=1e-12)
pr = cProfile.Profile(); t0 = time.time()
with np.errstate(all="ignore"):
    pr.enable(); eng.run_mc(prob, {}, 0, rec, dict(o, dbg=False)); pr.disable()
print("seconds", round(time.time() - t0, 2), "updates", eng.LAST.get("updates")); s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(14); print("\n".join(l[:150] for l in s.getvalue().splitlines()[6:26]))
