"""python3 work/trace.py ENGINE ARMS.json ARM DATASET SEED BUDGET: gap at each 1/8 pass of one run."""
import os, sys, json
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
B = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "adam", "bench"); sys.path.insert(0, B); sys.path.insert(0, os.path.join(B, "methods"))
import numpy as np, core, importlib
core.checkpoint_grid = lambda budget: [0.03125 * i for i in range(1, 9)] + [0.25 + 0.125 * i for i in range(1, int(8 * budget) - 1)]
eng = importlib.import_module(sys.argv[1]); arms = json.load(open(sys.argv[2])); lab, ds, seed, bud = sys.argv[3], sys.argv[4], int(sys.argv[5]), float(sys.argv[6])
o = dict(arms[lab])
for kv in sys.argv[7:]:
    k, v = kv.split("="); o[k] = v if k in ("met", "wt") else float(v)
prob = core.load_problem(ds, os.environ.get("LAM", "main")); rec = core.Recorder(prob, budget=bud, stop_gap=1e-9)
with np.errstate(all="ignore"): eng.run_mc(prob, {}, seed, rec, dict(o, dbg=False))
rec.finish()
print(" ".join(f"{p[0]:.2f}:{p[2]:.0e}" for p in rec.points)); print(eng.LAST)
