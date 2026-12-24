"""Sanity of the engine _ac_curv2: one short run per (dataset, switches); prints the checkpoints."""
import os, sys
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(here, "..", "adam", "bench")))
sys.path.insert(0, os.path.join(sys.path[0], "methods"))
import json, importlib, time
import core
eng = importlib.import_module("_ac_curv2")
import grid_base
for spec in sys.argv[1:]:
    ds, lr, passes, over = spec.split(":", 3)
    prob = core.load_problem(ds)
    rec = core.Recorder(prob, budget=float(passes), stop_gap=1e-6)
    t0 = time.time()
    eng.run_curv(prob, {"lr": float(lr)}, 0, rec, dict(grid_base.BASE, **json.loads(over)))
    rec.finish()
    print(ds, lr, over, "shape", eng.LAST.get("shape"), "b_imp", eng.LAST.get("b_imp"), "refreshes", eng.LAST.get("refreshes"), f"{time.time()-t0:.1f}s")
    print("   ", " ".join(f"{p[0]:.1f}:{p[2]:.1e}" for p in rec.points[1:]), "| matrix", rec.points[-1][3])
