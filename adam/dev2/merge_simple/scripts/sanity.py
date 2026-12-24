"""Sanity run of a method file on the code paths of the engine (a few passes each, default cfg, seed 0)."""
import os, sys, time
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
here = os.path.dirname(os.path.abspath(__file__))
B = os.path.abspath(os.path.join(here, "..", "adam", "bench"))
sys.path.insert(0, B); sys.path.insert(0, os.path.join(B, "methods"))
import core, run as R
meth = sys.argv[1]
mod = R.load_method(meth)
for ds, budget in (("rcv1", 3), ("mnist", 2), ("protein", 3), ("sensorless", 3), ("codrna", 3), ("shuttle", 3)):
    prob = core.load_problem(ds)
    t0 = time.time()
    r = R.execute(prob, mod, None, 0, budget=budget, stop_gap=1e-6)
    eng = [v for k, v in vars(mod).items() if k.startswith("_msi")][0]
    print(ds, r["status"], "points:", [(p[0], p[2], p[3]) for p in r["points"][-3:]], "loop s", r["seconds"],
          dict(eng.LAST), f"wall {time.time() - t0:.1f}", flush=True)
