"""PLAIN switch setting of each engine of the lineage against adam.py: identical iterates? (seed 10, lr 1e-3, 3 passes)."""
import importlib.util
import os
import sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench"))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench", "methods"))
import numpy as np  # noqa: E402
import core  # noqa: E402
import _zp_pub, _zp_pub2, _zp_pub3, _zp_pub4  # noqa: E402,E401
spec = importlib.util.spec_from_file_location("adam_m", os.path.join(ROOT, "adam/bench/methods/adam.py"))
am = importlib.util.module_from_spec(spec)
spec.loader.exec_module(am)
for ds in ("mushrooms", "rcv1", "protein"):
    prob = core.load_problem(ds, "main", "scaled")
    prob.b = 128
    rec = core.Recorder(prob, budget=3, stop_gap=0.0)
    W0 = am.run(prob, {"lr": 1e-3}, 10, rec).copy()
    g0 = prob.grads
    for eng in (_zp_pub, _zp_pub2, _zp_pub3, _zp_pub4):
        rec = core.Recorder(prob, budget=3, stop_gap=0.0)
        W = eng.run_zp(prob, {"lr": 1e-3}, 10, rec, eng.PLAIN)
        print(ds, eng.__name__, "max|dW| =", float(np.max(np.abs(W - W0))), "grads", prob.grads, g0, "updates", rec.updates,
              flush=True)
