"""Rule 1a: the engine _ac_curv2.py with the switches _ac_curv2.ADAM against adam/bench/methods/adam.py (same iterates).
Usage (from the root of the private copy): bash adam/tools/calc.sh -t 5 python3 work/check_adam.py [dataset] [lr] [passes]"""
import os, sys
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np
here = os.path.dirname(os.path.abspath(__file__))
for cand in (os.path.join(here, "..", "adam", "bench"), os.path.join(here, "..", "..", "bench")):
    if os.path.exists(os.path.join(cand, "core.py")):
        sys.path.insert(0, os.path.abspath(cand)); break
sys.path.insert(0, os.path.join(sys.path[0], "methods"))
import core, run as R
ds = sys.argv[1] if len(sys.argv) > 1 else "phishing"
lr = float(sys.argv[2]) if len(sys.argv) > 2 else 0.02
budget = float(sys.argv[3]) if len(sys.argv) > 3 else 4
prob = core.load_problem(ds)
adam = R.load_method("adam")
import _ac_curv2 as _curv
out = []
for seed in (0, 10):
    rec = core.Recorder(prob, budget=budget, stop_gap=0.0)
    W1 = adam.run(prob, {"lr": lr}, seed, rec).copy(); rec.finish(); u1, g1 = rec.updates, [p[2] for p in rec.points]
    rec = core.Recorder(prob, budget=budget, stop_gap=0.0)
    W2 = _curv.run_curv(prob, {"lr": lr}, seed, rec, _curv.ADAM).copy(); rec.finish(); u2, g2 = rec.updates, [p[2] for p in rec.points]
    dev = float(np.abs(W1 - W2).max()); scale = float(np.abs(W1).max())
    dg = max(abs(a - b) for a, b in zip(g1, g2))
    print(f"{ds}, lr_0 = {lr}, seed {seed}: {u1} and {u2} updates, {len(g1)} checkpoints; largest entrywise difference of "
          f"the final iterates {dev:.3e} (largest entry {scale:.3g}); largest difference of the recorded gaps {dg:.3e}; "
          f"final gap {g1[-1]:.6g}")
    assert u1 == u2
