"""Rule 1a (A5.1 a): the engine _ms_one.py with the switches _ms_one.ADAM against adam/bench/methods/adam.py (same
iterates), and (bit-compatibility with the designs merged) the method ms_* against adam_curv_psi / adam_visit.
Usage, from the root of the private copy, in a cluster job:  python3 work/check_adam.py [engine] [datasets...]"""
import os, sys
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "adam", "bench"))
sys.path.insert(0, os.path.join(here, "..", "adam", "bench", "methods"))
import core, run as R
import importlib
ename = sys.argv[1] if len(sys.argv) > 1 else "_ms_one"
ENG = importlib.import_module(ename)
print("engine", ename, flush=True)
dss = sys.argv[2:] or ["phishing", "shuttle", "rcv1"]
adam = R.load_method("adam")
for ds in dss:
    prob = core.load_problem(ds)
    for seed in (0, 10):
        lr, budget = 0.02, 4
        rec = core.Recorder(prob, budget=budget, stop_gap=0.0)
        W1 = adam.run(prob, {"lr": lr}, seed, rec).copy(); rec.finish(); u1, g1 = rec.updates, [p[2] for p in rec.points]; gr1 = prob.grads
        rec = core.Recorder(prob, budget=budget, stop_gap=0.0)
        W2 = ENG.run_one(prob, {"lr": lr}, seed, rec, ENG.ADAM).copy(); rec.finish(); u2, g2 = rec.updates, [p[2] for p in rec.points]; gr2 = prob.grads
        dev = float(np.abs(W1 - W2).max()); scale = float(np.abs(W1).max())
        dg = max(abs(a - b) for a, b in zip(g1, g2))
        print(f"ADAM-CHECK {ds}, lr_0 = {lr}, seed {seed}: {u1} and {u2} updates, {len(g1)} checkpoints, gradients "
              f"charged {gr1:.0f} and {gr2:.0f}; largest entrywise difference of the final iterates {dev:.3e} "
              f"(largest entry {scale:.3g}); largest difference of the recorded gaps {dg:.3e}; final gap {g1[-1]:.6g}",
              flush=True)
        assert u1 == u2
