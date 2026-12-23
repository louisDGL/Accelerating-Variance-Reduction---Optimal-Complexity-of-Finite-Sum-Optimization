#!/usr/bin/env python3
"""Rule 1a: the engine _tad.py with the switches _tad.ADAM against adam/bench/methods/adam.py, and with _tad.TABLE_ADAM
against adam/bench/methods/table_adam.py: same seed, same budget, largest entrywise difference of the final iterates
and of the recorded gaps. Usage: python3 work/check_adam.py [dataset] [passes]"""
import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench"))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench", "methods"))
import core, run as R  # noqa
import _tad  # noqa
ds = sys.argv[1] if len(sys.argv) > 1 else "phishing"
passes = float(sys.argv[2]) if len(sys.argv) > 2 else 6
prob = core.load_problem(ds)
for name, ref, opts, cfg in (("adam", "adam", _tad.ADAM, {"lr": 0.02}),
                             ("table_adam", "table_adam", _tad.TABLE_ADAM, {"lr": 0.016, "q": 0.75})):
    mod = R.load_method(ref)
    for seed in (10, 3):
        rec1 = core.Recorder(prob, budget=passes, stop_gap=0.0)
        W1 = mod.run(prob, dict(cfg), seed, rec1).copy(); rec1.finish()
        rec2 = core.Recorder(prob, budget=passes, stop_gap=0.0)
        W2 = _tad.run_tad(prob, dict(cfg), seed, rec2, opts).copy(); rec2.finish()
        dg = max(abs(p[2] - q[2]) for p, q in zip(rec1.points, rec2.points))
        print(f"{ds}, {name}.py against _tad with the switches of {name}, cfg {cfg}, seed {seed}: {rec1.updates} and "
              f"{rec2.updates} updates, {len(rec1.points)} checkpoints; largest entrywise difference of the final "
              f"iterates {np.abs(W1 - W2).max():.3e} (largest entry {np.abs(W1).max():.3g}); largest difference of the "
              f"recorded gaps {dg:.3e}; final gap {rec1.points[-1][2]:.6e} and {rec2.points[-1][2]:.6e}")
