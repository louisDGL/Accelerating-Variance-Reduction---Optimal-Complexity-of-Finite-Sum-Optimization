#!/usr/bin/env python3
"""Rule 1a for the engines of the second agent: ENGINE (default _ad_v) with the switches ENGINE.ADAM against
adam/bench/methods/adam.py, with ENGINE.TABLE_ADAM against table_adam.py, and with the switches of tad_gate.py against
tad_gate.py (engine _tad.py): same seed, same budget; largest entrywise difference of the final iterates and of the
recorded gaps. Usage: python3 work/check_adam_v.py [dataset] [passes] [engine]"""
import importlib, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench"))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench", "methods"))
import core, run as R  # noqa
ds = sys.argv[1] if len(sys.argv) > 1 else "phishing"
passes = float(sys.argv[2]) if len(sys.argv) > 2 else 6
E = importlib.import_module(sys.argv[3] if len(sys.argv) > 3 else "_ad_v")
runner = getattr(E, "run_v", None) or getattr(E, "run_u")
prob = core.load_problem(ds)
GATE = dict(E.TABLE_ADAM, est="lazy", order="strat", law="gradnorm", schedule="gate", theta=0.45)
for name, ref, opts, cfg in (("adam", "adam", E.ADAM, {"lr": 0.02}),
                             ("table_adam", "table_adam", E.TABLE_ADAM, {"lr": 0.016, "q": 0.75}),
                             ("tad_gate", "tad_gate", GATE, {"lr": 0.016, "q": 0.7})):
    mod = R.load_method(ref)
    for seed in (10, 3):
        rec1 = core.Recorder(prob, budget=passes, stop_gap=0.0)
        W1 = mod.run(prob, dict(cfg), seed, rec1).copy(); rec1.finish()
        rec2 = core.Recorder(prob, budget=passes, stop_gap=0.0)
        W2 = runner(prob, dict(cfg), seed, rec2, opts).copy(); rec2.finish()
        dg = max(abs(p[2] - q[2]) for p, q in zip(rec1.points, rec2.points))
        print(f"{ds}, {name}.py against {E.__name__} with the switches of {name}, cfg {cfg}, seed {seed}: {rec1.updates} "
              f"and {rec2.updates} updates, {len(rec1.points)} checkpoints; largest entrywise difference of the final "
              f"iterates {np.abs(W1 - W2).max():.3e} (largest entry {np.abs(W1).max():.3g}); largest difference of the "
              f"recorded gaps {dg:.3e}; final gap {rec1.points[-1][2]:.6e} and {rec2.points[-1][2]:.6e}")
