"""Rule 1a of the second round: the engine _amat.py with its DEFAULTS against adam/bench/methods/adam.py.
Run from the root of a private copy:  bash adam/tools/calc.sh -t 5 python3 work/check_adam.py [dataset] [passes]
Prints the number of updates and the largest entrywise difference of the final iterates."""
import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (os.path.join(ROOT, "adam", "bench"), os.path.join(ROOT, "adam", "bench", "methods")):
    sys.path.insert(0, p)
import core  # noqa: E402
import adam as adam_file  # noqa: E402
import _am_fis2 as _amat  # noqa: E402

ds = sys.argv[1] if len(sys.argv) > 1 else "mushrooms"
passes = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0
prob = core.load_problem(ds)
for lr in (1e-3, 0.05):
    for seed in (0, 1):
        rec = core.Recorder(prob, budget=passes, stop_gap=0.0)
        W1 = adam_file.run(prob, {"lr": lr}, seed, rec).copy()
        rec.finish()
        u1, gap1 = rec.updates, rec.points[-1][2]
        rec = core.Recorder(prob, budget=passes, stop_gap=0.0)
        W2 = _amat.run_amat(prob, {"lr": lr}, seed, rec, {}).copy()
        rec.finish()
        print(f"{ds} lr={lr:g} seed={seed}: {u1} and {rec.updates} updates, final gaps {gap1:.6g} and "
              f"{rec.points[-1][2]:.6g}, largest |W_adam - W_engine| = {np.abs(W1 - W2).max():.3e} "
              f"(largest |W| = {np.abs(W1).max():.3e})")
