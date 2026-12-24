"""Check of the engine _msi_two.py against _msi_one.py: same iterates when the shape is "full" or "diag".
Run from the root of the private copy, in a cluster job: python3 work/check2.py"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (os.path.join(ROOT, "adam", "bench"), os.path.join(ROOT, "adam", "bench", "methods")):
    sys.path.insert(0, p)
import core  # noqa: E402
import adam as adam_file  # noqa: E402
import _msi_one  # noqa: E402
import _msi_two  # noqa: E402

FX = {"imp": "psi", "full_max": 1024, "cost_mult": 2.0}
for ds, lr, passes in (("shuttle", 0.3, 4.0), ("phishing", 0.3, 4.0), ("rcv1", 0.4, 3.0), ("mnist", 0.2, 2.0)):
    prob = core.load_problem(ds)
    out = []
    for eng, fn in ((_msi_one, _msi_one.run_msi), (_msi_two, _msi_two.run_msi)):
        fx = dict(FX, shape="diag") if (ds == "mnist") else FX       # mnist: the diagonal shape forced in both
        rec = core.Recorder(prob, budget=passes, stop_gap=0.0)
        W = fn(prob, {"lr": lr}, 0, rec, fx).copy()
        rec.finish()
        out.append((W, rec.updates, rec.points[-1][2], dict(eng.LAST)["shape"]))
    print(f"{ds}: shapes {out[0][3]} and {out[1][3]}, {out[0][1]} and {out[1][1]} updates, final gaps {out[0][2]:.6g} and "
          f"{out[1][2]:.6g}, largest |W_one - W_two| = {np.abs(out[0][0] - out[1][0]).max():.3e}", flush=True)
prob = core.load_problem("phishing")
rec = core.Recorder(prob, budget=3.0, stop_gap=0.0)
W1 = adam_file.run(prob, {"lr": 0.02}, 0, rec).copy(); rec.finish()
rec = core.Recorder(prob, budget=3.0, stop_gap=0.0)
W2 = _msi_two.run_msi(prob, {"lr": 0.02}, 0, rec, _msi_two.PLAIN_ADAM).copy(); rec.finish()
print(f"plain Adam, phishing, lr 0.02, seed 0, engine _msi_two: largest |W_adam - W_engine| = {np.abs(W1 - W2).max():.3e}")
