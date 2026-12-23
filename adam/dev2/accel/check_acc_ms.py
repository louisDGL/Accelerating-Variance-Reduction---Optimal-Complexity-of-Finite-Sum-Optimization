"""The engine _acc_ms_gate.py against _ms_one_v2.py (lineage merge_strict): same iterates with the gate off, on a
matrix-shape and on a diagonal-shape dataset, and with the gate ON on a diagonal-shape dataset (the gate acts in
the matrix shape only). Usage: python3 work/check_acc_ms.py [dataset ...] (through the cluster helper)."""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench"))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench", "methods"))
import core  # noqa: E402
import _acc_ms_gate  # noqa: E402
import _ms_one_v2  # noqa: E402
import acc_ms_gate  # noqa: E402
import ms_adam_one_v2  # noqa: E402


class Rec(core.Recorder):
    keep, kept = 0, None

    def after_update(self, W):
        super().after_update(W)
        if self.updates == self.keep:
            self.kept = W.copy()
            self.stop = True


def one(prob, fn, cfg, seed, updates):
    rec = Rec(prob, budget=100, stop_gap=0.0)
    rec.keep = updates
    with np.errstate(all="ignore"):
        fn(prob, cfg, seed, rec)
    rec.finish()
    return rec.kept, [p[2] for p in rec.points], prob.grads, prob.matrix


BASE = ms_adam_one_v2.FIXED
OFF = dict(acc_ms_gate.FIXED, gate=False)
ON = acc_ms_gate.FIXED
for ds in (sys.argv[1:] or ["mushrooms", "sensorless", "rcv1"]):
    prob = core.load_problem(ds)
    prob.b = 128
    U = 600
    cfg = {"lr": 0.1}
    Wa, ga, ca, ma = one(prob, lambda p, c, s, r: _ms_one_v2.run_one(p, c, s, r, BASE), cfg, 3, U)
    for label, opts in (("gate off", OFF), ("gate ON", ON)):
        Wb, gb, cb, mb = one(prob, lambda p, c, s, r: _acc_ms_gate.run_one(p, c, s, r, opts), cfg, 3, U)
        print(f"{ds:<10} {label:<8} vs _ms_one_v2.py, seed 3, {U} updates, lr 0.1: max |W - W_ref| = "
              f"{np.abs(Wa - Wb).max():.3e} (max |W_ref| = {np.abs(Wa).max():.3e}); gradients {ca:g} and {cb:g}; "
              f"matrix passes {ma:.4g} and {mb:.4g}; restarts {_acc_ms_gate.LAST.get('restarts')}")
