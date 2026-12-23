"""Rule 1a (label strict): the engine _fc_sec.py with the documented setting PLAIN against adam.py, and the
configuration of adam_visit through _fc_sec.py against adam_visit.py (engine _tas.py of design_adam_sparse).
Usage (from the root of the development copy, on the cluster): python3 work/check_fc.py [dataset ...]"""
import importlib.util
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench"))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench", "methods"))
import core  # noqa: E402
import _fc_sec  # noqa: E402


def load(name):
    spec = importlib.util.spec_from_file_location("m_" + name, os.path.join(ROOT, "adam", "bench", "methods", name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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
    return rec.kept, [p[2] for p in rec.points], prob.grads


for ds in (sys.argv[1:] or ["mushrooms", "rcv1"]):
    prob = core.load_problem(ds)
    prob.b = 128
    U = 600
    adam, av, fv = load("adam"), load("adam_visit"), load("fc_visit")
    for label, ref, fn, cfg in (
            ("PLAIN vs adam.py", adam.run, lambda p, c, s, r: _fc_sec.run_fc(p, c, s, r, _fc_sec.PLAIN), {"lr": 0.02}),
            ("fc_visit vs adam_visit.py", av.run, fv.run, {"lr": 0.4, "eps_rel": 1.0})):
        Wa, ga, ca = one(prob, ref, cfg, 3, U)
        Wb, gb, cb = one(prob, fn, cfg, 3, U)
        print(f"{ds:<10} {label:<28} seed 3, {U} updates, cfg {cfg}: max |W - W_ref| = {np.abs(Wa - Wb).max():.3e} "
              f"(max |W_ref| = {np.abs(Wa).max():.3e}); gradients charged {ca:g} and {cb:g}; checkpoints "
              f"{len(ga)} and {len(gb)}, max |gap - gap_ref| = {max(abs(x - y) for x, y in zip(ga, gb)):.3e}", flush=True)
