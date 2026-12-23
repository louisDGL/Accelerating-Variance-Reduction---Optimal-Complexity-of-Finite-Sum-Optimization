"""Rule 1a for the engine _acc_tas.py: with every new switch off it gives the iterates of adam.py (setting PLAIN),
of table_adam.py (TABLE_ADAM) and of the engine _tas.py with the switches of adam_visit (same floats expected).
Usage (root of the development copy, through the cluster helper): python3 work/check_acc.py [dataset ...]"""
import importlib.util
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench"))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench", "methods"))
import core  # noqa: E402
import _acc_tas  # noqa: E402
import _tas  # noqa: E402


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


VISIT = load("adam_visit").SPEC["fixed"]
for ds in (sys.argv[1:] or ["mushrooms", "rcv1"]):
    prob = core.load_problem(ds)
    prob.b = 128
    U = 600
    adam, tadam = load("adam"), load("table_adam")
    for label, ref, opts, cfg in (
            ("PLAIN vs adam.py", adam.run, _acc_tas.PLAIN, {"lr": 0.02}),
            ("TABLE_ADAM vs table_adam.py", tadam.run, _acc_tas.TABLE_ADAM, {"lr": 0.016, "q": 0.75}),
            ("visit switches vs _tas.py", lambda p, c, s, r: _tas.run_tas(p, c, s, r, VISIT), VISIT,
             {"lr": 0.4, "eps_rel": 1.0})):
        Wa, ga, ca = one(prob, ref, cfg, 3, U)
        Wb, gb, cb = one(prob, lambda p, c, s, r: _acc_tas.run_tas(p, c, s, r, opts), cfg, 3, U)
        print(f"{ds:<10} {label:<28} seed 3, {U} updates, cfg {cfg}: max |W - W_ref| = {np.abs(Wa - Wb).max():.3e} "
              f"(max |W_ref| = {np.abs(Wa).max():.3e}); gradients charged {ca:g} and {cb:g}; checkpoints "
              f"{len(ga)} and {len(gb)}, max |gap - gap_ref| = {max(abs(x - y) for x, y in zip(ga, gb)):.3e}")
