"""Rule 1a for the engine _acc_curv.py: with the setting ADAM it gives the iterates of adam.py, and with the
switches of adam_curv_psi (every added switch off) those of the engine _curv.py of design_adam_curv.
Usage (root of the development copy, through the cluster helper): python3 work/check_acc_curv.py [dataset ...]"""
import importlib.util
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench"))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench", "methods"))
import core  # noqa: E402
import _acc_curv  # noqa: E402
import _curv  # noqa: E402
import adam_curv_psi  # noqa: E402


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
    return rec.kept, [p[2] for p in rec.points], prob.grads, prob.matrix


PSI = adam_curv_psi.FIXED
for ds in (sys.argv[1:] or ["mushrooms", "shuttle"]):
    prob = core.load_problem(ds)
    prob.b = 128
    U = 600
    adam = load("adam")
    for label, ref, opts, cfg in (
            ("ADAM vs adam.py", adam.run, _acc_curv.ADAM, {"lr": 0.02}),
            ("psi switches vs _curv.py", lambda p, c, s, r: _curv.run_curv(p, c, s, r, PSI), PSI, {"lr": 0.1})):
        Wa, ga, ca, ma = one(prob, ref, cfg, 3, U)
        Wb, gb, cb, mb = one(prob, lambda p, c, s, r: _acc_curv.run_curv(p, c, s, r, opts), cfg, 3, U)
        print(f"{ds:<10} {label:<26} seed 3, {U} updates, cfg {cfg}: max |W - W_ref| = {np.abs(Wa - Wb).max():.3e} "
              f"(max |W_ref| = {np.abs(Wa).max():.3e}); gradients charged {ca:g} and {cb:g}; matrix passes {ma:.4g} "
              f"and {mb:.4g}; checkpoints {len(ga)} and {len(gb)}, max |gap - gap_ref| = "
              f"{max(abs(x - y) for x, y in zip(ga, gb)):.3e}")
