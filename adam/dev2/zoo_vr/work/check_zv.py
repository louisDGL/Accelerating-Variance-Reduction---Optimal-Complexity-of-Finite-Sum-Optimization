"""Checks of the engine _zv_est.py (lineage zoo_vr). Run from the root of the private copy, on the cluster.
1. est="visit" against adam_visit (engine _tas.py of design_adam_sparse): same cfg, same seed, U updates, iterates.
2. PLAIN against adam/bench/methods/adam.py (rule 1a of Amendment 5).
3. every estimator: a run of P passes on seed 3, gap at the end, gradients charged per update.
Usage: python3 work/check_zv.py DATASET [U] [P]"""
import importlib.util
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench"))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench", "methods"))
import core  # noqa: E402
import _zv_est  # noqa: E402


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


def one(prob, fn, cfg, seed, updates, budget=100):
    rec = Rec(prob, budget=budget, stop_gap=0.0)
    rec.keep = updates
    with np.errstate(all="ignore"):
        fn(prob, cfg, seed, rec)
    rec.finish()
    return rec.kept, [p[2] for p in rec.points], prob.grads, rec


ds = sys.argv[1]
U = int(sys.argv[2]) if len(sys.argv) > 2 else 600
P = float(sys.argv[3]) if len(sys.argv) > 3 else 10
prob = core.load_problem(ds)
prob.b = 128
av, adam = load("adam_visit"), load("adam")
cfg = {"lr": 0.4, "eps_rel": 1.0}
Wa, ga, ca, _ = one(prob, av.run, cfg, 3, U)
Wb, gb, cb, _ = one(prob, lambda p, c, s, r: _zv_est.run_est(p, c, s, r, dict(_zv_est.BASE, est="visit")), cfg, 3, U)
print(f"{ds:<10} visit vs adam_visit, seed 3, {U} updates, cfg {cfg}: max |W - W_ref| = {np.abs(Wa - Wb).max():.3e} "
      f"(max |W_ref| = {np.abs(Wa).max():.3e}); grads {ca:g} and {cb:g}; max |gap - gap_ref| = "
      f"{max(abs(x - y) for x, y in zip(ga, gb)):.3e} over {min(len(ga), len(gb))} checkpoints", flush=True)
cfgp = {"lr": 0.02}
Wa, ga, ca, _ = one(prob, adam.run, cfgp, 3, U)
Wb, gb, cb, _ = one(prob, lambda p, c, s, r: _zv_est.run_est(p, c, s, r, _zv_est.PLAIN), cfgp, 3, U)
print(f"{ds:<10} PLAIN vs adam.py, seed 3, {U} updates, cfg {cfgp}: max |W - W_ref| = {np.abs(Wa - Wb).max():.3e} "
      f"(max |W_ref| = {np.abs(Wa).max():.3e}); grads {ca:g} and {cb:g}; max |gap - gap_ref| = "
      f"{max(abs(x - y) for x, y in zip(ga, gb)):.3e}", flush=True)
for e in ("visit", "saga_rr0", "sag", "avrg", "saga", "lsvrg", "page", "storm"):
    _, gaps, gr, rec = one(prob, lambda p, c, s, r: _zv_est.run_est(p, c, s, r, dict(_zv_est.BASE, est=e)), cfg, 3,
                           10 ** 9, budget=P)
    print(f"{ds:<10} {e:<9} {P:g} passes seed 3: last gap {gaps[-1]:.3e}, best {min(gaps):.3e}, updates "
          f"{rec.updates}, gradients/update {gr / max(1, rec.updates):.1f}", flush=True)
