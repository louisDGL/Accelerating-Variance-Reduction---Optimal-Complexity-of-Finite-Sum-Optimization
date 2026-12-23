"""Checks of the lineage zoo_momentum (run on the cluster from the root of the private copy):
 (1) _zm_pub law "adam" against adam/bench/methods/adam.py (same iterates);
 (2) _zm_tv with its new switches neutral against _tas.run_tas with the FIXED of adam_visit (same iterates);
 (3) one smoke run of every published law and every table-fed law (no crash, finite gaps).
Usage: python3 work/check_zm.py [dataset ...]"""
import importlib.util
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench"))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench", "methods"))
import core  # noqa: E402
import _tas  # noqa: E402
import _zm_pub  # noqa: E402
import _zm_tv  # noqa: E402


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
    prob.grads = 0
    prob.matrix = 0.0
    rec = Rec(prob, budget=100, stop_gap=0.0)
    rec.keep = updates
    with np.errstate(all="ignore"):
        fn(prob, cfg, seed, rec)
    rec.finish()
    return rec.kept, [p[2] for p in rec.points], prob.grads


def full(prob, fn, cfg, seed, passes=40):
    prob.grads = 0
    prob.matrix = 0.0
    rec = core.Recorder(prob, budget=passes, stop_gap=0.0)
    with np.errstate(all="ignore"):
        fn(prob, cfg, seed, rec)
    rec.finish()
    pts = rec.points
    first = {}
    for tgt in (1e-3, 1e-6):
        hit = [p[0] for p in pts if p[2] <= tgt]
        first[tgt] = hit[0] if hit else None
    return first, pts[-1][2]


for ds in (sys.argv[1:] or ["mushrooms"]):
    prob = core.load_problem(ds)
    prob.b = 128
    adam = load("adam")
    Wa, ga, ca = one(prob, adam.run, {"lr": 0.02}, 3, 600)
    Wb, gb, cb = one(prob, lambda p, c, s, r: _zm_pub.run_pub(p, c, s, r, "adam"), {"lr": 0.02}, 3, 600)
    print(f"{ds} (1) _zm_pub adam vs adam.py, seed 3, 600 updates: max|dW| = {np.abs(Wa - Wb).max():.3e} "
          f"(max|W| {np.abs(Wa).max():.3e}); grads {ca} {cb}; max|dgap| {max(abs(x - y) for x, y in zip(ga, gb)):.3e}",
          flush=True)
    av = load("adam_visit")
    cfg = {"lr": 0.4, "eps_rel": 1.0}
    Wa, ga, ca = one(prob, lambda p, c, s, r: _tas.run_tas(p, c, s, r, av.FIXED), cfg, 3, 600)
    Wb, gb, cb = one(prob, lambda p, c, s, r: _zm_tv.run_tv(p, c, s, r, av.FIXED), cfg, 3, 600)
    print(f"{ds} (2) _zm_tv neutral vs _tas (adam_visit FIXED), seed 3, 600 updates: max|dW| = "
          f"{np.abs(Wa - Wb).max():.3e} (max|W| {np.abs(Wa).max():.3e}); grads {ca} {cb}; "
          f"max|dgap| {max(abs(x - y) for x, y in zip(ga, gb)):.3e}", flush=True)
    for law in ["nadam", "amsgrad", "adabelief", "adan", "adopt", "ademamix", "lion"]:
        for lr in ([1e-3, 1e-2, 1e-1] if law != "lion" else [1e-4, 1e-3, 1e-2]):
            f, last = full(prob, lambda p, c, s, r: _zm_pub.run_pub(p, c, s, r, law), {"lr": lr}, 0, 40)
            print(f"{ds} (3) pub {law:<9} lr {lr:g}: passes to 1e-3 {f[1e-3]}, to 1e-6 {f[1e-6]}, gap at 40 passes {last:.3e}",
                  flush=True)
    for name, extra in [("adam_visit", {}), ("nesterov", {"law1": "nesterov"}), ("adan", {"law1": "adan"}),
                        ("ademamix", {"law1": "ademamix"}), ("adopt", {"order1": "adopt"}),
                        ("belief", {"second": "belief"}), ("fisher_c", {"second": "fisher_c"}),
                        ("vmax", {"vmax": True})]:
        opts = dict(av.FIXED, **extra)
        for lr in [0.1, 0.2, 0.4, 0.8]:
            f, last = full(prob, lambda p, c, s, r: _zm_tv.run_tv(p, c, s, r, opts), {"lr": lr, "eps_rel": 1.0}, 0, 40)
            print(f"{ds} (3) tv {name:<10} lr {lr:g} eps_rel 1: passes to 1e-3 {f[1e-3]}, to 1e-6 {f[1e-6]}, "
                  f"gap at 40 passes {last:.3e}", flush=True)
