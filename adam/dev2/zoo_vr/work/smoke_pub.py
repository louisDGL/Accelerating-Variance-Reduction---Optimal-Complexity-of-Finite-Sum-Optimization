"""Smoke test of the published files of zoo_vr: short runs, gaps, gradients per update; zv_vradam_sr against
zv_vradam (same iterates, fewer gradients). Usage: python3 work/smoke_pub.py DATASET"""
import importlib.util
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench"))
import core  # noqa: E402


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


ds = sys.argv[1]
prob = core.load_problem(ds)
prob.b = 128
for name, cfgs in (("zv_mars", [{"lr": 1e-3, "gamma": 0.025}, {"lr": 1e-2, "gamma": 0.4}]),
                   ("zv_vradam", [{"lr": 1e-3, "gamma": 0.8}, {"lr": 1e-2, "gamma": 0.8}]),
                   ("zv_vradam_sr", [{"lr": 1e-3, "gamma": 0.8}, {"lr": 1e-2, "gamma": 0.8}])):
    mod = load(name)
    for cfg in cfgs:
        rec = Rec(prob, budget=20, stop_gap=0.0)
        rec.keep = 10 ** 9
        with np.errstate(all="ignore"):
            mod.run(prob, cfg, 3, rec)
        rec.finish()
        gaps = [p[2] for p in rec.points]
        print(f"{ds:<10} {name:<13} {cfg}: 20 passes seed 3, last gap {gaps[-1]:.3e}, best {min(gaps):.3e}, "
              f"updates {rec.updates}, gradients/update {prob.grads / max(1, rec.updates):.1f}", flush=True)
a, s = load("zv_vradam"), load("zv_vradam_sr")
out = []
for mod in (a, s):
    rec = Rec(prob, budget=100, stop_gap=0.0)
    rec.keep = 300
    mod.run(prob, {"lr": 1e-2, "gamma": 0.8}, 3, rec)
    rec.finish()
    out.append((rec.kept, prob.grads))
print(f"{ds:<10} vradam vs vradam_sr, 300 updates: max |W - W'| = {np.abs(out[0][0] - out[1][0]).max():.3e} "
      f"(max |W| {np.abs(out[0][0]).max():.3e}); gradients {out[0][1]} and {out[1][1]}", flush=True)
