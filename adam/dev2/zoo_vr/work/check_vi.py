"""zv_vi against adam_visit (psi < 1/2) or zv_e_visit_imp (psi >= 1/2), and _zv_est.PLAIN against adam.py, on the
final engine. Usage: python3 work/check_vi.py DATASET [U]"""
import importlib.util
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench"))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench", "methods"))
import core  # noqa: E402
import _zv_est  # noqa: E402
import _zv_est2  # noqa: E402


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


def one(prob, fn, cfg, seed, U):
    rec = Rec(prob, budget=100, stop_gap=0.0)
    rec.keep = U
    fn(prob, cfg, seed, rec)
    rec.finish()
    return rec.kept, prob.grads


ds = sys.argv[1]
U = int(sys.argv[2]) if len(sys.argv) > 2 else 1500
prob = core.load_problem(ds)
prob.b = 128
r = prob.feature_stats()[0]
psi = 1 - float(r.mean()) ** 2 / float((r * r).mean())
ref = "adam_visit" if psi < 0.5 else "zv_e_visit_imp"
cfg = {"lr": 0.4, "eps_rel": 1.0}
Wa, ca = one(prob, load(ref).run, cfg, 3, U)
Wb, cb = one(prob, load("zv_vi").run, cfg, 3, U)
print(f"{ds:<10} psi {psi:.3f}: zv_vi vs {ref}, seed 3, {U} updates: max |W - W_ref| = {np.abs(Wa - Wb).max():.3e} "
      f"(max |W_ref| {np.abs(Wa).max():.3e}); gradients {ca:g} and {cb:g}", flush=True)
Wa, ca = one(prob, load("adam").run, {"lr": 0.02}, 3, 600)
Wb, cb = one(prob, lambda p, c, s, rr: _zv_est.run_est(p, c, s, rr, _zv_est.PLAIN), {"lr": 0.02}, 3, 600)
print(f"{ds:<10} PLAIN vs adam.py, seed 3, 600 updates: max |W - W_ref| = {np.abs(Wa - Wb).max():.3e}; gradients "
      f"{ca:g} and {cb:g}", flush=True)
Wa, ca = one(prob, load("adam").run, {"lr": 0.02}, 3, 600)
Wb, cb = one(prob, lambda p, c, s, rr: _zv_est2.run_est(p, c, s, rr, _zv_est2.PLAIN), {"lr": 0.02}, 3, 600)
print(f"{ds:<10} _zv_est2.PLAIN vs adam.py, seed 3, 600 updates: max |W - W_ref| = {np.abs(Wa - Wb).max():.3e}; "
      f"gradients {ca:g} and {cb:g}", flush=True)
Wa, ca = one(prob, load("zv_vi").run, cfg, 3, U)
Wb, cb = one(prob, lambda p, c, s, rr: _zv_est2.run_est(p, c, s, rr, dict(_zv_est2.BASE, est="visit_imp", imp_rule="cv1")), cfg, 3, U)
print(f"{ds:<10} _zv_est2 (clip None) vs zv_vi, seed 3, {U} updates: max |W - W_ref| = {np.abs(Wa - Wb).max():.3e}", flush=True)
