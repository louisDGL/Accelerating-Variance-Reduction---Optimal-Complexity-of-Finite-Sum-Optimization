"""Check of the importable estimator _zv_vr.VisitTable: a loop with the step of adam_visit (beta 0.9/0.99, table
second moment, relative eps, gauge, constant lr) built on VisitTable must give the iterates of adam_visit
(imp_share = 0) and of zv_e_visit_imp (imp_share = 0.5). Usage: python3 work/check_vr.py DATASET [U]"""
import importlib.util
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench"))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench", "methods"))
import core  # noqa: E402
import _zv_vr  # noqa: E402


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


def loop(prob, cfg, seed, rec, imp_share):
    est = _zv_vr.VisitTable(prob, seed, imp_share=imp_share)
    W = np.zeros((prob.K, prob.d))
    m, v = np.zeros_like(W), np.zeros_like(W)
    b1, b2, lr = 0.9, 0.99, cfg["lr"]
    t = 0
    while not rec.stop and rec.room(prob.b):
        g = est.next(W)
        t += 1
        m *= b1
        m += (1 - b1) * g
        v *= b2
        v += (1 - b2) * est.fisher()
        mh, vh = m / (1 - b1 ** t), v / (1 - b2 ** t)
        den = np.sqrt(vh)
        pos_v = vh[vh > 0]
        e = cfg["eps_rel"] * (float(pos_v.mean()) ** 0.5 if pos_v.size else 0.0)
        step = lr * mh / (den + e)
        core.gauge(step)
        W -= step
        rec.after_update(W)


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
cfg = {"lr": 0.4, "eps_rel": 1.0}
for label, ref, share in (("adam_visit", load("adam_visit").run, 0.0), ("zv_e_visit_imp", load("zv_e_visit_imp").run, 0.5)):
    Wa, ca = one(prob, ref, cfg, 3, U)
    Wb, cb = one(prob, lambda p, c, s, r: loop(p, c, s, r, share), cfg, 3, U)
    print(f"{ds:<10} VisitTable(imp_share={share}) loop vs {label}, seed 3, {U} updates: max |W - W_ref| = "
          f"{np.abs(Wa - Wb).max():.3e} (max |W_ref| {np.abs(Wa).max():.3e}); gradients {ca:g} and {cb:g}", flush=True)
