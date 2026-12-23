"""Lineage zoo_momentum, second checks and paired first looks (cluster job, from the root of the private copy).
 (1) _zm_tad with nest False against _tad (tad_floor's switches, both step forms), mushrooms, seed 3, 600 updates;
 (2) _zm_curv with nest False against _curv (adam_curv_psi's FIXED), mushrooms, seed 3, 600 updates;
 (3) paired runs, seeds 0 and 1 (tuning seeds), at the configuration the evaluator selected for the base method:
     base method and its Nesterov variant, passes to 1e-6 (run stops at 1e-6, budget 100)."""
import importlib.util
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench"))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench", "methods"))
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


def one(prob, fn, cfg, seed, updates):
    rec = Rec(prob, budget=100, stop_gap=0.0)
    rec.keep = updates
    with np.errstate(all="ignore"):
        fn(prob, cfg, seed, rec)
    rec.finish()
    return rec.kept, [p[2] for p in rec.points], prob.grads, prob.matrix


def checks():
    import _tad, _zm_tad, _curv, _zm_curv  # noqa
    prob = core.load_problem("mushrooms")
    prob.b = 128
    tf = load("tad_floor")
    for q in (0.4, 0.9):
        cfg = {"lr": 0.0381, "q": q}
        cfg2 = dict(cfg, c=prob.b ** 0.5, _feed="noise", _schedule="geo") if q > 0.8 else dict(cfg, _feed="g2", _schedule="gate")
        a = one(prob, lambda p, c, s, r: _tad.run_tad(p, c, s, r, tf.SPEC["fixed"]), cfg2, 3, 600)
        b = one(prob, lambda p, c, s, r: _zm_tad.run_tad(p, c, s, r, tf.SPEC["fixed"]), cfg2, 3, 600)
        print(f"(1) _zm_tad(nest False) vs _tad, tad_floor q={q}: max|dW| = {np.abs(a[0] - b[0]).max():.3e} "
              f"(max|W| {np.abs(a[0]).max():.3e}); grads {a[2]} {b[2]}; max|dgap| {max(abs(x - y) for x, y in zip(a[1], b[1])):.3e}", flush=True)
    ac = load("adam_curv_psi")
    cfg = {"lr": 0.6169}
    a = one(prob, lambda p, c, s, r: _curv.run_curv(p, c, s, r, ac.FIXED), cfg, 3, 600)
    b = one(prob, lambda p, c, s, r: _zm_curv.run_curv(p, c, s, r, ac.FIXED), cfg, 3, 600)
    print(f"(2) _zm_curv(nest False) vs _curv, adam_curv_psi: max|dW| = {np.abs(a[0] - b[0]).max():.3e} "
          f"(max|W| {np.abs(a[0]).max():.3e}); grads {a[2]} {b[2]}; matrix {a[3]} {b[3]}; "
          f"max|dgap| {max(abs(x - y) for x, y in zip(a[1], b[1])):.3e}", flush=True)


def paired(job):
    method, ds, cfg, seed = job
    prob = core.load_problem(ds)
    prob.b = 128
    mod = load(method)
    rec = core.Recorder(prob, budget=100, stop_gap=1e-6)
    with np.errstate(all="ignore"):
        mod.run(prob, dict(cfg), seed, rec)
    rec.finish()
    hit = [p for p in rec.points if p[2] <= 1e-6]
    if hit:
        return job, hit[0][0] + hit[0][3], hit[0][0], hit[0][3], rec.points[-1][2]
    return job, None, None, None, rec.points[-1][2]


SEL_TAD = {"mushrooms": {"lr": 0.0381, "q": 0.4}, "shuttle": {"lr": 0.1522, "q": 0.7}, "w8a": {"lr": 0.002, "q": 0.7},
           "ijcnn1": {"lr": 0.0381, "q": 0.244}, "connect4": {"lr": 0.0381, "q": 0.9702},
           "realsim": {"lr": 0.0381, "q": 0.4}, "mnist": {"lr": 0.0135, "q": 0.622}}
SEL_CURV = {"mushrooms": {"lr": 0.6169}, "phishing": {"lr": 0.0917}, "protein": {"lr": 0.0162},
            "w8a": {"lr": 0.0459}, "shuttle": {"lr": 1.2338}, "seismic": {"lr": 0.1091}, "connect4": {"lr": 0.0229},
            "sensorless": {"lr": 0.2594}}

if __name__ == "__main__":
    checks()
    jobs = []
    for ds, cfg in SEL_TAD.items():
        for m in ("tad_floor", "zm_tad_nest"):
            for s in (0, 1):
                jobs.append((m, ds, cfg, s))
    for ds, cfg in SEL_CURV.items():
        for m in ("adam_curv_psi", "zm_curv_nest"):
            for s in (0, 1):
                jobs.append((m, ds, cfg, s))
    w = len(os.sched_getaffinity(0))
    with ProcessPoolExecutor(w) as ex:
        for job, tot, ps, mx, last in ex.map(paired, jobs):
            print(f"(3) {job[0]:<14} {job[1]:<10} seed {job[3]} cfg {job[2]}: passes+matrix to 1e-6 {tot} "
                  f"(passes {ps}, matrix {mx}); last gap {last:.3e}", flush=True)
