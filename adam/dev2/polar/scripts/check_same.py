"""Checks of the engine _pol_curv.py (lineage polar). From the root of the private copy, through the cluster helper:
  python3 work/check_same.py [dataset] [passes]
(1) form "clip" against the engine _curv.py of design_adam_curv (work/ref/_curv.py, the submitted file) with the
    fixed options of adam_curv_psi: same final iterate, same recorded gaps (seeds 0 and 10);
(2) the switches of plain Adam (_pol_curv.ADAM) against adam/bench/methods/adam.py: same final iterate;
(3) K = 2: form "polar" against form "norm" with the norm nu at exponent 1 (they are the same step);
(4) every form runs for the given passes on the dataset and prints its last gap (smoke test)."""
import os, sys, types
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench")); sys.path.insert(0, os.path.join(ROOT, "adam", "bench", "methods"))
sys.path.insert(0, os.path.join(ROOT, "work", "ref"))
import core, run as runmod, _pol_curv, _curv, adam, adam_curv_psi
ds = sys.argv[1] if len(sys.argv) > 1 else "phishing"
passes = float(sys.argv[2]) if len(sys.argv) > 2 else 4
prob = core.load_problem(ds, "main", "scaled"); prob.b = 128
FIXED = adam_curv_psi.FIXED

def go(fn, cfg, seed):
    out = {}
    def r(pr, c, s, rec):
        out["W"] = fn(pr, c, s, rec)
    mod = types.SimpleNamespace(SPEC={"name": "x"}, run=r)
    res = runmod.execute(prob, mod, cfg, seed, budget=passes, stop_gap=0.0)
    return out["W"].copy(), res

for seed in (0, 10):
    Wa, ra = go(lambda p, c, s, rec: _curv.run_curv(p, c, s, rec, FIXED), {"lr": 0.1}, seed)
    Wb, rb = go(lambda p, c, s, rec: _pol_curv.run_curv(p, c, s, rec, FIXED), {"lr": 0.1}, seed)
    dg = max(abs(x[2] - y[2]) for x, y in zip(ra["_rec"].points, rb["_rec"].points))
    print(f"(1) seed {seed}: updates {ra['updates']} {rb['updates']}, max |W diff| {np.abs(Wa - Wb).max():.3g}, max gap diff {dg:.3g}, last gap {ra['_rec'].points[-1][2]:.4g}")
    Wa, ra = go(lambda p, c, s, rec: adam.run(p, c, s, rec), {"lr": 0.02}, seed)
    Wb, rb = go(lambda p, c, s, rec: _pol_curv.run_curv(p, c, s, rec, _pol_curv.ADAM), {"lr": 0.02}, seed)
    dg = max(abs(x[2] - y[2]) for x, y in zip(ra["_rec"].points, rb["_rec"].points))
    print(f"(2) seed {seed}: updates {ra['updates']} {rb['updates']}, max |W diff| {np.abs(Wa - Wb).max():.3g} (max |W| {np.abs(Wa).max():.3g}), max gap diff {dg:.3g}")
if prob.K == 2:
    F1 = dict(FIXED, exponent=1.0, form="polar"); F2 = dict(FIXED, exponent=1.0, form="norm", clip_norm="nu")
    Wa, ra = go(lambda p, c, s, rec: _pol_curv.run_curv(p, c, s, rec, F1), {"lr": 0.04, "q": 0.7}, 0)
    Wb, rb = go(lambda p, c, s, rec: _pol_curv.run_curv(p, c, s, rec, F2), {"lr": 0.04, "q": 0.7}, 0)
    print(f"(3) polar against norm (nu), K = 2: max |W diff| {np.abs(Wa - Wb).max():.3g} (max |W| {np.abs(Wa).max():.3g}), last gaps {ra['_rec'].points[-1][2]:.6g} {rb['_rec'].points[-1][2]:.6g}")
for form, cfg in (("norm", {"lr": 0.04, "q": 0.7}), ("polar", {"lr": 0.04, "q": 0.7}), ("ratio", {"lr": 0.04, "q": 0.7}),
                  ("trust", {"lr": 0.25, "rho": 0.3}), ("hyper", {"lr": 0.1}), ("hyperlin", {"lr": 0.1})):
    F = dict(FIXED, exponent=1.0, form=form)
    W, r = go(lambda p, c, s, rec: _pol_curv.run_curv(p, c, s, rec, F), cfg, 0)
    print(f"(4) {form:9s} {cfg}: status {r['status']}, passes {r['passes']}, matrix {r['matrix_passes']}, last gap {r['_rec'].points[-1][2]:.4g}, {r['seconds']} s, diag {dict(_pol_curv.LAST)}")
