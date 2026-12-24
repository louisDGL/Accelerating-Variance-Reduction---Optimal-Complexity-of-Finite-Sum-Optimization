"""Check of the engine _pol_mf3.py against _mf_engine3.py (work/ref, the submitted file of merge_free): with the fixed
options of mf_merge3 (form "clip", beta1 0.9) the two engines give the same iterates.
  python3 work/check_mf3.py dataset [passes] [lr]"""
import os, sys, types
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench")); sys.path.insert(0, os.path.join(ROOT, "adam", "bench", "methods"))
sys.path.insert(0, os.path.join(ROOT, "work", "ref"))
import core, run as runmod, _pol_mf3, _mf_engine3, mf_merge3
ds = sys.argv[1]; passes = float(sys.argv[2]) if len(sys.argv) > 2 else 4; lr = float(sys.argv[3]) if len(sys.argv) > 3 else 0.1
prob = core.load_problem(ds, "main", "scaled"); prob.b = 128
def go(fn, cfg, seed):
    out = {}
    def r(pr, c, s, rec):
        out["W"] = fn(pr, c, s, rec)
    res = runmod.execute(prob, types.SimpleNamespace(SPEC={"name": "x"}, run=r), cfg, seed, budget=passes, stop_gap=0.0)
    return out["W"].copy(), res
for seed in (0, 10):
    Wa, ra = go(lambda p, c, s, rec: _mf_engine3.run_mf(p, c, s, rec, mf_merge3.FIXED), {"lr": lr}, seed)
    Wb, rb = go(lambda p, c, s, rec: _pol_mf3.run_mf(p, c, s, rec, mf_merge3.FIXED), {"lr": lr}, seed)
    dg = max(abs(x[2] - y[2]) for x, y in zip(ra["_rec"].points, rb["_rec"].points))
    print(f"{ds} seed {seed} shape {_pol_mf3.MF_LAST.get('shape')}: updates {ra['updates']} {rb['updates']}, max |W diff| {np.abs(Wa - Wb).max():.3g}, max gap diff {dg:.3g}, last gap {ra['_rec'].points[-1][2]:.4g}, matrix {ra['matrix_passes']} {rb['matrix_passes']}")
