#!/usr/bin/env python3
"""Trace of the gate of the V-rate (development): python3 work/vtrace.py DATASET 'CFG_JSON' [--seed 0] [--passes 30]
Prints per half pass: gap, a_t (multiplier of 1 - beta2), mean of rho_t over the last half pass."""
import argparse, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench"))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench", "methods"))
import core, run as R  # noqa
import _tad_dev  # noqa
ap = argparse.ArgumentParser()
ap.add_argument("dataset"); ap.add_argument("cfg"); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--passes", type=float, default=30); ap.add_argument("--method", default="tad_y")
a = ap.parse_args()
prob = core.load_problem(a.dataset)
mod = R.load_method(a.method)
cfg = dict(json.loads(a.cfg), trace=1)
r = R.execute(prob, mod, cfg, a.seed, budget=a.passes, stop_gap=1e-7, stall=False)
tr = sys.modules[mod.__name__]._tad.LAST["trace"] if hasattr(sys.modules.get(mod.__name__), "_tad") else _tad_dev.LAST["trace"]
pts = r["_rec"].points
per = max(1, round(prob.n / prob.b))
out = []
for p in pts[1:]:
    k = int(p[0] * per)
    seg = tr[max(0, k - per // 2):k]
    if seg:
        out.append(f"{p[0]:.1f}: gap {p[2]:.1e} a {seg[-1][1]:.1e} rho {sum(s[2] for s in seg) / len(seg):.2f}")
print("\n".join(out))
