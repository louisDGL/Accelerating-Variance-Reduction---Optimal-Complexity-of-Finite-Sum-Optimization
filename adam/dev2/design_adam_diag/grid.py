#!/usr/bin/env python3
"""Grid of local runs: python3 work/grid.py DATASET 'BASE_JSON' key1=v1,v2,... key2=... [--seeds 0,1] [--passes 100]
Prints one line per configuration: passes to 1e-3 / 1e-6 per seed (matrix passes added), final gaps."""
import argparse, itertools, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench"))
import core, run as R  # noqa
ap = argparse.ArgumentParser()
ap.add_argument("dataset"); ap.add_argument("base"); ap.add_argument("axes", nargs="*")
ap.add_argument("--method", default="tad_x"); ap.add_argument("--seeds", default="0,1")
ap.add_argument("--passes", type=float, default=100); ap.add_argument("--nostall", action="store_true")
a = ap.parse_args()
prob = core.load_problem(a.dataset)
mod = R.load_method(a.method)
base = json.loads(a.base)
keys, vals = [], []
for ax in a.axes:
    k, v = ax.split("=")
    keys.append(k); vals.append([json.loads(x) for x in v.split(",")])
seeds = [int(s) for s in a.seeds.split(",")]
print(f"# {a.dataset} n={prob.n} d={prob.d} K={prob.K}  method {a.method}  base {a.base}  seeds {seeds}  stall rule {not a.nostall}")
for combo in itertools.product(*vals):
    cfg = dict(base, **dict(zip(keys, combo)))
    res = []
    for s in seeds:
        r = R.execute(prob, mod, dict(cfg), s, budget=a.passes, stop_gap=1e-6, stall=not a.nostall)
        pts = r["_rec"].points
        p3, p6 = core.passes_to(pts, 1e-3, a.passes), core.passes_to(pts, 1e-6, a.passes)
        hit = next((p for p in pts if p[2] <= 1e-6), None)
        tot = None if hit is None else hit[0] + hit[3]
        res.append((p3, tot, pts[-1][2], r["status"][:4], r["seconds"]))
    f = lambda x: "   - " if x is None else f"{x:5.1f}"
    print("  " + " ".join(f"{k}={v}" for k, v in zip(keys, combo)) + "  ||  1e-3: " + " ".join(f(x[0]) for x in res)
          + "  | 1e-6: " + " ".join(f(x[1]) for x in res) + "  | final " + " ".join(f"{x[2]:.1e}" for x in res)
          + "  " + " ".join(x[3] for x in res) + f"  {max(x[4] for x in res):.1f}s")
    sys.stdout.flush()
