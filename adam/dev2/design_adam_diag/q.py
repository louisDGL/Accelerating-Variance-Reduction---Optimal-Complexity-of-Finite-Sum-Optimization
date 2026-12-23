#!/usr/bin/env python3
"""Quick local runs (development): python3 work/q.py DATASET METHOD 'CFG_JSON[;CFG_JSON...]' [--seeds 0,1] [--passes 100]
Prints per configuration and seed the passes to 1e-3 and 1e-6 (+ matrix passes), the final gap, updates, seconds."""
import argparse, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench"))
import core, run as R  # noqa
ap = argparse.ArgumentParser()
ap.add_argument("dataset"); ap.add_argument("method"); ap.add_argument("cfgs")
ap.add_argument("--seeds", default="0,1"); ap.add_argument("--passes", type=float, default=100)
ap.add_argument("--stall", action="store_true"); ap.add_argument("--curve", action="store_true")
ap.add_argument("--lam", default="main")
a = ap.parse_args()
prob = core.load_problem(a.dataset, lam=a.lam)
mod = R.load_method(a.method)
for cj in a.cfgs.split(";"):
    cfg = json.loads(cj)
    out = []
    for s in [int(x) for x in a.seeds.split(",")]:
        r = R.execute(prob, mod, dict(cfg), s, budget=a.passes, stop_gap=1e-6, stall=a.stall)
        pts = r["_rec"].points
        p3, p6 = core.passes_to(pts, 1e-3, a.passes), core.passes_to(pts, 1e-6, a.passes)
        mp = pts[-1][3]
        out.append((p3, p6, mp, pts[-1][2], r["updates"], r["seconds"], r["status"]))
        if a.curve:
            print("   seed", s, " ".join(f"{p[0]:.1f}:{p[2]:.1e}" for p in pts[1:]))
    f = lambda x: "  -  " if x is None else f"{x:5.1f}"
    print(f"{a.dataset} {cj}")
    for s, o in zip(a.seeds.split(","), out):
        print(f"    seed {s}: 1e-3 {f(o[0])}  1e-6 {f(o[1])}  mat {o[2]:.2f}  final {o[3]:.2e}  upd {o[4]}  {o[5]} s  {o[6]}")
    sys.stdout.flush()
