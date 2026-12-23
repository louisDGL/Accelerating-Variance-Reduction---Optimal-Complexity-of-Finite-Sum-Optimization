#!/usr/bin/env python3
"""For each variant (a JSON of switches), a small (lr, q) grid on the tuning seeds; prints the best configuration by the
score of the harness (both seeds reach 1e-6: mean passes; else median final gap). Development tool.
python3 work/best.py DATASET 'VARIANT_JSON;VARIANT_JSON' --lr 0.003,0.01 --q 0.5,0.7 [--seeds 0,1] [--k2 name=v1,v2]"""
import argparse, itertools, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench"))
import core, run as R  # noqa
ap = argparse.ArgumentParser()
ap.add_argument("dataset"); ap.add_argument("variants")
ap.add_argument("--lr", default="0.003,0.01,0.03,0.1"); ap.add_argument("--q", default="0.5,0.7,0.85,0.93")
ap.add_argument("--second", default="q"); ap.add_argument("--method", default="tad_x")
ap.add_argument("--seeds", default="0,1"); ap.add_argument("--passes", type=float, default=100)
ap.add_argument("--all", action="store_true")
a = ap.parse_args()
prob = core.load_problem(a.dataset)
mod = R.load_method(a.method)
seeds = [int(s) for s in a.seeds.split(",")]
lrs = [float(x) for x in a.lr.split(",")]; qs = [float(x) for x in a.q.split(",")]
print(f"# {a.dataset} n={prob.n} d={prob.d} K={prob.K}; grid lr {lrs} x {a.second} {qs}; seeds {seeds}; tuning runs (stall rule on)")
for vj in a.variants.split(";"):
    var = json.loads(vj)
    rows = []
    for lr, q in itertools.product(lrs, qs):
        cfg = dict(var, lr=lr); cfg[a.second] = q
        tot, fin = [], []
        for s in seeds:
            r = R.execute(prob, mod, dict(cfg), s, budget=a.passes, stop_gap=1e-6, stall=True)
            pts = r["_rec"].points
            hit = next((p for p in pts if p[2] <= 1e-6), None)
            tot.append(None if hit is None else hit[0] + hit[3]); fin.append(pts[-1][2])
        ok = all(t is not None for t in tot)
        rows.append((0 if ok else 1, sum(tot) / len(tot) if ok else sorted(fin)[len(fin) // 2], lr, q, tot, fin))
    rows.sort(key=lambda r: (r[0], r[1]))
    f = lambda x: "-" if x is None else f"{x:.1f}"
    show = rows if a.all else rows[:3]
    print(f"{vj}")
    for r in show:
        print(f"    lr={r[2]:g} {a.second}={r[3]:g}: passes+matrix to 1e-6 per seed [{', '.join(f(t) for t in r[4])}]"
              f"{'' if r[0] == 0 else '  (final gaps ' + ', '.join('%.1e' % x for x in r[5]) + ')'}")
    sys.stdout.flush()
