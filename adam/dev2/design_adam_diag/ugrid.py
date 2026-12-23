#!/usr/bin/env python3
"""Parallel grid of runs inside one cluster job (lineage design_adam_diag, second agent).
python3 work/ugrid.py DATASETS 'BASE_JSON' key1=v1,v2,... [--method ad_x] [--seeds 0,1] [--passes 100] [--stop 1e-6]
                      [--lam main|ill]
One line per configuration: passes (+ matrix passes) to 1e-6 per seed, passes to --stop when it is below 1e-6, final
gaps, share of the coordinates on the linear bound at the end, seconds. Tuning runs use the stall rule unless --nostall."""
import argparse, itertools, json, multiprocessing as mp, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench"))
import core, run as R  # noqa
ap = argparse.ArgumentParser()
ap.add_argument("datasets"); ap.add_argument("base"); ap.add_argument("axes", nargs="*")
ap.add_argument("--method", default="ad_x"); ap.add_argument("--seeds", default="0,1")
ap.add_argument("--passes", type=float, default=100); ap.add_argument("--nostall", action="store_true")
ap.add_argument("--stop", type=float, default=1e-6); ap.add_argument("--lam", default="main")
a = ap.parse_args()
seeds = [int(s) for s in a.seeds.split(",")]
G = {}

def work(cfg):
    prob, mod = G["prob"], G["mod"]
    res = []
    for s in seeds:
        r = R.execute(prob, mod, dict(cfg), s, budget=a.passes, stop_gap=a.stop, stall=not a.nostall)
        pts = r["_rec"].points
        def tot(target):
            hit = next((p for p in pts if p[2] <= target), None)
            return None if hit is None else hit[0] + hit[3]
        eng = sys.modules.get("_ad_v") or sys.modules.get("_ad_u")
        ls = eng.LAST.get("low_share") if eng is not None else None
        res.append((tot(1e-6), tot(a.stop), pts[-1][2], r["status"][:4], r["seconds"], ls[-1][1] if ls else -1.0))
    return cfg, res

def main():
    base = json.loads(a.base)
    keys, vals = [], []
    for ax in a.axes:
        k, v = ax.split("=")
        keys.append(k); vals.append([json.loads(x) for x in v.split(",")])
    cfgs = [dict(base, **dict(zip(keys, c))) for c in itertools.product(*vals)]
    f = lambda x: "   - " if x is None else f"{x:5.1f}"
    for ds in a.datasets.split(","):
        G["prob"] = core.load_problem(ds, lam=a.lam) if a.lam != "main" else core.load_problem(ds)
        G["mod"] = R.load_method(a.method)
        p = G["prob"]
        print(f"# {ds} n={p.n} d={p.d} K={p.K} lam={a.lam} method {a.method} base {a.base} seeds {seeds} stop {a.stop}", flush=True)
        with mp.Pool(len(os.sched_getaffinity(0))) as pool:
            for cfg, res in pool.imap(work, cfgs):
                line = "  " + " ".join(f"{k}={cfg[k]}" for k in keys) + "  || 1e-6: " + " ".join(f(x[0]) for x in res)
                if a.stop < 1e-6:
                    line += f"  | {a.stop:g}: " + " ".join(f(x[1]) for x in res)
                line += ("  | final " + " ".join(f"{x[2]:.1e}" for x in res) + "  " + " ".join(x[3] for x in res)
                         + "  low " + " ".join(f"{x[5]:.2f}" for x in res) + f"  {max(x[4] for x in res):.1f}s")
                print(line, flush=True)

if __name__ == "__main__":
    main()
