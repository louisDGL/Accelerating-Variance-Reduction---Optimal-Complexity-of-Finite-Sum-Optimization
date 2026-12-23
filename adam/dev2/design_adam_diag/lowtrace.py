#!/usr/bin/env python3
"""Where the lower bound of ad_bound is active along a run, and how far the run goes beyond 1e-6.
python3 work/lowtrace.py 'dataset:lr:gam' ... [--seed 0] [--passes 40] [--method ad_bound]
One run per item, stop at 1e-9 or at the budget, no stall rule. Prints the passes to 1e-6 and 1e-9, the final gap,
and the share of the moving coordinates on which the bound is active (the step there does not depend on V), averaged
over the updates of each window of passes."""
import argparse, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench"))
import core, run as R  # noqa
ap = argparse.ArgumentParser()
ap.add_argument("items", nargs="+"); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--passes", type=float, default=40); ap.add_argument("--method", default="ad_bound")
a = ap.parse_args()
mod = R.load_method(a.method)
for item in a.items:
    ds, lr, gam = item.split(":")
    prob = core.load_problem(ds)
    r = R.execute(prob, mod, {"lr": float(lr), "gam": float(gam)}, a.seed, budget=a.passes, stop_gap=1e-9, stall=False)
    pts = r["_rec"].points
    def tot(target):
        hit = next((p for p in pts if p[2] <= target), None)
        return "-" if hit is None else f"{hit[0] + hit[3]:.1f}"
    eng = sys.modules["_ad_v"]
    ls = np.array(eng.LAST["low_share"]) if eng.LAST.get("low_share") else np.zeros((0, 2))
    upp = prob.n / prob.b                                # updates per pass (about: half of a batch may repeat rows)
    edges = [0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 40, 100]
    cells = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (ls[:, 0] >= lo * upp) & (ls[:, 0] < hi * upp) if len(ls) else np.zeros(0, bool)
        if m.any():
            cells.append(f"[{lo},{hi}) {ls[m, 1].mean():.2f}")
    print(f"{ds} lr={lr} gam={gam} seed {a.seed}: 1e-6 in {tot(1e-6)}, 1e-9 in {tot(1e-9)}, final gap {pts[-1][2]:.1e} "
          f"after {pts[-1][0]:.1f} passes ({r['status'][:12]}); share on the bound by window of updates/(n/b): "
          + "  ".join(cells), flush=True)
