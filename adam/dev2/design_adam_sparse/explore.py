"""Quick development runs of the engine _tas.py on the tuning seeds (design decisions: seeds below 10 only).
Usage (from the root of the development copy):
  bash adam/tools/calc.sh -t 10 python3 work/explore.py DATASET [--seeds 0,1] [--budget 30] [--curve] < variants
Each input line:  label | {switch overrides, JSON} | {cfg, JSON; a list value is scanned}
Prints per variant and cfg: passes to 1e-6 on each seed (- if not reached), final gap, loop seconds."""
import argparse
import itertools
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench"))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench", "methods"))
import core  # noqa: E402
import _tas  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("dataset")
ap.add_argument("--seeds", default="0,1")
ap.add_argument("--budget", type=float, default=30)
ap.add_argument("--target", type=float, default=1e-6)
ap.add_argument("--curve", action="store_true")
ap.add_argument("--full", action="store_true", help="run the whole budget (no stop at the target, no stall rule)")
ap.add_argument("--base", default="{}")
a = ap.parse_args()
prob = core.load_problem(a.dataset)
prob.b = 128
seeds = [int(s) for s in a.seeds.split(",")]
base = json.loads(a.base)
print(f"# {a.dataset}: n = {prob.n}, d = {prob.d}, K = {prob.K}, lam = {prob.lam:.3g}; seeds {seeds}, budget {a.budget:g} "
      f"passes, target {a.target:g}; one run per (cfg, seed)", flush=True)
for line in sys.stdin:
    line = line.strip()
    if not line or line.startswith("#"):
        continue
    label, o, c = [x.strip() for x in line.split("|")]
    opts = dict(base, **json.loads(o))
    cfg0 = json.loads(c)
    keys = [k for k, v in cfg0.items() if isinstance(v, list)]
    for combo in itertools.product(*[cfg0[k] for k in keys]):
        cfg = dict(cfg0, **dict(zip(keys, combo)))
        out, gaps, secs, curves = [], [], [], []
        for s in seeds:
            rec = core.Recorder(prob, budget=a.budget, stop_gap=0.0 if a.full else a.target, stall=not a.full)
            try:
                with np.errstate(all="ignore"):
                    _tas.run_tas(prob, cfg, s, rec, opts)
            except (FloatingPointError, ValueError, OverflowError) as e:
                rec.status = "diverged"
            rec.finish()
            p = core.passes_to(rec.points, a.target, a.budget)
            out.append("-" if p is None else f"{p + rec.points[-1][3]:.1f}")
            gaps.append(rec.points[-1][2])
            if a.full:
                out[-1] += "(min %.0e)" % min(q[2] for q in rec.points)
            secs.append(rec.elapsed)
            curves.append(" ".join(f"{q[0]:.1f}:{q[2]:.1e}" for q in rec.points[1:]))
        print(f"{label:<26} {json.dumps({k: (float('%.4g' % v) if isinstance(v, float) else v) for k, v in cfg.items()}):<44} "
              f"passes {'/'.join(out):<12} final gap {'/'.join('%.1e' % g for g in gaps)}  s {'/'.join('%.1f' % x for x in secs)}",
              flush=True)
        if a.curve:
            for s, cu in zip(seeds, curves):
                print(f"      seed {s}: {cu}")
