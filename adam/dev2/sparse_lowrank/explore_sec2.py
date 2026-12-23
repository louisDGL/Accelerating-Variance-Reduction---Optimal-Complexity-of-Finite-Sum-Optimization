"""Quick development runs of the engine _sl_nys.py on seeds below 10 (design decisions only).
Usage (from the root of the development copy, through the cluster helper):
  python3 work/explore.py DATASET [--lam main|ill] [--seeds 0,1] [--budget 30] [--curve] [--full] < variants
Each input line:  label | {switch overrides, JSON} | {cfg, JSON; a list value is scanned}
Prints per variant and cfg: passes (+ matrix passes) to the target on each seed (- if not reached), final gap,
loop seconds, and the log of the low-rank part of the first seed (update, top eigenvalue, eigenvalue number
`sketch`, smallest kept eigenvalue, rank). One process per (variant, cfg); pool sized by the affinity."""
import argparse
import itertools
import json
import multiprocessing as mp
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench"))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench", "methods"))
import core  # noqa: E402
import _sl_sec2 as eng  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("dataset")
ap.add_argument("--lam", default="main")
ap.add_argument("--seeds", default="0,1")
ap.add_argument("--budget", type=float, default=30)
ap.add_argument("--target", type=float, default=1e-6)
ap.add_argument("--curve", action="store_true")
ap.add_argument("--full", action="store_true", help="run the whole budget (no stop at the target, no stall rule)")
ap.add_argument("--base", default='{"est": "visit", "init": "zero", "order": "rr", "second": "fisher", "expo": 0.5, '
                                  '"beta1": 0.9, "beta2": 0.99, "bias": true, "vmax": false, "eps": 0.0, '
                                  '"eps_anchor": "running", "gauge": true, "sched": "geo", "rho_pow": 1.0}')
a = ap.parse_args()
seeds = [int(s) for s in a.seeds.split(",")]
base = json.loads(a.base)
PROB = None


def job(task):
    global PROB
    label, opts, cfg = task
    if PROB is None:
        PROB = core.load_problem(a.dataset, lam=a.lam)
        PROB.b = 128
    prob = PROB
    out, gaps, secs, curves, log = [], [], [], [], None
    for s in seeds:
        rec = core.Recorder(prob, budget=a.budget, stop_gap=0.0 if a.full else a.target, stall=not a.full)
        try:
            with np.errstate(all="ignore"):
                eng.run_tas(prob, cfg, s, rec, opts)
        except (FloatingPointError, ValueError, OverflowError, np.linalg.LinAlgError) as e:
            rec.status = "diverged"
        rec.finish()
        p = core.passes_to(rec.points, a.target, a.budget)
        if p is None:
            out.append("-")
        else:
            mp_ = [q[3] for q in rec.points if q[0] == p]
            out.append(f"{p + (mp_[0] if mp_ else 0):.1f}")
        gaps.append(rec.points[-1][2])
        if a.full:
            out[-1] += "(min %.0e)" % min(q[2] for q in rec.points)
        secs.append(rec.elapsed)
        curves.append(" ".join(f"{q[0]:.1f}:{q[2]:.1e}" for q in rec.points[1:]))
        if log is None:
            log = eng.LAST.get("lowrank")
    txt = (f"{label:<22} {json.dumps({k: (float('%.4g' % v) if isinstance(v, float) else v) for k, v in cfg.items()}):<40} "
           f"passes {'/'.join(out):<12} final gap {'/'.join('%.1e' % g for g in gaps)}  s {'/'.join('%.1f' % x for x in secs)}")
    if log:
        txt += "\n      lowrank (t, top, sketch-th, smallest, rank): " + " ".join(
            ("%d:%.2g,%.2g,%.2g,%d" % e[:5]) + ((",trA/b=%.2g" % e[5]) if len(e) > 5 else "")
            for e in (log[:3] + log[-2:] if len(log) > 5 else log))
    if a.curve:
        for s, cu in zip(seeds, curves):
            txt += f"\n      seed {s}: {cu}"
    return txt


if __name__ == "__main__":
    tasks = []
    for line in sys.stdin:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        label, o, c = [x.strip() for x in line.split("|")]
        opts = dict(base, **json.loads(o))
        cfg0 = json.loads(c)
        keys = [k for k, v in cfg0.items() if isinstance(v, list)]
        for combo in itertools.product(*[cfg0[k] for k in keys]):
            tasks.append((label, opts, dict(cfg0, **dict(zip(keys, combo)))))
    p0 = core.load_problem(a.dataset, lam=a.lam)
    print(f"# {a.dataset} lam {a.lam}: n = {p0.n}, d = {p0.d}, K = {p0.K}, lam = {p0.lam:.3g}; seeds {seeds}, budget "
          f"{a.budget:g} passes, target {a.target:g}; one run per (cfg, seed); {len(tasks)} tasks", flush=True)
    del p0
    nw = max(1, min(len(tasks), len(os.sched_getaffinity(0))))
    with mp.Pool(nw) as pool:
        for txt in pool.imap(job, tasks):
            print(txt, flush=True)
