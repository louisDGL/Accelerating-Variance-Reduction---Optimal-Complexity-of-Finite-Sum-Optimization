"""Grid on the tuning seeds (design runs: seeds below 10 only) for an engine of the lineage.
Usage: python3 work/grid.py DATASETS OUT 'JSON list of [label, opts-overrides, cfg-with-lists]' [--seeds 0,1] [--budget 30]
Prints per (dataset, label, cfg): passes + matrix passes to 1e-6 per seed ("-" if not reached), final gaps."""
import argparse, itertools, json, os, sys
from multiprocessing import Pool
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench")); sys.path.insert(0, os.path.join(ROOT, "adam", "bench", "methods"))
import core, _sf_eng
ap = argparse.ArgumentParser()
ap.add_argument("datasets"); ap.add_argument("out"); ap.add_argument("variants")
ap.add_argument("--seeds", default="0,1"); ap.add_argument("--budget", type=float, default=30)
ap.add_argument("--lam", default="main"); ap.add_argument("--target", type=float, default=1e-6)
a = ap.parse_args()
PROB = {}
def work(task):
    ds, label, opts, cfg, seed = task
    if ds not in PROB:
        PROB.clear()
        PROB[ds] = core.load_problem(ds, lam=a.lam); PROB[ds].b = 128
    prob = PROB[ds]
    rec = core.Recorder(prob, budget=a.budget, stop_gap=a.target, stall=True)
    try:
        with np.errstate(all="ignore"):
            _sf_eng.run(prob, cfg, seed, rec, dict(_sf_eng.VISIT, **opts))
    except (FloatingPointError, ValueError, OverflowError):
        rec.status = "diverged"
    rec.finish()
    p = core.passes_to(rec.points, a.target, a.budget)
    return (ds, label, json.dumps(cfg, sort_keys=True), seed, None if p is None else p + rec.points[-1][3],
            float(rec.points[-1][2]), rec.elapsed)
if __name__ == "__main__":
    seeds = [int(s) for s in a.seeds.split(",")]
    tasks = []
    for ds in a.datasets.split(","):
        for label, opts, cfg0 in json.loads(a.variants):
            keys = [k for k, v in cfg0.items() if isinstance(v, list)]
            for combo in itertools.product(*[cfg0[k] for k in keys]):
                cfg = dict(cfg0, **dict(zip(keys, combo)))
                for s in seeds:
                    tasks.append((ds, label, opts, cfg, s))
    res = {}
    with Pool(len(os.sched_getaffinity(0))) as pool:
        for r in pool.imap(work, tasks, chunksize=1):
            res.setdefault(r[:3], []).append(r[3:])
    with open(a.out, "w") as f:
        f.write(f"# seeds {seeds}, budget {a.budget:g}, lam {a.lam}, target {a.target:g}; passes + matrix passes per seed; one run per (cfg, seed)\n")
        for (ds, label, cfg), rs in res.items():
            rs.sort()
            ps = "/".join("-" if r[1] is None else f"{r[1]:.1f}" for r in rs)
            f.write(f"{ds:<10} {label:<14} {cfg:<46} passes {ps:<14} gap {'/'.join('%.1e' % r[2] for r in rs)} s {'/'.join('%.1f' % r[3] for r in rs)}\n")
    print("written", os.path.basename(a.out))
