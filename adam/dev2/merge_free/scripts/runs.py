"""Quick loop of the lineage merge_free: a list of runs in one job, one worker per core of the job.
Usage (through the cluster helper, from the root of the private copy):
    python3 work/runs.py <spec file> [--lam main|ill]
Each line of the spec file: dataset method seed stop_gap cfg-json  (cfg "default": the default rule).
Prints one line per run: passes, matrix passes and their sum at the first checkpoint at or below 1e-6 (and at 1e-9
when stop_gap allows), the last gap, the loop seconds. Design runs only (seeds below 10 unless said)."""
import json
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, "adam/bench")
import core  # noqa: E402
import run as R  # noqa: E402

LAM = "main"
if "--lam" in sys.argv:
    LAM = sys.argv[sys.argv.index("--lam") + 1]
PROBS = {}


def hit(points, target, budget=core.BUDGET):
    for p in points:
        if p[0] > budget + 1e-9:
            break
        if p[2] <= target:
            return p
    return None


def one(spec):
    ds, method, seed, stop, cfg = spec
    if ds not in PROBS:
        PROBS[ds] = core.load_problem(ds, LAM, "scaled")
        PROBS[ds].b = 128
    prob = PROBS[ds]
    mod = R.load_method(method)
    c = None if cfg == "default" else json.loads(cfg)
    try:
        r = R.execute(prob, mod, c, int(seed), stop_gap=float(stop))
    except Exception as e:                                   # a bug: reported, the other runs go on
        return f"{ds:11s} {method:16s} seed {seed} cfg {cfg}: ERROR {type(e).__name__}: {e}"
    pts = r["_rec"].points
    out = []
    for tg in (1e-6, 1e-9):
        h = hit(pts, tg)
        out.append(f"{tg:g}: -" if h is None else f"{tg:g}: {h[0]:.2f}+{h[3]:.2f}={h[0] + h[3]:.2f} ({h[1]:.1f}s)")
    last = pts[-1]
    return (f"{ds:11s} {method:16s} seed {seed} cfg {json.dumps(r['cfg'])}: " + " | ".join(out) +
            f" | last gap {last[2]:.3g} at {last[0]:.1f}+{last[3]:.1f} {r['seconds']}s {r['status']}")


if __name__ == "__main__":
    specs = []
    for line in open(sys.argv[1]):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        ds, method, seed, stop, cfg = line.split(None, 4)
        specs.append((ds, method, seed, stop, cfg))
    workers = min(len(specs), len(os.sched_getaffinity(0)))
    print(f"{len(specs)} runs, {workers} workers, lam {LAM}", flush=True)
    with Pool(workers) as pool:
        for s in pool.imap(one, specs, chunksize=1):
            print(s, flush=True)
