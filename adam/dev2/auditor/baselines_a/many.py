#!/usr/bin/env python3
"""Several configurations on several datasets, seeds in parallel; the figure is that of the benchmark (registered checkpoints, median over seeds of
passes + matrix passes). Run from the root of a private copy that holds the method files.
  python3 many.py DATASETS SEEDS(a-b) PASSES WORKERS [main|ill] [TRACK] -- METHOD:JSON METHOD:JSON ..."""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import json, statistics as st, sys, time
from multiprocessing import Pool
sys.path.insert(0, "adam/bench"); sys.path.insert(0, "adam/tools")
import core, run as R  # noqa: E402
P = {}


def job(a):
    ds, m, cfg, seed, B = a
    t = time.time()
    try:
        mod = R.load_method(m)
        c = dict(mod.SPEC["default"](P[ds])) if mod.SPEC["default"] else {}
        c.update(cfg)
        r = R.execute(P[ds], mod, c, seed, budget=B, stop_gap=min(P[ds].targets))
        pts = r["_rec"].points
    except Exception as e:                                       # reported, never hidden
        return a, None, repr(e), time.time() - t
    return a, pts, r["status"], time.time() - t


def main():
    i = sys.argv.index("--"); A = sys.argv[1:i]; M = [x.split(":", 1) for x in sys.argv[i + 1:]]
    sets = A[0].split(","); lo, hi = A[1].split("-"); B = float(A[2]); lam = A[4] if len(A) > 4 else "main"; track = A[5] if len(A) > 5 else "scaled"
    for ds in sets:
        P[ds] = core.load_problem(ds, lam, track)
    tasks = [(ds, m, json.loads(c), s, B) for ds in sets for m, c in M for s in range(int(lo), int(hi) + 1)]
    out = {}
    with Pool(int(A[3])) as pool:
        for a, pts, stat, sec in pool.imap_unordered(job, tasks):
            out.setdefault((a[0], a[1], json.dumps(a[2])), []).append((a[3], pts, stat, sec))
            k = (a[0], a[1], json.dumps(a[2]))
            if len(out[k]) == int(hi) - int(lo) + 1:
                show(k, out[k])


def show(k, runs):
    line = f"{k[0]:10s} {k[1]:12s} {k[2]:44s}"
    for t in (1e-3, 1e-6, 1e-9):
        f = []
        for _, pts, _, _ in runs:
            h = next((p for p in (pts or []) if p[2] <= t), None)
            f.append(h[0] + h[3] if h else float("inf"))
        n = sum(x < float("inf") for x in f)
        line += f" | {t:g}: {st.median(f):7.2f} [{min(f):.4g}, {max(f):.4g}] {n}/{len(f)}"
    bad = sorted({s for _, _, s, _ in runs if not s.startswith("stopped")})
    print(line, f"| {max(x[3] for x in runs):.0f} s", bad if bad else "", flush=True)


if __name__ == "__main__":
    main()
