#!/usr/bin/env python3
"""Builds opponents.json.gz: what every method of the final test costs on every task, in one small file.

    python3 harness/collect.py [--results adam/results/recognized] [--out harness/opponents.json.gz]

A new method is compared with these stored figures, so that nobody has to tune Adam or run the published methods again. The costs come from
adam/recognized/stats.py, the program that decides the final test: same counting rules, same medians over ten seeds, one configuration of tuned Adam
for each task, gap and unit. Run it again when the result files change. It reads a few hundred files: some minutes on one core.

Format: {"gaps", "units", "tasks": {task: {"title", "family", "n", "d", "K", "sparse", "opened", ridge: {"difficulty", "cost": {method: {gap: [reads, strict,
arithmetic, seconds]}}, "curve": {method: [[reads, gap], ...]}}}}}. A cost is null when the method does not arrive within 100 passes, and the entry is absent
when it was not run. "seconds" are those of compiled programs, one at a time on a machine; they compare only with one another."""
import argparse
import gzip
import json
import math
import os
import statistics
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "adam" / "recognized"), str(ROOT / "adam" / "bench")]
import stats               # noqa: E402

GAPS, UNITS, INF = (1e-2, 1e-3, 1e-6, 1e-9), ("reads", "strict", "arithmetic", "seconds"), float("inf")
SHORT = {"adam_star": "adam", "grit:default": "ramp", "ct_adam12:default": "ct_adam", "laplace:default": "laplace", "grit_ramp:default": "rampsaga"}      # the names used by the harness
AT = [0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 15, 18, 22, 27, 33, 40, 48, 58, 70, 85, 100]


def short(x):
    return None if x is None or not math.isfinite(x) else float(f"{x:.4g}")


def curve(runs):
    """Median over the seeds of the smallest gap reached so far, at the reads of AT."""
    out = []
    for at in AT:
        got = []
        for r in runs:
            col = r.get("columns", stats.COLUMNS)
            seen = [stats.num(q[2]) for q in r["points"] if stats.spent(q, "reads", col) <= at + 1e-9]
            arrived = str(r.get("status", "")).startswith("stopped: reached")
            if not seen:
                continue
            if arrived or stats.spent(r["points"][-1], "reads", col) >= at - 1:
                got.append(min(seen))
        if len(got) >= 0.6 * len(runs):
            out.append([at, float(f"{statistics.median(got):.3g}")])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default=str(ROOT / "adam" / "results" / "recognized"))
    ap.add_argument("--out", default=str(HERE / "opponents.json.gz"))
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as t:              # the main suite only: the other suites would double the reading
        for k in ("cc18", "timing"):
            os.symlink(Path(a.results).resolve() / k, Path(t) / k)
        D = stats.read_results(t)
    book = stats.tasks()
    out = {"gaps": [f"{g:g}" for g in GAPS], "units": list(UNITS), "tasks": {}}
    for p in D.problems("cc18"):
        z = D.meta[p]
        T = out["tasks"][p] = {"title": book[p]["title"], "family": book[p]["family"], "n": z["n"], "d": z["d"], "K": z["K"], "sparse": bool(z.get("sparse")), "opened": book[p]["status"] == "opened"}
        for lam in ("main", "ill"):
            costs, curves = {}, {}
            for m in D.methods(lam):
                if m.startswith("sklearn_") and lam != "main":
                    continue
                c = {}
                for g in GAPS:
                    if not D.valid(p, lam, g):
                        continue
                    f = {u: D.one(p, lam, m, g, u) for u in UNITS}
                    if any(f.values()):
                        c[f"{g:g}"] = [short(f[u]["v"]) if f[u] else 0 for u in UNITS]            # 0: this unit was not measured
                if c:
                    costs[SHORT.get(m, m)] = c
            for m in ("adam_star", "grit:default", "ct_adam12:default", "pub_point_saga", "saga:tuned", "lbfgs:default"):
                cell = D.cells.get((p, lam, m))
                runs = cell and cell.reporting(1e-6, "passes")
                if runs:
                    curves[SHORT.get(m, m)] = curve(runs)
            if costs:
                T[lam] = {"difficulty": stats.groups(D, p, lam).get("difficulty"), "cost": costs, "curve": curves}
    raw = json.dumps(out, separators=(",", ":"), sort_keys=True).encode()
    with open(a.out, "wb") as f, gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as z:            # no date, no name: the same input gives the same file
        z.write(raw)
    both = {lam: sum(lam in t for t in out["tasks"].values()) for lam in ("main", "ill")}
    print(f"{len(out['tasks'])} tasks ({both['main']} at the ridge 1/n, {both['ill']} at 1e-2/n), {len(raw) / 1e6:.1f} MB of text, {Path(a.out).stat().st_size / 1e3:.0f} kB in {Path(a.out).name}")
    print("methods:", ", ".join(sorted({m for t in out["tasks"].values() for lam in ("main", "ill") if lam in t for m in t[lam]["cost"]})))


if __name__ == "__main__":
    main()
