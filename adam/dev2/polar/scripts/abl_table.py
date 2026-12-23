"""Summary of work/abl/<dataset><tag>.jsonl: per group, the best configuration on the seeds run.

  python3 work/abl_table.py <dataset>[,<dataset>...] [--tag T] [--all]

Score of a configuration, as the registered tuning: if every seed reaches 1e-6, the mean of (passes + matrix
passes) at the first checkpoint at or below 1e-6; otherwise the median final gap. Reads files only."""
import argparse
import json
import math
import os
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets")
    ap.add_argument("--tag", default="")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    for ds in a.datasets.split(","):
        path = os.path.join(ROOT, "work", "abl", ds + a.tag + ".jsonl")
        if not os.path.exists(path):
            print(f"== {ds}: no file")
            continue
        runs = defaultdict(dict)
        order = []
        for line in open(path):
            try:
                r = json.loads(line)
            except ValueError:                # a line being written by a running job
                continue
            key = (r["group"], json.dumps(r["cfg"], sort_keys=True))
            if r["group"] not in order:
                order.append(r["group"])
            runs[key][r["seed"]] = r
        print(f"== {ds}{a.tag}: {sum(len(v) for v in runs.values())} runs")
        best = {}
        for (grp, cfg), by in runs.items():
            rs = list(by.values())
            if all(r["total"] is not None for r in rs):
                sc = (0, sum(r["total"] for r in rs) / len(rs))
            else:
                gs = sorted((float(r["final_gap"]) if not isinstance(r["final_gap"], str) and
                             not r["status"].startswith("diverged") else math.inf) for r in rs)
                sc = (1, gs[len(gs) // 2] if len(gs) % 2 else 0.5 * (gs[len(gs) // 2 - 1] + gs[len(gs) // 2]))
            desc = (sc, cfg, len(rs), sum(r["hit"][1] for r in rs if r["hit"]) / max(1, sum(1 for r in rs if r["hit"])),
                    sum(float(r["seconds"]) for r in rs) / len(rs))
            if a.all:
                print(f"   {grp:16s} {cfg:70s} {'reach ' if sc[0] == 0 else 'gap   '}{sc[1]:.4g}  (matrix {desc[3]:.3g}, {desc[4]:.3g} s)")
            if grp not in best or sc < best[grp][0]:
                best[grp] = desc
        for grp in sorted(best, key=lambda g_: best[g_][0]):
            sc, cfg, k, mat, sec = best[grp]
            kind = "passes+matrix" if sc[0] == 0 else "FAILS, gap"
            print(f"  {grp:16s} {kind:14s} {sc[1]:9.4g}  matrix {mat:6.3g}  {sec:7.3g} s  seeds {k}  {cfg}")


if __name__ == "__main__":
    main()
