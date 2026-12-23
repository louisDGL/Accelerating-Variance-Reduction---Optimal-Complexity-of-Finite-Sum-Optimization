"""Is an added baseline with a sample-size knob handicapped by the registered tuning? (auditor, 23 Dec 2026)

run.py selects the configuration with the fewest PASSES to 1e-6 on the tuning seeds (function `score`: column 0 of
the checkpoints), while the figure of an added baseline (A5.3, A6.2) and of a second-round method (A4.3) is passes
+ matrix passes. The stored tuning tables do not keep the matrix passes, so the question cannot be read from the
cells. This script scans the tuned hyperparameter of a method on a ratio-4 grid, on the tuning seeds 0 and 1, and
prints per value the median passes, matrix passes and their sum at the first checkpoint at or below 1e-6; then it
runs the value with the smallest sum on a few reporting seeds. It measures; it sets no target.

  python3 adam/tools/cluster.py submit -c 4 -t 30 -n auditor-scan -- python3 <this file> --method bp_ssn_bns
          --hyper c --values 5,20,80,320,1280,5120,20480,81920 --datasets w8a,protein,shuttle [--report-seeds 10,11,12,13,14]
"""
import argparse
import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.path.insert(0, os.path.join(os.getcwd(), "adam", "bench"))

import core  # noqa: E402
import run as harness  # noqa: E402


def med(v):
    v = sorted(v)
    k = len(v)
    return v[k // 2] if k % 2 else 0.5 * (v[k // 2 - 1] + v[k // 2])


def hit(prob, mod, cfg, seed):
    r = harness.execute(prob, mod, dict(cfg), seed, stop_gap=1e-6)
    for p in r["_rec"].points:
        if p[2] <= 1e-6:
            return p[0], p[3]
    return math.inf, math.inf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--hyper", required=True)
    ap.add_argument("--values", required=True)
    ap.add_argument("--datasets", required=True)
    ap.add_argument("--tune-seeds", default="0,1")
    ap.add_argument("--report-seeds", default="10,11,12,13,14")
    args = ap.parse_args()
    mod = harness.load_method(args.method)
    for ds in args.datasets.split(","):
        prob = core.load_problem(ds, "main", "scaled")
        prob.b = 128
        best = None
        for v in [float(x) for x in args.values.split(",")]:
            hs = [hit(prob, mod, {args.hyper: v}, int(s)) for s in args.tune_seeds.split(",")]
            p, m = med([h[0] for h in hs]), med([h[1] for h in hs])
            tot = med([h[0] + h[1] for h in hs])
            print(f"{ds:10s} {args.hyper} = {v:<9g} tuning seeds {args.tune_seeds}: passes {p:.4g}, matrix passes "
                  f"{m:.4g}, sum {tot:.4g}", flush=True)
            if best is None or tot < best[0]:
                best = (tot, v)
        if best is None or not math.isfinite(best[0]):
            print(f"{ds:10s} no value reaches on the tuning seeds", flush=True)
            continue
        hs = [hit(prob, mod, {args.hyper: best[1]}, int(s)) for s in args.report_seeds.split(",")]
        tots = sorted(h[0] + h[1] for h in hs)
        print(f"{ds:10s} smallest sum on the tuning seeds at {args.hyper} = {best[1]:g}; reporting seeds "
              f"{args.report_seeds}: sums {', '.join('%.4g' % t for t in tots)}; median {med(tots):.4g}", flush=True)


if __name__ == "__main__":
    main()
