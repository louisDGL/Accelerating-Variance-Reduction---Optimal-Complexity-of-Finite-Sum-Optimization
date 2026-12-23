"""Prints the diagnostics that an engine leaves after a run (auditor of the second round, 23 Dec 2026): for
instance the number of restarts of the first moment, of clipped steps, of refreshes. Used for point R1: how
often is the first moment zeroed, how often is the step shortened, in a selected configuration.

  python3 adam/tools/cluster.py run -c 4 -t 9 -n auditor-q -- python3 <this file> --method M --engine _acc_curv
          --dataset D --cfg '{"lr": 0.1}' [--seeds 10,11] [--stop-gap 1e-6] [--attr LAST]

Run from the root of a private copy that holds the method file. One run per seed, to the stop gap or to the
budget of 100 passes; prints the scalar entries of the dictionary `attr` of the engine module, the number of
updates, and the passes and matrix passes at the first checkpoint at or below 1e-6.
"""
import argparse
import importlib
import json
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.path.insert(0, os.path.join(os.getcwd(), "adam", "bench"))
sys.path.insert(0, os.path.join(os.getcwd(), "adam", "bench", "methods"))

import core  # noqa: E402
import run as harness  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--seeds", default="10")
    ap.add_argument("--stop-gap", type=float, default=1e-6)
    ap.add_argument("--attr", default="LAST")
    args = ap.parse_args()
    prob = core.load_problem(args.dataset, "main", "scaled")
    prob.b = 128
    mod = harness.load_method(args.method)
    eng = importlib.import_module(args.engine)
    cfg = json.loads(args.cfg)
    for seed in [int(s) for s in args.seeds.split(",")]:
        r = harness.execute(prob, mod, dict(cfg), seed, stop_gap=args.stop_gap)
        hit = next(((p[0], p[3]) for p in r["_rec"].points if float(p[2]) <= 1e-6), None)
        last = {k: v for k, v in dict(getattr(eng, args.attr)).items() if isinstance(v, (int, float, str, bool))}
        print(f"{args.method} on {args.dataset}, {json.dumps(cfg)}, seed {seed}: {r['updates']} updates, status "
              f"{r['status']}, hit {hit}; {args.attr} = {json.dumps(last)}", flush=True)


if __name__ == "__main__":
    main()
