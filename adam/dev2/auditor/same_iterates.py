"""Do two methods give the same iterates? (auditor of the second round, 23 Dec 2026)

A submission that says "method A is method B on the datasets with property P" is checked here: both methods are
run in ONE process with the same configuration and seed, to the stop of the reporting runs (1e-9) or to the
budget, and compared: the passes and matrix passes at the first checkpoint at or below 1e-6, the largest absolute
difference of the final iterates (when both stopped at the same update), and the largest relative difference of
the gaps recorded at the common checkpoints. "Equal to the last bit" is said only when the arrays are equal.

  python3 adam/tools/cluster.py submit -c 4 -t 20 -n auditor-same -- python3 <this file> --a cc_curv_edge
          --b adam_curv_psi --dataset w8a --cfgs '[{"lr": 0.05}]' --seeds 0,1 [--stop-gap 1e-9]
"""
import argparse
import json
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.path.insert(0, os.path.join(os.getcwd(), "adam", "bench"))

import numpy as np  # noqa: E402

import core  # noqa: E402
import run as harness  # noqa: E402


def go(mod, prob, cfg, seed, stop_gap):
    prob.grads, prob.matrix = 0, 0.0
    rec = core.Recorder(prob, budget=core.BUDGET, stop_gap=stop_gap)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        W = mod.run(prob, dict(cfg), seed, rec)
    rec.finish()
    hit = next(((p[0], p[3]) for p in rec.points if p[2] <= 1e-6), None)
    return (None if W is None else np.array(W, copy=True)), rec, hit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--cfgs", required=True, help="JSON list of configurations")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--stop-gap", type=float, default=1e-9)
    args = ap.parse_args()
    prob = core.load_problem(args.dataset, "main", "scaled")
    prob.b = 128
    ma, mb = harness.load_method(args.a), harness.load_method(args.b)
    for cfg in json.loads(args.cfgs):
        for seed in [int(s) for s in args.seeds.split(",")]:
            Wa, ra, ha = go(ma, prob, cfg, seed, args.stop_gap)
            Wb, rb, hb = go(mb, prob, cfg, seed, args.stop_gap)
            k = min(len(ra.points), len(rb.points))
            rel = max((abs(ra.points[i][2] - rb.points[i][2]) / max(abs(rb.points[i][2]), 1e-300) for i in range(k)),
                      default=0.0)
            same_len = len(ra.points) == len(rb.points) and ra.updates == rb.updates
            dW = float(np.abs(Wa - Wb).max()) if (Wa is not None and Wb is not None and same_len) else float("nan")
            bit = Wa is not None and Wb is not None and same_len and np.array_equal(Wa, Wb)
            fmt = lambda h: "not reached" if h is None else f"{h[0]:.5f} + {h[1]:.4g}"
            print(f"{args.dataset} {json.dumps(cfg)} seed {seed}: {args.a} hit {fmt(ha)}, {ra.updates} updates, last "
                  f"gap {ra.points[-1][2]:.3e}, {ra.status} | {args.b} hit {fmt(hb)}, {rb.updates} updates, last gap "
                  f"{rb.points[-1][2]:.3e}, {rb.status} | max |W_a - W_b| {dW:.3e} "
                  f"({'equal to the last bit' if bit else 'not bit-equal'}); largest relative difference of the "
                  f"gaps at the {k} common checkpoints {rel:.3e}", flush=True)


if __name__ == "__main__":
    main()
