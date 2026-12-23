"""Does the second moment of adam_visit shape its step in the selected configurations? (auditor, 23 Dec 2026)

adam_visit steps by lr * mhat / (sqrt(Vhat) + eps_rel * rms), rms = sqrt(mean of the positive entries of Vhat).
When eps_rel is large the entrywise root sqrt(Vhat) is dominated by the scalar eps and the step tends to
(lr / eps_rel) * mhat / rms: a table estimator with momentum and ONE scalar normalization, no per-coordinate
second moment. This script runs, per dataset, the configuration selected by the evaluator's tuning and its scalar
limit (lr and eps_rel both multiplied by `--factor`, same ratio lr / eps_rel), on a few reporting seeds, and prints
the passes to 1e-6 of both. Equal figures mean that the per-coordinate second moment plays no part in the result.

Run from the root of a private copy that holds adam_visit, through the cluster helper:
  python3 adam/tools/cluster.py run -c 8 -t 9 -n auditor-q -- python3 <this file> --cells <root of the evaluator's copy>
          [--datasets phishing,ijcnn1] [--seeds 10,11,12] [--factor 1000] [--method adam_visit]
          [--lr-mults 0.5,1,2] [--eps-rel 1]
"""
import argparse
import json
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.path.insert(0, os.path.join(os.getcwd(), "adam", "bench"))

import core  # noqa: E402
import run as harness  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", required=True)
    ap.add_argument("--method", default="adam_visit")
    ap.add_argument("--datasets", default="phishing,ijcnn1,connect4,seismic,mushrooms")
    ap.add_argument("--seeds", default="10,11,12")
    ap.add_argument("--factor", type=float, default=1000.0)
    ap.add_argument("--passes", type=float, default=100.0)
    ap.add_argument("--eps-rel", type=float, default=1.0, help="eps_rel of a method that fixes it (mf_merge1: 1)")
    ap.add_argument("--lr-mults", default="1", help="the scalar limit is run at lr * factor * each of these")
    args = ap.parse_args()
    mod = harness.load_method(args.method)
    for ds in args.datasets.split(","):
        f = os.path.join(args.cells, "adam", "results", "bench", "scaled", "main", ds, args.method + ".json")
        sel = json.load(open(f))["tuned"]["selected"]
        prob = core.load_problem(ds, "main", "scaled")
        prob.b = 128
        eps = sel.get("eps_rel", args.eps_rel)            # a method whose eps_rel is a fixed constant: --eps-rel
        cases = [("selected", sel)]
        for mult in [float(x) for x in args.lr_mults.split(",")]:
            cases.append((f"scalar limit x{mult:g}", {"lr": sel["lr"] * args.factor * mult, "eps_rel": eps * args.factor}))
        for name, cfg in cases:
            out = []
            for seed in [int(s) for s in args.seeds.split(",")]:
                r = harness.execute(prob, mod, dict(cfg), seed, budget=args.passes, stop_gap=1e-6)
                p = core.passes_to(r["_rec"].points, 1e-6, args.passes)
                fg = r["final_gap_full"]                    # a string when the gap is not finite (diverged run)
                fg = "%.2g" % fg if isinstance(fg, float) else str(fg)
                out.append("not reached (final gap %s, %s)" % (fg, r["status"][:8]) if p is None else "%.3f" % p)
            print(f"{ds:10s} {name:18s} lr {cfg['lr']:.5g} eps_rel {cfg.get('eps_rel', eps):.5g}: passes to 1e-6, seeds "
                  f"{args.seeds}: {', '.join(out)}", flush=True)


if __name__ == "__main__":
    main()
