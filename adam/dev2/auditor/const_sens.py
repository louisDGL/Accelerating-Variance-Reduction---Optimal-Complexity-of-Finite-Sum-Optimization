"""Which constant breaks first? One-at-a-time changes of the untuned constants of a leader (auditor, 24 Dec 2026).

The engines accept an override of every option through a configuration key that starts with "_". On each problem (a
small-n subset built by small_n.subset, or a stage A dataset when the size is 0) the method runs with one constant
changed, at three values of lr (the given one times 1/2, 1, 2), seeds 2 to 5, and the best median of passes + matrix
passes over the three is printed: both sides are retuned. An audit of sensitivity, not a design: nothing is kept.

  python3 adam/tools/cluster.py submit -c 8 -t 40 -n audit_new-cs -- python3 <this file> --method mf_merge4
          --plan '{"w8a:2000": 0.8}'
"""
import argparse
import json
import math
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import small_n  # noqa: E402  (sets the thread variables and the import paths)

import core  # noqa: E402
import run as harness  # noqa: E402

VAR = [("as submitted", {}),
       ("rows 512, 4/dim", {"_rows": 512, "_rows_mult": 4.0}), ("rows 256, 2/dim", {"_rows": 256, "_rows_mult": 2.0}),
       ("rows 2048, 16/dim", {"_rows": 2048, "_rows_mult": 16.0}),
       ("rows0_mult 1", {"_rows0_mult": 1.0}),
       ("feed every 1/4 pass", {"_refresh_cap": 0.25}), ("feed every 1 pass", {"_refresh_cap": 1.0}),
       ("feed every 2 passes", {"_refresh_cap": 2.0}),
       ("first feed gap 32", {"_refresh_first": 32}),
       ("exponent 1/2", {"_exponent": 0.5}), ("exponent 3/4", {"_exponent": 0.75}), ("exponent 1", {"_exponent": 1.0}),
       ("no importance rows", {"_imp_share": 0.0}), ("importance share psi", {"_imp_share": 1.0}),
       ("beta2 0.2", {"_beta2": 0.2}), ("beta2 0.8", {"_beta2": 0.8}),
       ("floor 0", {"_diag_floor": 0.0}), ("floor 1", {"_diag_floor": 1.0}),
       ("beta1 0", {"_beta1": 0.0}), ("beta1 0.8", {"_beta1": 0.8}), ("no burn-in", {"_burn": 0}),
       ("clip 0.5", {"_clip": 0.5}), ("clip 2", {"_clip": 2.0})]


def one(job):
    try:
        return small_n.one(job)[0]
    except Exception as e:
        return f"{type(e).__name__}: {str(e)[:60]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--plan", required=True)
    a = ap.parse_args()
    for spec, lr in json.loads(a.plan).items():
        name, m = spec.split(":")
        if int(m):
            p = small_n.subset(name, int(m))
        else:
            p = core.load_problem(name, "main", "scaled")
            p.b = 128
        small_n.PROB = p
        jobs = [(a.method, dict(o, lr=lr * f), s) for _, o in VAR for f in (0.5, 1.0, 2.0) for s in range(2, 6)]
        with Pool(len(os.sched_getaffinity(0))) as pool:
            res = pool.map(one, jobs, chunksize=1)
        print(f"== {a.method} on {spec}: n {p.n}, d {p.d}, K {p.K}", flush=True)
        for i, (label, _) in enumerate(VAR):
            best = None
            for j, f in enumerate((0.5, 1.0, 2.0)):
                r = res[12 * i + 4 * j:12 * i + 4 * j + 4]
                if any(isinstance(x, str) for x in r):
                    print(f"  {label}: {[x for x in r if isinstance(x, str)][0]}")
                    break
                v = [sum(h) if h else math.inf for h in r]
                pp = [h[0] if h else math.inf for h in r]
                k = (small_n.med(v), small_n.med(pp), f, sum(x < math.inf for x in v), max(v))
                best = k if best is None or k[0] < best[0] else best
            if best:
                print(f"  {label:22s} best median {best[0]:7.4g} (passes alone {best[1]:.4g}), {best[3]}/4, largest "
                      f"{best[4]:.4g}, at lr x{best[2]:g}", flush=True)


if __name__ == "__main__":
    main()
