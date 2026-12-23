"""Paired per-seed comparison (reads result files only): for each dataset, per reporting seed, passes + matrix passes
to 1e-6 of a variant (private copy of zoo_momentum) and of its base method (evaluator's tree). Prints the medians,
the number of seeds where the variant is lower / equal / higher, and the selected configurations.
Usage: python3 work/paired.py BASE VARIANT[,VARIANT...]"""
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL = os.path.join(os.path.dirname(HERE), "evaluator")
REL = os.path.join("adam", "results", "bench", "scaled", "main")


def per_seed(root, ds, m, tgt=1e-6):
    f = os.path.join(root, REL, ds, m + ".json")
    if not os.path.exists(f):
        return None, None
    j = json.load(open(f))
    out = {}
    for r in j["tuned"]["runs"]:
        hit = [p for p in r["points"] if p[2] <= tgt]
        out[r["seed"]] = (hit[0][0] + hit[0][3]) if hit else float("inf")
    return out, j["tuned"]["selected"]


def med(xs):
    xs = sorted(xs)
    k = len(xs)
    return (xs[k // 2] if k % 2 else 0.5 * (xs[k // 2 - 1] + xs[k // 2])) if k else None


base = sys.argv[1]
for var in sys.argv[2].split(","):
    print(f"== {var} against {base} (passes + matrix passes to 1e-6, seeds 10-19; inf = not reached)")
    for ds in sorted(os.listdir(os.path.join(HERE, REL))):
        a, sa = per_seed(EVAL, ds, base)
        b, sb = per_seed(HERE, ds, var)
        if a is None or b is None:
            continue
        seeds = sorted(set(a) & set(b))
        lo = sum(b[s] < a[s] for s in seeds)
        eq = sum(b[s] == a[s] for s in seeds)
        hi = sum(b[s] > a[s] for s in seeds)
        print(f"  {ds:<10} base {med([a[s] for s in seeds])!s:<7} variant {med([b[s] for s in seeds])!s:<7} "
              f"lower/equal/higher {lo}/{eq}/{hi}   sel base {({k: round(v, 4) for k, v in sa.items()})} "
              f"variant {({k: round(v, 4) for k, v in sb.items()})}")
