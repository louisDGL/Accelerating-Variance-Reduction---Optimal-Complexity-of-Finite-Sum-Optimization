"""The count of A4.3 in seconds, from stored cells only (auditor of the second round, 23 Dec 2026). Reads result
files (a few seconds); computes nothing.

  python3 <this file> --published <root that holds the stored cells of the published methods>
                      --dev <root of the private copy whose cells are read for the development methods>
                      --methods mf_merge3,ms_adam_one_v2 [--lam main] [--added bp_ssn_bns,bp_ssn_bns_c20]

Per dataset: the published method (role "published" in its cell, at least 6 of 10 seeds reaching) with the
smallest median of the loop seconds at the first checkpoint whose gap is at or below 1e-6, and the same median for
each development method; the ratio; and the count of datasets where the development method is strictly faster.
--added: published baselines added in the second round, read in the --dev tree and joined to the published side.

WHAT THE SECONDS ARE. The cells store the loop seconds of runs made inside a pool of workers, on whatever node ran
the cell: the two sides of a ratio were not timed on the same node, and none of this is the protocol's timing (one
core, all methods of a table on one node, median of three repetitions: Section 4). The table is INDICATIVE: it
says which side of 1 a ratio is on when the ratio is far from 1, nothing finer.
"""
import argparse
import glob
import json
import math
import os

DATASETS = ["mushrooms", "phishing", "codrna", "shuttle", "ijcnn1", "protein", "w8a", "seismic", "connect4",
            "sensorless", "rcv1", "realsim", "mnist"]


def med(v):
    v = sorted(v)
    k = len(v)
    return v[k // 2] if k % 2 else 0.5 * (v[k // 2 - 1] + v[k // 2])


def read(path):
    try:
        return json.load(open(path))
    except Exception:
        return None


def seconds(c, target=1e-6):
    """(median loop seconds at the hit, seeds reaching, seeds, median passes + matrix passes at the hit)."""
    tr = (c or {}).get("tuned")
    if not tr or not tr.get("runs"):
        return None
    s, p = [], []
    for r in tr["runs"]:
        h = next((q for q in r["points"] if float(q[2]) <= target), None)
        s.append(float(h[1]) if h else math.inf)
        p.append(h[0] + float(h[3]) if h else math.inf)
    return med(s), sum(1 for x in s if x < math.inf), len(s), med(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--published", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--methods", required=True)
    ap.add_argument("--added", default="")
    ap.add_argument("--lam", default="main")
    args = ap.parse_args()
    sub = os.path.join("adam", "results", "bench", "scaled", args.lam)
    methods = args.methods.split(",")
    added = [m for m in args.added.split(",") if m]
    count = {m: 0 for m in methods}
    ran = {m: 0 for m in methods}
    print("dataset | fastest published method: median loop s to 1e-6 (seeds; passes + matrix passes) | "
          + " | ".join(f"{m}: loop s (passes + matrix passes), ratio" for m in methods))
    for ds in DATASETS:
        best = None
        cells = [(os.path.basename(f)[:-5], read(f)) for f in glob.glob(os.path.join(args.published, sub, ds, "*.json"))]
        cells += [(m, read(os.path.join(args.dev, sub, ds, m + ".json"))) for m in added]
        for name, c in cells:
            if name.startswith("_") or c is None or c.get("role") != "published":
                continue
            s = seconds(c)
            if s is None or s[1] < 0.6 * s[2]:
                continue
            if best is None or s[0] < best[1]:
                best = (name, s[0], s[1], s[2], s[3])
        line = f"{ds:10s} | " + (f"{best[0]} {best[1]:.3g} ({best[2]}/{best[3]}; {best[4]:.4g})" if best
                                 else "none reaches")
        for m in methods:
            s = seconds(read(os.path.join(args.dev, sub, ds, m + ".json")))
            if s is None:
                line += " | -"
                continue
            ran[m] += 1
            reach = s[1] >= 0.6 * s[2]
            faster = reach and (best is None or s[0] < best[1])
            count[m] += int(faster)
            ratio = "" if (best is None or not reach) else f", ratio {s[0] / best[1]:.2f}"
            line += f" | {s[0]:.3g} ({s[3]:.4g}){ratio}{' FASTER' if faster else ''}"
        print(line)
    for m in methods:
        print(f"{m}: strictly faster than the fastest published method on {count[m]} of {ran[m]} datasets run "
              f"(indicative seconds, see the docstring)")


if __name__ == "__main__":
    main()
