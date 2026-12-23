"""Reads the ten-seed cells of one tree and prints, per method and dataset, what the auditor's points R1, R5 and R6
need (auditor of the second round, 23 Dec 2026). It reads result files only (a few seconds).

  python3 <this file> --root <root of a private copy> --methods a,b [--lam main] [--compare <root of another copy>]

Per cell: the selected configuration and whether it sits at the edge of what was tried, the number of tuning
configurations and of extension configurations, per reporting seed the passes and matrix passes at the first
checkpoint with a gap at or below 1e-6 (the rule of dev_score.py), their median with a failure counted as infinite,
the largest passes + matrix passes of a run, the final gap of each seed (a first-passage win shows as a final gap
above 1e-6: note that a reporting run stops at the smallest reportable target, so its final gap is the gap at
that stop and not at 100 passes), and the same at 1e-9. With --compare the medians of the same cells of another
tree are printed next to them.
"""
import argparse
import json
import math
import os

DATASETS = ["mushrooms", "phishing", "codrna", "shuttle", "ijcnn1", "protein", "w8a", "seismic", "connect4",
            "sensorless", "rcv1", "realsim", "mnist", "news20"]
TARGETS = {"mushrooms": 18.5, "phishing": 17.0, "codrna": 4.5, "shuttle": 75, "ijcnn1": 5.5, "protein": 47,
           "w8a": 98.5, "seismic": 10, "connect4": 10, "sensorless": math.inf, "rcv1": 9.0, "realsim": 8.0,
           "mnist": 14, "news20": float("nan")}


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def first(points, target):
    for p in points:
        if num(p[2]) <= target:
            return p[0], num(p[3])
    return None


def med(v):
    v = sorted(v)
    k = len(v)
    return v[k // 2] if k % 2 else 0.5 * (v[k // 2 - 1] + v[k // 2])


def cell(root, lam, ds, method):
    f = os.path.join(root, "adam", "results", "bench", "scaled", lam, ds, method + ".json")
    if not os.path.exists(f):
        return None
    try:
        return json.load(open(f))
    except Exception:
        return None


def figures(c, track, target):
    tr = c.get(track)
    if not tr or not tr.get("runs"):
        return None
    out = []
    for r in tr["runs"]:
        h = first(r["points"], target)
        out.append((r["seed"], h, r))
    return out


def summary(c, track, target):
    fig = figures(c, track, target)
    if fig is None:
        return None
    tot = [h[0] + h[1] if h else math.inf for _, h, _ in fig]
    k = sum(1 for _, h, _ in fig if h)
    return med(tot), k, len(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--methods", required=True)
    ap.add_argument("--lam", default="main")
    ap.add_argument("--compare", default=None)
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--seeds", action="store_true", help="print the per-seed lines")
    args = ap.parse_args()
    for method in args.methods.split(","):
        print(f"=== {method} (lam {args.lam})")
        for ds in args.datasets.split(","):
            c = cell(args.root, args.lam, ds, method)
            if c is None:
                continue
            tu = c.get("tuned") or {}
            sel = tu.get("selected")
            tun = tu.get("tuning") or []
            ext = tu.get("extension_configurations")
            edge = tu.get("selected_at_edge_of_tried_values")
            s6 = summary(c, "tuned", 1e-6)
            s9 = summary(c, "tuned", 1e-9)
            d6 = summary(c, "default", 1e-6)
            line = f"{ds:11s} target {TARGETS.get(ds)}: selected {sel}"
            line += f"; {len(tun)} tuning configurations, extension {ext}, at edge {edge}"
            print(line)
            if s6:
                fig = figures(c, "tuned", 1e-6)
                tots = [r["passes"] + num(r["matrix_passes"]) for _, _, r in fig]
                mat = [h[1] for _, h, _ in fig if h]
                fg = [num(r.get("final_gap_full")) for _, _, r in fig]
                above = sum(1 for g in fg if not g <= 1e-6)
                better = s6[1] >= 6 and s6[0] < TARGETS.get(ds, math.nan)
                if ds == "sensorless":
                    better = s6[1] >= 6
                print(f"    1e-6: median passes+matrix {s6[0]:.4g} ({s6[1]}/{s6[2]} seeds) "
                      f"{'BETTER' if better else 'not better'}; matrix passes at the hit: "
                      f"{(min(mat) if mat else float('nan')):.3g} to {(max(mat) if mat else float('nan')):.3g}; "
                      f"largest passes+matrix of a run {max(tots):.4g}; seeds whose final gap is above 1e-6: {above}; "
                      f"statuses {sorted(set(r['status'] for _, _, r in fig))}")
                if args.seeds:
                    for seed, h, r in fig:
                        print(f"        seed {seed}: hit {h}, end {r['passes']} passes, {r['matrix_passes']} matrix, "
                              f"final gap {r.get('final_gap_full')}, {r['status']}")
            if s9:
                print(f"    1e-9: median {s9[0]:.4g} ({s9[1]}/{s9[2]})", end="")
                print(f";  default track 1e-6: median {d6[0]:.4g} ({d6[1]}/{d6[2]})" if d6 else "")
            if args.compare:
                c2 = cell(args.compare, args.lam, ds, method)
                if c2 is not None:
                    t6 = summary(c2, "tuned", 1e-6)
                    sel2 = (c2.get("tuned") or {}).get("selected")
                    print(f"    other tree: selected {sel2}; 1e-6 median {t6[0] if t6 else None} "
                          f"({t6[1] if t6 else '-'}/{t6[2] if t6 else '-'})"
                          f"{'  SAME MEDIAN' if (t6 and s6 and t6[0] == s6[0]) else '  DIFFERENT' if (t6 and s6) else ''}")


if __name__ == "__main__":
    main()
