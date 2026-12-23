"""Per-seed reading of the stored results of one method in this tree (the registered tune): for every dataset, the
passes and matrix passes at the first checkpoint at or below the target on each of the ten reporting seeds, their
medians, the median of the sum (the figure of dev_score.py), the selected configuration, the number of tuning
configurations and whether the selection sits at an edge of the tried values. No computation: it reads JSON.
Usage (root of the private copy): python3 work/perseed.py method [target]"""
import json, os, sys
m = sys.argv[1]
target = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-6
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "adam", "results", "bench", "scaled", "main")
med = lambda v: (sorted(v)[len(v) // 2 - 1] + sorted(v)[len(v) // 2]) / 2 if len(v) % 2 == 0 else sorted(v)[len(v) // 2]
for ds in ("mushrooms", "phishing", "codrna", "shuttle", "ijcnn1", "protein", "w8a", "seismic", "connect4",
           "sensorless", "mnist"):
    f = os.path.join(root, ds, m + ".json")
    if not os.path.exists(f):
        print(f"{ds:<10s} not run"); continue
    d = json.load(open(f))
    for trk in ("tuned", "default"):
        blk = d.get(trk)
        if not blk:
            continue
        hits = []
        for r in sorted(blk["runs"], key=lambda r: r["seed"]):
            hit = next(((p[0], p[3] or 0.0, p[1]) for p in r["points"] if p[2] is not None and p[2] <= target), None)
            hits.append(hit)
        ok = [h for h in hits if h is not None]
        k = len(ok)
        tot = sorted([h[0] + h[1] for h in ok] + [float("inf")] * (len(hits) - k))
        cfg = blk.get("selected") if trk == "tuned" else blk.get("cfg")
        extra = ""
        if trk == "tuned":
            extra = (f" | {blk.get('configurations')} cfgs, {blk.get('configurations_reaching_target')} reach, "
                     f"{blk.get('configurations_diverged')} diverged, ext {blk.get('extension_configurations')}, "
                     f"edge {any((blk.get('selected_at_edge_of_tried_values') or {}).values())}")
        if k:
            print(f"{ds:<10s} {trk:<7s} reach {k}/10 | median of the sum {med(tot):.4g} | median passes "
                  f"{med([h[0] for h in ok]):.4g}, median matrix {med([h[1] for h in ok]):.4g}, median loop s "
                  f"{med([h[2] for h in ok]):.3g} | sums per seed: "
                  + " ".join("-" if h is None else f"{h[0] + h[1]:.4g}" for h in hits)
                  + f" | memory {blk['runs'][0].get('memory_floats')} floats | {cfg}{extra}")
        else:
            gaps = [min(p[2] for p in r["points"] if p[2] is not None) for r in blk["runs"]]
            print(f"{ds:<10s} {trk:<7s} reach 0/10 | smallest gap per seed: " + " ".join(f"{g:.2e}" for g in gaps)
                  + f" | {cfg}{extra}")
