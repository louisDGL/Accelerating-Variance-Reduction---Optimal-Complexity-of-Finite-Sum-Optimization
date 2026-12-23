"""Reads stored ten-seed cells (a results tree given as argument) and prints, per dataset and method, the median over
the reporting seeds of passes + matrix passes at the first checkpoint below 1e-3 and below 1e-6, and the median of
the per-seed difference (the tail). Reads files only.
Usage: python3 work/head_tail.py RESULTS_ROOT method1,method2 [lam]"""
import json, sys, os, statistics as st
root, methods = sys.argv[1], sys.argv[2].split(",")
lam = sys.argv[3] if len(sys.argv) > 3 else "main"
DS = ["mushrooms", "phishing", "codrna", "shuttle", "ijcnn1", "protein", "w8a", "seismic", "connect4", "sensorless", "rcv1", "realsim", "mnist"]
def first(points, t):
    for p in points:
        if p[2] is not None and isinstance(p[2], (int, float)) and p[2] <= t and p[0] <= 100 + 1e-9:
            return p[0] + (p[3] or 0.0)
    return None
print("dataset method | to 1e-3 | to 1e-6 | tail (median of per-seed differences) | seeds reaching 1e-6")
for ds in DS:
    for m in methods:
        f = os.path.join(root, "scaled", lam, ds, m + ".json")
        if not os.path.exists(f):
            continue
        d = json.load(open(f))
        runs = d.get("tuned", {}).get("runs", [])
        a = [first(r["points"], 1e-3) for r in runs]
        b = [first(r["points"], 1e-6) for r in runs]
        ok = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
        if len(ok) < 6:
            print("%-10s %-18s | reaches 1e-6 on %d of %d seeds" % (ds, m, len(ok), len(runs)))
            continue
        print("%-10s %-18s | %6.2f | %6.2f | %6.2f | %d/%d" % (ds, m, st.median(x for x, _ in ok), st.median(y for _, y in ok),
              st.median(y - x for x, y in ok), len(ok), len(runs)))
