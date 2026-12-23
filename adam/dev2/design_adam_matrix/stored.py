"""Ten-seed figures of stored cells: python3 work/stored.py ROOT method [method ...]
(ROOT: the repository or the private copy). Prints, per dataset, reach k/10 and the median of passes + matrix passes
at the first checkpoint with gap <= 1e-6 (median over the ten reporting seeds, a seed that does not reach counted as
+inf), and the median loop seconds at that checkpoint over the seeds that reach."""
import json, os, sys
import numpy as np
root, methods = sys.argv[1], sys.argv[2:]
DS = ["mushrooms", "phishing", "codrna", "shuttle", "ijcnn1", "protein", "w8a", "seismic", "connect4", "sensorless", "mnist"]
for m in methods:
    print("==", m)
    for ds in DS:
        f = os.path.join(root, "adam", "results", "bench", "scaled", "main", ds, m + ".json")
        if not os.path.exists(f):
            print(f"  {ds:11s} no cell"); continue
        t = json.load(open(f))["tuned"]
        vals, secs = [], []
        for run in t["runs"]:
            hit = next((p for p in run["points"] if float(p[2]) <= 1e-6), None)
            vals.append(hit[0] + hit[3] if hit else float("inf"))
            if hit: secs.append(hit[1])
        k = sum(np.isfinite(vals))
        med = float(np.median(vals))
        sel = {a: float("%.4g" % b) for a, b in t["selected"].items()}
        print(f"  {ds:11s} reach {k}/{len(vals)}  median {'%.4g' % med if np.isfinite(med) else 'not reached'}"
              f"  loop s {'%.3g' % np.median(secs) if secs else '-'}  selected {sel}")
