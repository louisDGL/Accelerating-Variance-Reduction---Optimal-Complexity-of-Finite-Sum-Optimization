"""Compact table of the oracle cells of the private copy: per dataset and oracle method, the median over the ten
reporting seeds of (passes + matrix passes) to 1e-6 (failures infinite; reached if at least 6 of 10), with k/10, and
the tuning-seed score; read with the functions of adam/tools/dev_score.py (same rule as the feedback loop).
Usage (root of the private copy): python3 work/orc_table.py m1,m2,... [datasets]"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.join("adam", "tools"))
import dev_score as ds_  # noqa: E402

meths = sys.argv[1].split(",")
DS = (sys.argv[2].split(",") if len(sys.argv) > 2 else
      ["protein", "w8a", "sensorless", "shuttle", "seismic", "phishing", "codrna", "ijcnn1", "connect4", "mushrooms",
       "rcv1", "realsim", "mnist"])
TARGET = {"mushrooms": 18.5, "phishing": 17.01, "codrna": 4.501, "shuttle": 75.0, "ijcnn1": 5.502, "protein": 47.0,
          "w8a": 98.5, "seismic": 10.0, "connect4": 10.0, "sensorless": None, "rcv1": 9.003, "realsim": 8.0,
          "mnist": 14.0}


def cell(dset, m, target=1e-6):
    f = os.path.join("adam", "results", "bench", "scaled", "main", dset, m + ".json")
    if not os.path.exists(f):
        return None
    d = json.load(open(f))
    runs = d["tuned"]["runs"]
    if len(runs) < 10:
        return None
    hits = ds_.to_target(runs, target)
    tot = sorted([h[0] + h[1] for h in hits if h is not None] + [math.inf] * sum(h is None for h in hits))
    k = sum(h is not None for h in hits)
    med = (tot[4] + tot[5]) / 2 if k >= 6 else math.inf
    return med, k, d["tuned"]["selected"]


print("| dataset (target) | " + " | ".join(m.replace("orc_", "") for m in meths) + " |")
print("|---|" + "---|" * len(meths))
for dset in DS:
    row = []
    for m in meths:
        c = cell(dset, m)
        if c is None:
            row.append("-")
        else:
            med, k, sel = c
            row.append(("fails" if not math.isfinite(med) else f"{med:.1f}") + f" ({k}/10)")
    t = TARGET[dset]
    print(f"| {dset} ({t if t else 'none'}) | " + " | ".join(row) + " |")
