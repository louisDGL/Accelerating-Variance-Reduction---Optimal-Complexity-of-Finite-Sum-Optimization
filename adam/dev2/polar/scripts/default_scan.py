"""For the groups given: per configuration (lr, q), the datasets on which every seed run reaches 1e-6 and the totals.
  python3 work/default_scan.py f_b9[,f_b0] [mixed]
Reads work/abl/*.jsonl only. "mixed": the group is chosen per dataset by the rule beta1 = 1 - 1/(K-1)."""
import json, sys, math, os
from collections import defaultdict
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DS = ["mushrooms", "phishing", "codrna", "ijcnn1", "shuttle", "seismic", "connect4", "protein", "w8a", "sensorless"]
TARGET = {"mushrooms": 18.5, "phishing": 17.01, "codrna": 4.501, "shuttle": 75, "ijcnn1": 5.502, "protein": 33, "w8a": 25,
          "seismic": 10, "connect4": 10, "sensorless": 100}
K = {"mushrooms": 2, "phishing": 2, "codrna": 2, "ijcnn1": 2, "w8a": 2, "shuttle": 7, "seismic": 3, "connect4": 3,
     "protein": 3, "sensorless": 11}
RULE = {2: "f_b0", 3: "f_b5", 7: "f_b9", 11: "f_b9"}
groups = sys.argv[1].split(",")
for grp in groups:
    tab = defaultdict(dict)
    for ds in DS:
        g = RULE[K[ds]] if grp == "mixed" else grp
        by = defaultdict(list)
        for line in open(os.path.join(ROOT, "work", "abl", ds + ".jsonl")):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r["group"] == g:
                by[(r["cfg"]["lr"], r["cfg"]["q"])].append(r["total"])
        for k, v in by.items():
            tab[k][ds] = None if (None in v or len(v) < 2) else sum(v) / len(v)
    print(f"== {grp}: (lr, q): datasets reached of {len(DS)}, below target, geometric mean of total/target where reached; then the totals")
    rows = []
    for k, d in tab.items():
        ok = [ds for ds in DS if d.get(ds) is not None]
        below = [ds for ds in ok if d[ds] < TARGET[ds]]
        gm = math.exp(sum(math.log(d[ds] / TARGET[ds]) for ds in ok) / len(ok)) if ok else float("nan")
        rows.append((-len(below), -len(ok), gm, k, " ".join(f"{ds[:5]} {d[ds]:.1f}" if d.get(ds) is not None else f"{ds[:5]} -" for ds in DS)))
    for nb, no, gm, k, txt in sorted(rows)[:6]:
        print(f"  {k}: reached {-no}, below {-nb}, gm {gm:.3f} | {txt}")
