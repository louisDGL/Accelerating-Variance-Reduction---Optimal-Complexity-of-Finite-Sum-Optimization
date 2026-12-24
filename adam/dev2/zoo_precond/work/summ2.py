"""Summary of pilot-2 files: per variant and dataset, the best (lr, q) by passes+matrix to 1e-6 on the seeds run
(mean over seeds when several; a config counts only if every seed reaches), and the count below the targets."""
import glob
import json
import sys
from collections import defaultdict

TARGET = {"mushrooms": 13.18, "phishing": 12.54, "codrna": 4.501, "shuttle": 74.61, "ijcnn1": 5.502, "protein": 32.75,
          "w8a": 20.68, "seismic": 10, "connect4": 7.085, "sensorless": 1e9, "rcv1": 9.003, "realsim": 8, "mnist": 14}
ORDER = list(TARGET)
rows = []
for pat in sys.argv[1:]:
    for fn in glob.glob(pat):
        rows += [json.loads(l) for l in open(fn)]
cfgs = defaultdict(lambda: defaultdict(list))
for r in rows:
    key = tuple(sorted((k, v) for k, v in r["cfg"].items()))
    cfgs[(r["name"], r["ds"])][key].append(r)
names = sorted({r["name"] for r in rows})
for nm in names:
    cnt, out = 0, []
    for ds in ORDER:
        c = cfgs.get((nm, ds))
        if not c:
            continue
        best = None
        for key, rs in c.items():
            if all(r["p6"] is not None for r in rs):
                v = sum(r["p6"] for r in rs) / len(rs)
                if best is None or v < best[0]:
                    best = (v, dict(key), sum(r["sec"] for r in rs) / len(rs))
        if best is None:
            gaps = [min((r["final_gap"] if isinstance(r["final_gap"], float) else 9.9) for r in rs) for rs in c.values()]
            out.append(f"{ds[:6]}: - ({min(gaps):.0e})")
        else:
            win = best[0] < TARGET[ds]
            cnt += win
            out.append(f"{ds[:6]}: {best[0]:.1f}{'*' if win else ''} (lr {best[1]['lr']:g}, q {best[1].get('q', 1):g})")
    print(f"{nm:14s} [{cnt}] " + " | ".join(out))
