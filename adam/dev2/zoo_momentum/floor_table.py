"""Summary of work/floors.py logs (reads the logs only): per dataset and law, the smallest gap at 100 passes over the
five lr values, and the fewest passes to 1e-3 over the five lr values (one run each, seed 0)."""
import os
import re
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAWS = ["adam", "nadam", "amsgrad", "adabelief", "adan", "adopt", "ademamix", "lion"]
rows = {}
for name in ("zoo_momentum-fl1.log", "zoo_momentum-fl2.log"):
    f = os.path.join(HERE, "adam", "results", "logs", name)
    if not os.path.exists(f):
        continue
    for line in open(f):
        m = re.match(r"FLOOR (\S+)\s+(\S+)\s+lr (\S+): gap at (\S+) passes (\S+), smallest (\S+), passes to 1e-3 (\S+),", line)
        if not m:
            continue
        ds, law, lr, ps, last, best, p3 = m.groups()
        last = float(last) if float(ps) >= 99.9 else float("inf")      # diverged runs stop early
        p3 = None if p3 == "None" else float(p3)
        r = rows.setdefault(ds, {}).setdefault(law, {"last": float("inf"), "p3": None, "n": 0})
        r["n"] += 1
        if last < r["last"]:
            r["last"], r["lr_last"] = last, float(lr)
        if p3 is not None and (r["p3"] is None or p3 < r["p3"]):
            r["p3"], r["lr_p3"] = p3, float(lr)
which = sys.argv[1] if len(sys.argv) > 1 else "last"
print(f"{'dataset':<11}" + "".join(f"{l:>10}" for l in LAWS))
for ds in sorted(rows):
    cells = []
    for l in LAWS:
        r = rows[ds].get(l)
        if r is None:
            cells.append("-")
        elif which == "last":
            cells.append("div" if r["last"] == float("inf") else f"{r['last']:.1e}")
        else:
            cells.append("none" if r["p3"] is None else f"{r['p3']:.1f}")
        if r is not None and r["n"] < 5:
            cells[-1] += f"({r['n']})"
    print(f"{ds:<11}" + "".join(f"{c:>10}" for c in cells))
