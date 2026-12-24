"""Table "law x dataset" from the raw lines of work/abl.py (reads work/out/<prefix><dataset>.txt; a few seconds).
    python3 work/table.py <prefix> [--at1]
Cell: the median over the seeds of passes + matrix passes to 1e-6 (log-linearly interpolated crossing), at the best
of the multipliers of the base step for which EVERY seed reaches (the multiplier in brackets); "-" if none, "nr" if the law was not run on the dataset; with
--at1 the cell at the multiplier 1 only. Last columns: number of datasets reached, number where the law is at or
below the first line (the base), geometric mean of cell/base over the datasets where both reach."""
import glob, math, os, re, sys
import numpy as np
pre = sys.argv[1]
at1 = "--at1" in sys.argv
ORDER = ["mushrooms", "phishing", "codrna", "shuttle", "ijcnn1", "protein", "w8a", "seismic", "connect4",
         "sensorless", "rcv1", "realsim", "mnist"]
here = os.path.dirname(os.path.abspath(__file__))
data, laws = {}, []
for ds in ORDER:
    f = os.path.join(here, "out", f"{pre}{ds}.txt")
    if not os.path.exists(f):
        continue
    for m in re.finditer(r"raw (\S+) x(\S+) seed (\d+): fig (\S+) interp (\S+) gap", open(f).read()):
        law, mu, seed, fig, fin = m.group(1), float(m.group(2)), int(m.group(3)), m.group(4), m.group(5)
        if law not in laws:
            laws.append(law)
        data.setdefault(ds, {}).setdefault(law, {}).setdefault(mu, []).append(math.inf if fin == "None" else float(fin))
dss = [d for d in ORDER if d in data]
sys.path.insert(0, here)
import abl  # the order of the laws as declared
eng = "curv" if pre.startswith("curv") else "tas"
decl = [l for l in (abl.LAWS4 if "r4" in pre else abl.LAWS3 if "r3" in pre else abl.LAWS2 if "r2" in pre else abl.LAWS)[eng] if l in laws]
laws = decl + [l for l in laws if l not in decl]
nseed = max(len(v) for d in data.values() for l in d.values() for v in l.values())
def cell(ds, law):
    best = (math.inf, None)
    for mu, v in data[ds].get(law, {}).items():
        if at1 and mu != 1.0:
            continue
        if len(v) < nseed:
            continue
        med = float(np.median(v)) if all(math.isfinite(x) for x in v) else math.inf
        if med < best[0]:
            best = (med, mu)
    return best
print("| law | " + " | ".join(dss) + " | reached | <= base | gm ratio |")
print("|---|" + "---|" * (len(dss) + 3))
base = {ds: cell(ds, laws[0])[0] for ds in dss}
for law in laws:
    row, reach, le, rat = [], 0, 0, []
    for ds in dss:
        v, mu = cell(ds, law)
        if math.isfinite(v):
            reach += 1
            row.append(f"{v:.2f}" + ("" if at1 else f" [{mu:g}]"))
            if v <= base[ds] + 1e-9:
                le += 1
            if math.isfinite(base[ds]):
                rat.append(v / base[ds])
        else:
            row.append("-" if law in data[ds] else "nr")
            if not math.isfinite(base[ds]):
                le += 0
    gm = math.exp(np.mean(np.log(rat))) if rat else float("nan")
    print(f"| {law} | " + " | ".join(row) + f" | {reach} | {le} | {gm:.3f} ({len(rat)}) |")
