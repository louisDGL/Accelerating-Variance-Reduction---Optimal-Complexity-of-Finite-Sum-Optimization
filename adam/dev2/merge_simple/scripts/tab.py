"""Markdown table of the BEST lines printed by work/exp.py: rows = labels, columns = datasets.
Usage: python3 work/tab.py <prefix of the job logs, e.g. e1> [dataset order, comma separated]"""
import glob, os, re, sys
here = os.path.dirname(os.path.abspath(__file__))
logs = sorted(glob.glob(os.path.join(here, "..", "adam", "results", "logs", f"merge_simple-{sys.argv[1]}*.log")))
cell, labels, dss = {}, [], []
for f in logs:
    for line in open(f):
        if not line.startswith("BEST ") or "per (dataset" in line:
            continue
        ds, rest = line[5:16].strip(), line[16:]
        lab, tail = rest[:34].strip(), rest[34:].strip()
        if lab not in labels:
            labels.append(lab)
        if ds not in dss:
            dss.append(ds)
        m = re.match(r"(.+?)\s+at lr ([0-9.e+-]+)( \(edge of the grid\))?", tail)
        if m:
            cell[(lab, ds)] = f"{m.group(1).strip()} ({m.group(2)}{'*' if m.group(3) else ''})"
        else:
            cell[(lab, ds)] = "no"
if len(sys.argv) > 2:
    dss = [d for d in sys.argv[2].split(",") if d in dss]
key = lambda s: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s.split()[0])]
labels.sort(key=key)
print("| variant | " + " | ".join(dss) + " |")
print("|---|" + "---|" * len(dss))
for lab in labels:
    print(f"| {lab} | " + " | ".join(cell.get((lab, d), "") for d in dss) + " |")
