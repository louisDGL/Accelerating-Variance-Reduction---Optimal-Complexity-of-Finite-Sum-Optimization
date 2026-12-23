#!/usr/bin/env python3
"""Reads logs of work/ugrid.py: per block (dataset, base) the k best configurations by the mean passes to 1e-6 of
the seeds (all seeds must reach). python3 work/top.py LOG... [-k 4]"""
import re, sys
k = 4
files = [f for f in sys.argv[1:] if not f.startswith("-")]
if "-k" in sys.argv:
    k = int(sys.argv[sys.argv.index("-k") + 1]); files = [f for f in files if f != str(k)]
for fn in files:
    block, rows = None, []
    def flush():
        if block is None:
            return
        ok = sorted((r for r in rows if r[1] is not None), key=lambda r: r[1])
        print(block[:150] + f"   [{len(rows)} configurations, {len(ok)} reach on all seeds]")
        for r in ok[:k]:
            print("      " + r[0])
        if not ok and rows:
            best = min(rows, key=lambda r: r[2])
            print("      none reaches; best final: " + best[0])
    for line in open(fn):
        if line.startswith("#"):
            flush(); block, rows = line.strip(), []
        elif "|| 1e-6:" in line:
            seg = line.split("|| 1e-6:")[1].split("|")[0].split()
            vals = [None if s == "-" else float(s) for s in seg]
            fin = [float(x) for x in re.findall(r"final ((?:\S+ )+?) ", line)[0].split()] if "final" in line else [9]
            mean = None if any(v is None for v in vals) else sum(vals) / len(vals)
            rows.append((line.strip()[:170], mean, max(fin)))
    flush()
