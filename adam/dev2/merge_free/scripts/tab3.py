"""Tabulates a log of runs.py: one line per (dataset, method, cfg), the sums passes + matrix passes at 1e-6 and at
1e-9 over the seeds (in seed order), '-' = not reached. Usage: python3 work/tab3.py <log>"""
import re
import sys
from collections import OrderedDict

rows = OrderedDict()
for line in open(sys.argv[1]):
    m = re.match(r"(\S+)\s+(\S+)\s+seed (\d+) cfg (\{.*?\}): (.*)", line)
    if not m:
        continue
    ds, meth, seed, cfg, rest = m.groups()
    a = re.search(r"1e-06: (?:-|[\d.]+\+[\d.]+=([\d.]+))", rest)
    b = re.search(r"1e-09: (?:-|[\d.]+\+[\d.]+=([\d.]+))", rest)
    extra = re.sub(r'"lr": [^,}]*,?\s*', "", cfg).strip("{} ")
    rows.setdefault((ds, meth + (" " + extra if extra else "")), {})[int(seed)] = (a.group(1) if a and a.group(1) else "-",
                                                    b.group(1) if b and b.group(1) else "-")
for (ds, meth), d in rows.items():
    s = sorted(d)
    print(f"{ds:11s} {meth:30s} 1e-6: " + " ".join(f"{d[k][0]:>6s}" for k in s) + "   1e-9: " +
          " ".join(f"{d[k][1]:>6s}" for k in s))
