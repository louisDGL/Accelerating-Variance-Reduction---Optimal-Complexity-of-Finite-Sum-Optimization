"""Table of a runs.py log with both targets: rows = cfg variants, columns = dataset, cells = sum at 1e-6 / sum at 1e-9 per seed."""
import json
import re
import sys
from collections import OrderedDict, defaultdict

cells = defaultdict(lambda: defaultdict(list))
dss, vars_ = OrderedDict(), OrderedDict()
for line in open(sys.argv[1]):
    m = re.match(r"(\S+)\s+(\S+)\s+seed (\d+) cfg (\{.*?\}): 1e-06: (\S+).*?\| 1e-09: (\S+)", line)
    if not m:
        continue
    ds, meth, seed, cfg, r6, r9 = m.groups()
    c = json.loads(cfg)
    var = ", ".join(f"{k}={v}" for k, v in c.items() if k.startswith("_")) or "(as is)"
    f = lambda r: "-" if r == "-" else r.split("=")[1]
    cells[var][ds].append(f(r6) + "/" + f(r9))
    dss[ds] = 1
    vars_[var] = 1
print("| variant | " + " | ".join(dss) + " |")
print("|---|" + "---|" * len(dss))
for var in vars_:
    print(f"| {var} | " + " | ".join(", ".join(cells[var][ds]) for ds in dss) + " |")
