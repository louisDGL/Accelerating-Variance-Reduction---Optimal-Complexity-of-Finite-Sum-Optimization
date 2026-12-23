"""Table of a runs.py log: rows = cfg variants (the "_" keys), columns = dataset, cells = the sums at 1e-6 of the seeds."""
import json
import re
import sys
from collections import OrderedDict, defaultdict

cells = defaultdict(lambda: defaultdict(list))
dss, vars_ = OrderedDict(), OrderedDict()
for line in open(sys.argv[1]):
    m = re.match(r"(\S+)\s+(\S+)\s+seed (\d+) cfg (\{.*?\}): 1e-06: (\S+)", line)
    if not m:
        continue
    ds, meth, seed, cfg, res = m.groups()
    c = json.loads(cfg)
    var = ", ".join(f"{k}={v}" for k, v in c.items() if k.startswith("_")) or "(as is)"
    if len(sys.argv) > 2:
        var = meth + " " + var + " lr=%g" % c["lr"]
    v = "-" if res == "-" else res.split("=")[1]
    cells[var][ds].append(v)
    dss[ds] = 1
    vars_[var] = 1
print("| variant | " + " | ".join(dss) + " |")
print("|---|" + "---|" * len(dss))
for var in vars_:
    print(f"| {var} | " + " | ".join(", ".join(cells[var][ds]) for ds in dss) + " |")
