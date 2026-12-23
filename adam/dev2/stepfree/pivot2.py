"""Pivot of a grid file with the datasets as columns: python3 work/pivot2.py FILE key1,key2,..."""
import json, re, sys
from collections import OrderedDict
rows, dss = OrderedDict(), []
keys = sys.argv[2].split(",")
for f in sys.argv[1].split(","):
    for line in open(f):
        if line.startswith("#"): continue
        m = re.match(r"(\S+)\s+(\S+)\s+(\{.*?\})\s+passes (\S+)", line)
        ds, label, cfg, ps = m.group(1), m.group(2), json.loads(m.group(3)), m.group(4).split("/")
        ok = [float(p) for p in ps if p != "-"]
        cell = f"{sum(ok)/len(ok):.1f}" if len(ok) == len(ps) else f"({len(ok)}/{len(ps)})"
        rows.setdefault((label,) + tuple(cfg.get(k) for k in keys), {})[ds] = cell
        if ds not in dss: dss.append(ds)
print(f"{'label':<8} " + " ".join(f"{k:<10}" for k in keys) + " | " + " ".join(f"{d:<9}" for d in dss))
for k, r in rows.items():
    print(f"{k[0]:<8} " + " ".join(f"{str(v):<10}" for v in k[1:]) + " | " + " ".join(f"{r.get(d,''):<9}" for d in dss))
