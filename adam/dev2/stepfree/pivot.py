"""Pivot of the files written by work/grid.py: per dataset, label and second key, one row over the first key (mean of
the per-seed passes when every seed reaches, 'k/n' reached otherwise). Usage: python3 work/pivot.py FILE KEY1 [KEY2]"""
import json, re, sys
from collections import OrderedDict
rows = OrderedDict()
k1 = sys.argv[2]; k2 = sys.argv[3] if len(sys.argv) > 3 else None
k1s = []
for line in open(sys.argv[1]):
    if line.startswith("#"):
        continue
    m = re.match(r"(\S+)\s+(\S+)\s+(\{.*?\})\s+passes (\S+)", line)
    ds, label, cfg, ps = m.group(1), m.group(2), json.loads(m.group(3)), m.group(4).split("/")
    ok = [float(p) for p in ps if p != "-"]
    cell = f"{sum(ok)/len(ok):.1f}" if len(ok) == len(ps) else f"({len(ok)}/{len(ps)})"
    key = (ds, label, cfg.get(k2) if k2 else "")
    rows.setdefault(key, {})[cfg[k1]] = cell
    if cfg[k1] not in k1s:
        k1s.append(cfg[k1])
print(f"{'dataset':<10} {'label':<12} {str(k2):<8} | " + " ".join(f"{k1}={v:<7g}" for v in k1s))
for (ds, label, v2), r in rows.items():
    print(f"{ds:<10} {label:<12} {str(v2):<8} | " + " ".join(f"{r.get(v, ''):<{len(k1)+8}}" for v in k1s))
