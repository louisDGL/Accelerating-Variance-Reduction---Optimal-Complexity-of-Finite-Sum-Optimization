"""Summary of an explore.py log: per dataset, the best runs (seed columns kept). Usage: python3 work/summ.py LOG [N]"""
import collections
import re
import sys
rows = collections.defaultdict(list)
for l in open(sys.argv[1]):
    m = re.match(r'(\S+)\s+(\S+)\s+(.*?) \| (.*)$', l)
    if not m:
        continue
    ds, meth, cfg, rest = m.groups()
    cells = []
    for part in rest.split(" | "):
        q = re.match(r's(\d+): 1e-3\s+(\S+) 1e-6\s+(\S+) fin (\S+)@(\d+) (\S+)s\s*(DIV)?', part)
        cells.append(q.groups() if q else None)
    rows[ds].append((meth, cfg, cells))
N = int(sys.argv[2]) if len(sys.argv) > 2 else 4


def key(r):
    c = [x for x in r[2] if x]
    p6 = [float(x[2].split("+")[0]) if x[2] != "-" else 1e9 for x in c]
    fin = [float(x[3]) if not x[6] else 1e9 for x in c]
    return (sum(p6) / max(1, len(p6)), max(fin) if fin else 1e9)


for ds, r in rows.items():
    nd = sum(1 for x in r if any(c and c[6] for c in x[2]))
    print(f"{ds}: {len(r)} configurations, {nd} with a diverged seed")
    for meth, cfg, cells in sorted(r, key=key)[:N]:
        txt = "; ".join(f"s{c[0]} 1e-3 {c[1]} 1e-6 {c[2]} fin {c[3]}@{c[4]} {c[5]}s{' DIV' if c[6] else ''}" for c in cells if c)
        print(f"   {meth} {cfg} | {txt}")
