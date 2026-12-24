"""Reads the sweeps: per dataset, method and variant, the best setting on the two tuning seeds (both seeds must reach)."""
import json, sys, collections, math
D = collections.defaultdict(lambda: collections.defaultdict(list))
for f in sys.argv[1:]:
    for l in open(f):
        r = json.loads(l); D[(r['m'], r['ds'], r['v'])][json.dumps(r['cfg'])].append(r)
def best(cs, k):
    b = (math.inf, None)
    for c, rs in cs.items():
        if len(rs) < 2: continue
        v = max((math.inf if q[k] is None else q[k]) for q in rs) if k != 'gap' else max(q['gap'] for q in rs)
        if v < b[0]: b = (v, c)
    return b
for (m, ds, v), cs in sorted(D.items()):
    b = {k: best(cs, k) for k in ('t3', 't6', 't9', 'gap')}
    print(f"{m:14s}{ds:11s}{v:9s} n {len(cs):2d}  1e-3 {b['t3'][0]:6.2f}  1e-6 {b['t6'][0]:6.2f}  1e-9 {b['t9'][0]:6.2f}  gap {b['gap'][0]:.1e}  {b['t6'][1] or b['gap'][1]}")
