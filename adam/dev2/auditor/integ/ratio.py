"""python3 work/ratio.py BASEARM FILE...: ratio of each arm to the base arm, same dataset, same seeds, medians of the fine and registered figures; geometric means."""
import json, sys, statistics as st, math
from regfix import fix
D = {}
for f in sys.argv[2:]:
    for l in open(f):
        r = fix(json.loads(l))
        if r["lam"] == "main": D.setdefault(r["ds"], {}).setdefault(r["arm"], {})[r["seed"]] = (r.get("fine") or math.inf, r.get("reg") or math.inf)
base = sys.argv[1]; G = {}
for ds in sorted(D):
    if base not in D[ds]: continue
    for a in D[ds]:
        s = sorted(set(D[ds][a]) & set(D[ds][base])); m = lambda x, j: st.median(D[ds][x][i][j] for i in s)
        if a != base and len(s) >= 5: G.setdefault(a, {})[ds] = (m(a, 0) / m(base, 0), m(a, 1) / m(base, 1), len(s), sum(D[ds][a][i][1] == math.inf for i in s))
for a in G:
    g = lambda j: math.exp(sum(math.log(v[j]) for v in G[a].values()) / len(G[a]))
    print(f"{a:<14} fine x{g(0):.3f} registered x{g(1):.3f} fails {sum(v[3] for v in G[a].values())} | " + "  ".join(f"{d.replace('px_', 'p_')} {v[0]:.2f}" for d, v in G[a].items()))
