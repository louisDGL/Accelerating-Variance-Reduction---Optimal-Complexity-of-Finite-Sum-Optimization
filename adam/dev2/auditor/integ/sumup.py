"""python3 work/sumup.py FILE.jsonl...: per dataset, lam, arm: reaching seeds, median (failure = inf) and worst of the fine and registered figures, failing seeds."""
import json, sys, statistics as st, math
from regfix import fix
D = {}
for f in sys.argv[1:]:
    for l in open(f):
        r = fix(json.loads(l)); D.setdefault((r["ds"], r["lam"], r["arm"]), {})[r["seed"]] = r
fm = lambda v: "   -  " if v is None or v == math.inf else f"{v:6.2f}"
for k in sorted(D):
    R = D[k]; v = lambda c: [R[s].get(c) if R[s].get(c) is not None else math.inf for s in sorted(R)]
    a, g, n9 = v("fine"), v("reg"), v("e9"); bad = [s for s in sorted(R) if R[s].get("reg") is None]; up = [s for s in R if (R[s].get("after") or 0) > 1e-6]
    err = [R[s]["error"][-120:] for s in R if "error" in R[s]]
    print(f"{k[0]:<16}{k[1]:<5}{k[2]:<16} {sum(x < math.inf for x in g):>2}/{len(g):<3} fine med {fm(st.median(a))} max {fm(max(a))} | reg med {fm(st.median(g))} max {fm(max(g))} | 1e-9 med {fm(st.median(n9))} "
          f"| sec {max(R[s].get('sec', 0) for s in R):.0f}" + (f" | FAIL {bad[:8]} end {[float('%.0e' % (R[s].get('end') or 0)) for s in bad[:8]]}" if bad else "") + (f" | leaves 1e-6 after: {sorted(up)}" if up else "") + (" ERR " + err[0] if err else ""))
