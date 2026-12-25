#!/usr/bin/env python3
"""Summary by shape of the method (D <= 1024: matrix; above: wide) and by value of lam.  python3 work/stress_summary.py [B]"""
import sys
import numpy as np
import stress_table as T
b = int(sys.argv[1]) if len(sys.argv) > 1 else 128
C = T.cells(b)
for c in C: c.D = (c.K - 1) * c.d
for name, sel in (("matrix shape, first set", lambda c: c.D <= 1024 and c.c[0][:2] == "st"), ("matrix shape, harsh set", lambda c: c.D <= 1024 and c.c[0][:2] == "sx"), ("matrix shape, both", lambda c: c.D <= 1024),
                  ("wide shape, first set", lambda c: c.D > 1024 and c.c[0][:2] == "st"), ("wide shape, harsh set", lambda c: c.D > 1024 and c.c[0][:2] == "sx"), ("wide shape, both", lambda c: c.D > 1024)):

    P = [c for c in C if sel(c)]
    if not P: continue
    print(f"\n{name}: {len(P)} cells")
    for k in ("ct1", "ct0.5", "ct2"):
        r = [(sum(x["to"]["1e-6"] is not None for x in c.ct[k]), len(c.ct[k])) for c in P if k in c.ct]
        print(f"  {k}: cells where all seeds reach 1e-6: {sum(a == n for a, n in r)} of {len(r)}; no seed: {sum(a == 0 for a, n in r)}; seeds {sum(a for a, n in r)} of {sum(n for a, n in r)}")
    for t in ("1e-3", "1e-6"):
        for w in ("count", "grads", "arith", "sec"):
            line = []
            for m in ("adam", "saga", "lbfgs"):
                q = [(c.get("ct1", t, w), c.get(m, t, "sec" if w == "sec" else "grads")) for c in P]; q = [x for x in q if x[0] == x[0] and x[1] == x[1]]
                f = [x for x in q if np.isfinite(x).all()]
                line.append(f"{m}: better {sum(x[0] < x[1] for x in q)}, worse {sum(x[0] > x[1] for x in q)}, both miss {sum(np.isinf(x[0]) and np.isinf(x[1]) for x in q)}, ratio {np.exp(np.mean([np.log(x[1] / x[0]) for x in f])) if f else float('nan'):.2f} ({len(f)})")
            print(f"  {t} {w:5s} " + " | ".join(line))
    def losers(t, w, m): return ", ".join(f"{c.c[0][3:]}-{c.c[1]} {T.s(c.get('ct1', t, w), '%.3g')}/{T.s(c.get(m, t, 'grads'), '%.3g')}" for c in P if c.get("ct1", t, w) > c.get(m, t, "grads"))
    print("  Adam better at 1e-3, counted passes:", losers("1e-3", "count", "adam")); print("  Adam better at 1e-3, gradient passes alone:", losers("1e-3", "grads", "adam"))
    print("  Adam reaches 1e-6:", ", ".join(f"{c.c[0][3:]}-{c.c[1]} {c.seeds('adam', '1e-6')}" for c in P if "adam" in c.first and any(r["to"]["1e-6"] for r in c.first["adam"]["runs1e-6"])))
    print("  not all seeds at 1e-6 (kappa 1):", ", ".join(f"{c.c[0][3:]}-{c.c[1]} {c.seeds('ct1', '1e-6')}" for c in P if any(x["to"]["1e-6"] is None for x in c.ct["ct1"])))
