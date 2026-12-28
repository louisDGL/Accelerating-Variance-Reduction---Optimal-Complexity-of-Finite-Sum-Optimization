"""Passes to 1e-6 and 1e-3 when the conditioning of a made-up problem grows (harness/made.py): Ramp and the usual methods. Development figures, no fresh data."""
import json, statistics as st, sys, time
sys.path.insert(0, "harness")
import engine
CONDS, B = (1e2, 1e3, 1e4, 1e5, 1e6, 1e7), 3000.0
out, t0 = {}, time.time()
for n, d, K in ((1000, 20, 3), (3000, 20, 3), (1000, 20, 10), (1000, 100, 3)):
    tasks = [f"made:n={n},d={d},K={K},cond={c:g},seed={s}" for c in CONDS for s in (0, 1, 2)]
    for m in ("ramp", "lbfgs", "lkatyusha", "saga"):
        if m == "saga" and (n, d, K) != (1000, 20, 3): continue
        use = [t for t in tasks if not (m in ("saga", "lkatyusha") and float(t.split("cond=")[1].split(",")[0]) > 1e6)]
        r = engine.evaluate(engine.find(m), use, (0, 1), budget=B, limit=100.0, pace=False)
        row = {}
        for g in (1e-3, 1e-6):
            row[g] = [[round(st.median(engine.cost(x, g, budget=B) for x in r[t]["runs"]), 3) for t in use if f"cond={c:g}," in t] for c in CONDS]
        out[f"{n},{d},{K},{m}"] = row
        bad = {x.get("error") for v in r.values() for x in v["runs"] if x["status"] == "error"}
        print(n, d, K, m, "1e-6:", [st.median(v) if v else None for v in row[1e-6]], "1e-3:", [st.median(v) if v else None for v in row[1e-3]], bad or "", f"{time.time()-t0:.0f} s", flush=True)
json.dump({k: {str(g): v for g, v in r.items()} for k, r in out.items()}, open(sys.argv[1], "w"))
