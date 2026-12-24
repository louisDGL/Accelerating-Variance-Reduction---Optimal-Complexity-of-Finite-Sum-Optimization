"""python3 work/tab2.py [-k c6] LOG...: rows = arms, columns = datasets; cell = median [worst] (failures/runs) of the cost."""
import sys, json, statistics as st
a = sys.argv[1:]; key = "c6"; full = False
if a[0] == "-k": key = a[1]; a = a[2:]
if a[0] == "-f": full = True; a = a[1:]
D = {}; ds = []; arms = []
for f in a:
    for line in open(f):
        if line.startswith("{"):
            r = json.loads(line)
            if r["ds"] not in ds: ds.append(r["ds"])
            if r["arm"] not in arms: arms.append(r["arm"])
            D.setdefault((r["arm"], r["ds"]), {})[r["seed"]] = r
print(f"{'cost at ' + key:<20}" + "".join(f"{x.replace('px_', 'p_')[:14]:>19}" for x in ds))
for m in arms:
    row = ""
    for x in ds:
        R = D.get((m, x), {}); v = [r[key] if r[key] is not None else float("inf") for r in R.values()]
        if not v: row += f"{'':>19}"; continue
        k = sum(z == float("inf") for z in v); fin = [z for z in v if z < 1e9]; md = st.median(v)
        row += f"{(f'{md:.2f}' if md < 1e9 else '-') + (f' [{max(fin):.1f}]' if fin else '') + (f' {k}/{len(v)}x' if k else ''):>19}"
    print(f"{m[:20]:<20}" + row)
if full:
    for (m, x), R in D.items(): print(x, m, " ".join(str(R[s][key]) for s in sorted(R)), "| err" if any("error" in r for r in R.values()) else "", next((r["error"][-300:] for r in R.values() if "error" in r), ""))
