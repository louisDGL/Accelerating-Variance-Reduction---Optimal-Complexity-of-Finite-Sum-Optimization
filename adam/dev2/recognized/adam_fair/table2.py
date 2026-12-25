"""Table 2 from the files of timing.py: python3 work/table2.py FILE.json [FILE2.json ...]"""
import json, sys
for fn in sys.argv[1:]:
    j = json.load(open(fn)); print(f"batch {j['b']}, lam {j['lam']}, {j['processor']}, load at start {j['load_at_start'][0]:.2f}, at end {j.get('load_at_end',[float('nan')])[0]:.2f}\n")
    hdr = ["ct 1e-3", "best Adam 1e-3", "SAGA 1e-3", "L-BFGS 1e-3", "ct 1e-6", "best Adam 1e-6", "SAGA 1e-6", "L-BFGS 1e-6"]
    print("| dataset | " + " | ".join(hdr) + " |\n|" + "---|" * 9)
    W = {t: {k: [0, 0] for k in ("adam", "saga", "lbfgs", "all")} for t in ("0.001", "1e-06")}; spread = []
    f = lambda x: "-" if x is None else f"{x:.3g}"
    for d, c in j["cells"].items():
        if "ct_adam10" not in c: continue
        row = [d]; has = any(m.startswith(("adam", "amsgrad")) for m in c)
        for t in ("0.001", "1e-06"):
            g = lambda m: c.get(m, {}).get(t, {}).get("median")
            ad = {m: g(m) for m in c if m.startswith(("adam", "amsgrad")) and g(m) is not None}
            ba = min(ad, key=ad.get) if ad else None
            v = {"ct": g("ct_adam10"), "adam": ad.get(ba), "saga": g("saga"), "lbfgs": g("lbfgs")}
            row += [f(v["ct"]), (f(v["adam"]) if has else "nm") + (f" ({ba.replace('adam_', '')})" if ba else "")] + [f(v["saga"]) if "saga" in c else "nm", f(v["lbfgs"]) if "lbfgs" in c else "nm"]
            inf = float("inf"); n = {k: inf if x is None else x for k, x in v.items()}
            for k in ("adam", "saga", "lbfgs"):
                if (k not in c) if k != "adam" else not has: continue
                W[t][k][0 if n["ct"] < n[k] else 1] += n["ct"] != n[k]
            if has: W[t]["all"][0 if n["ct"] < min(n["adam"], n["saga"], n["lbfgs"]) else 1] += 1
        for m in c.values():
            for t in ("0.001", "1e-06"):
                s = m.get(t, {}).get("seconds")
                if s and None not in s: spread.append(max(s) / min(s))
        print("| " + " | ".join(row) + " |")
    for t in W: print(f"\n{t}: ct faster / slower than: " + ", ".join(f"{dict(adam='best Adam', saga='SAGA', lbfgs='L-BFGS', all='the best of those timed')[k]} {a}/{b}" for k, (a, b) in W[t].items() if a + b))
    print(f"\nlargest max/min over the 3 repetitions: {max(spread):.2f}, median {sorted(spread)[len(spread)//2]:.2f}\n")
