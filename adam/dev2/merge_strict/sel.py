"""Print, for result cells given as files, the selected configuration, the tuning score per configuration (optional)
and the per-seed passes + matrix passes to 1e-6. Reads files only."""
import json, sys, statistics
full = "--tuning" in sys.argv
for f in [a for a in sys.argv[1:] if not a.startswith("--")]:
    try:
        j = json.load(open(f))
    except Exception as e:
        print(f, "unreadable", e); continue
    t = j.get("tuned") or {}
    sel = t.get("selected") or {}
    out = []
    secs = []
    for r in t.get("runs") or []:
        v = None
        for c in r["points"]:
            if c[2] <= 1e-6:
                v = round(c[0] + c[3], 2); secs.append(c[1]); break
        out.append(v)
    ok = [v for v in out if v is not None]
    med = statistics.median(sorted(ok) + [float("inf")] * (len(out) - len(ok))) if out else None
    print(f.split("/")[-2], f.split("/")[-1][:-5], "sel", {k: float("%.4g" % v) for k, v in sel.items()},
          "edge", t.get("selected_at_edge_of_tried_values"), "med", med, "secs", (round(statistics.median(secs), 2) if secs else None), "seeds", out)
    if full:
        for c in t.get("tuning") or []:
            print("    ", c["stage"], {k: float("%.4g" % v) for k, v in c["cfg"].items()}, c["score"])
