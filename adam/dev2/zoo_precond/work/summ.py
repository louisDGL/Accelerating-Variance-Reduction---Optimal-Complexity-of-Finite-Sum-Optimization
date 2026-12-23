"""Summary of a pilot jsonl: per (variant, dataset) the best lr by passes to 1e-6 (or by final gap)."""
import json
import sys
from collections import defaultdict

rows = [json.loads(l) for l in open(sys.argv[1])]
by = defaultdict(list)
for r in rows:
    by[(r["name"], r["ds"])].append(r)
dss = sorted({r["ds"] for r in rows})
names = sorted({r["name"] for r in rows})
full = len(sys.argv) > 2
for nm in names:
    line = [f"{nm:18s}"]
    for ds in dss:
        rs = by.get((nm, nm and ds), [])
        if not rs:
            line.append(f"{ds}: -")
            continue

        def key(r):
            fg = r["final_gap"] if isinstance(r["final_gap"], float) else 1e9
            return (r["p6"] if r["p6"] is not None else 1e6, fg)
        b = min(rs, key=key)
        lr = b["cfg"]["lr"]
        if b["p6"] is not None:
            line.append(f"{ds}: p6={b['p6']:.1f} p3={b['p3']} lr={lr:.3g} ({b['sec']}s)")
        else:
            fg = b["final_gap"]
            line.append(f"{ds}: gap={fg if isinstance(fg, str) else format(fg, '.1e')} p3={b['p3']} lr={lr:.3g} "
                        f"@{b['passes']:.0f}p")
        if full:
            for r in sorted(rs, key=lambda r: r["cfg"]["lr"]):
                fg = r["final_gap"]
                print(f"   {nm} {ds} lr={r['cfg']['lr']:.3g} p6={r['p6']} p3={r['p3']} gap="
                      f"{fg if isinstance(fg, str) else format(fg, '.1e')} passes={r['passes']} clip={r.get('clip')}")
    print(" | ".join(line))
