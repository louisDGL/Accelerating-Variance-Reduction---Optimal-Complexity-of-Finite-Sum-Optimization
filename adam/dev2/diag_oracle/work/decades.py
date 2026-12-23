"""Passes (plus matrix passes) to 1e-3, 1e-6 and 1e-9 of oracle cells: median over the ten reporting seeds (failures
infinite; '-' if fewer than 6 of 10 reach), and the selected configuration. Same rule as work/orc_table.py.
Usage (root of the private copy): python3 work/decades.py m1,m2 ds1,ds2"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.join("adam", "tools"))
import dev_score as ds_  # noqa: E402


def cell(dset, m, target=1e-6):
    f = os.path.join("adam", "results", "bench", "scaled", "main", dset, m + ".json")
    if not os.path.exists(f):
        return None
    d = json.load(open(f))
    runs = d["tuned"]["runs"]
    if len(runs) < 10:
        return None
    hits = ds_.to_target(runs, target)
    tot = sorted([h[0] + h[1] for h in hits if h is not None] + [math.inf] * sum(h is None for h in hits))
    k = sum(h is not None for h in hits)
    return ((tot[4] + tot[5]) / 2 if k >= 6 else math.inf), k, d["tuned"]["selected"]


for dset in sys.argv[2].split(","):
    for m in sys.argv[1].split(","):
        out = []
        for tgt in (1e-3, 1e-6, 1e-9):
            c = cell(dset, m, tgt)
            out.append("n/a" if c is None else ("-" if c[0] == math.inf else f"{c[0]:.1f}"))
        c = cell(dset, m)
        sel = "" if c is None else {k: (float(f"{v:.3g}") if isinstance(v, float) else v) for k, v in c[2].items()}
        print(f"{dset:10s} {m:22s} {' / '.join(out):22s} {sel}")
