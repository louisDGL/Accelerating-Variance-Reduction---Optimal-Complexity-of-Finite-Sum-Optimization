#!/usr/bin/env python3
"""Stored benchmark cells of a list of methods, read only: passes + matrix passes to 1e-6 (median of ten seeds), tuned and
default, the selected value, whether it is at the edge of what was tried, and the two halves of the cost.
  python3 stored.py ROOT[,ROOT2] METHOD,METHOD.. [main|ill] [1e-06|1e-09]     ROOT = a tree that holds adam/results/bench"""
import json, sys
from pathlib import Path
import statistics as st

roots = [Path(r) for r in sys.argv[1].split(",")]
lam = sys.argv[3] if len(sys.argv) > 3 else "main"
tg = float(sys.argv[4]) if len(sys.argv) > 4 else 1e-6


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("inf")


def fig(track):
    P, M = [], []
    for r in track.get("runs", []):
        hit = next((p for p in r["points"] if num(p[2]) <= tg), None)
        P.append(hit[0] if hit else float("inf")); M.append(hit[3] if hit else float("inf"))
    k = sum(p < float("inf") for p in P)
    if not P or k < 6:
        return f"fail {k}/{len(P)}"
    s = st.median(p + m for p, m in zip(P, M))
    return f"{s:.4g} = {st.median(P):.4g} + {st.median(M):.3g}" + ("" if k == len(P) else f" ({k}/{len(P)})")


for m in sys.argv[2].split(","):
    print("##", m, lam, tg)
    seen = set()
    for root in roots:
        for f in sorted((root / "adam/results/bench/scaled" / lam).glob(f"*/{m}.json")):
            j = json.load(open(f))
            if j["dataset"] in seen:
                continue
            seen.add(j["dataset"])
            t, de = j.get("tuned") or {}, j.get("default") or {}
            sel = {k: float(f"{num(v):.3g}") for k, v in (t.get("selected") or {}).items()}
            extra = {k: v for k, v in t.items() if "edge" in k or "ext" in k}
            dc = {k: float(f"{num(v):.3g}") for k, v in (de.get("cfg") or {}).items()} if isinstance(de.get("cfg"), dict) else de.get("cfg")
            print(f"{j['dataset']:12s} n={j['n']:<7d} d={j['d']:<6d} K={j['K']:<3d} tuned {fig(t):34s} {sel}  default {fig(de):30s} {dc}  {extra}")
