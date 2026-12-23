#!/usr/bin/env python3
"""Registered tuning at another batch size (cells <method>__b<b>.json of this private copy, written by
`drive.py submit --b <b>`: tuning on seeds 0 and 1 at that b, ten reporting seeds 10 to 19), candidates against a
subset of the published methods (the list of work/b_methods.txt). Reads files only.
Figure: candidates and added baselines passes + matrix passes, roster methods passes alone; median over ten seeds;
reaches with at least 6 seeds. Usage: python3 work/atk_btune.py"""
import json, math, sys
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]
RES = HERE / "adam" / "results" / "bench" / "scaled" / "main"
CANDS = ["adam_curv_psi", "cc_curv_edge", "tad_floor", "table_adam_fisher", "adam_visit"]
ADDED = {"bp_ssn_bns_c20", "bp_ssn_bns", "bp_ssn_uniform", "newton_exact"}
DATASETS = ["mushrooms", "phishing", "codrna", "shuttle", "ijcnn1", "protein", "w8a", "seismic", "connect4",
            "sensorless", "rcv1", "realsim", "mnist"]
INF = float("inf")


def stat(f, summed, target=1e-6):
    d = json.loads(f.read_text())
    runs = d["tuned"]["runs"]
    v = []
    for r in runs:
        h = None
        for p in r["points"]:
            if p[0] > 100 + 1e-9:
                break
            if isinstance(p[2], (int, float)) and p[2] <= target:
                h = p[0] + ((p[3] or 0.0) if summed else 0.0)
                break
        v.append(INF if h is None else h)
    n, k = len(v), sum(math.isfinite(x) for x in v)
    v.sort()
    m = (v[n // 2 - 1] + v[n // 2]) / 2 if n % 2 == 0 else v[n // 2]
    edge = any((d["tuned"].get("selected_at_edge_of_tried_values") or {}).values())
    return {"k": k, "n": n, "reach": k >= 6 and n == 10, "v": m, "cfg": d["tuned"].get("selected"), "edge": edge}


wins = {}
for b in (512, 32):
    for ds in DATASETS:
        cells = {}
        for f in sorted((RES / ds).glob(f"*__b{b}.json")) if (RES / ds).exists() else []:
            m = f.name[: -len(f"__b{b}.json")]
            cells[m] = stat(f, m in CANDS or m in ADDED)
        if not cells:
            continue
        pub = {m: c for m, c in cells.items() if m not in CANDS and c["reach"]}
        t = min((c["v"] for c in pub.values()), default=INF)
        h = min(pub, key=lambda m: pub[m]["v"]) if pub else None
        print(f"b = {b} {ds}: published " + "; ".join(
            f"{m} {c['v']:.4g} {c['k']}/10" if c["reach"] else f"{m} fail {c['k']}/10"
            for m, c in cells.items() if m not in CANDS) + f" -> target {t:.4g} ({h})")
        for m in CANDS:
            c = cells.get(m)
            if c is None:
                print(f"     {m:<18} no cell")
                continue
            w = c["reach"] and (h is None or c["v"] < t)
            wins.setdefault((b, m), []).append((ds, w))
            print(f"     {m:<18} {('%.4g' % c['v']) if c['reach'] else 'fail'} {c['k']}/10 better: {'YES' if w else 'no'} "
                  f"{c['cfg']}{' EDGE' if c['edge'] else ''}")
print()
for (b, m), v in sorted(wins.items()):
    print(f"b = {b} {m}: better on {sum(w for _, w in v)} of {len(v)} ({', '.join(d for d, w in v if w)})")
