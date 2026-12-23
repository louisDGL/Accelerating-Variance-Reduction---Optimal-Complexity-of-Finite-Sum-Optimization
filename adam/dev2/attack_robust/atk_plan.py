#!/usr/bin/env python3
"""Attack plan (reads stored result files only): for each dataset, the selected configuration and the ten-seed
figures (seeds 10 to 19) of the candidates (evaluator's tree) and of the published methods (repository cells for the
roster, evaluator's tree for the baselines added in the round). Writes work/plan.json and prints a table.
Figure of a candidate or of an added baseline: passes + matrix passes; of a roster method: passes alone (A4.3)."""
import json, math, os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "adam" / "tools"))
import dev_score as DS
EVAL = HERE.parent / "evaluator" / "adam" / "results" / "bench" / "scaled"
REPO = (HERE / "adam" / "data").resolve().parents[1] / "adam" / "results" / "bench" / "scaled"
DATASETS = ["mushrooms", "phishing", "codrna", "shuttle", "ijcnn1", "protein", "w8a", "seismic", "connect4",
            "sensorless", "rcv1", "realsim", "mnist"]
CANDS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["adam_curv_psi", "cc_curv_edge", "tad_floor",
                                                          "table_adam_fisher", "adam_visit"]
LAM = "main"

def cell(root, ds, f):
    try:
        d = json.loads(f.read_text())
    except (OSError, ValueError):
        return None
    if d.get("b", 128) != 128 or d.get("override") or not d.get("tuned"):
        return None
    out = {"method": d["method"], "role": d.get("role"), "cfg": d["tuned"].get("selected"),
           "edge": any((d["tuned"].get("selected_at_edge_of_tried_values") or {}).values()),
           "nseeds": len(d["tuned"].get("runs", [])), "nconf": d["tuned"].get("configurations"),
           "ext": d["tuned"].get("extension_configurations")}
    for key, t in (("6", 1e-6), ("9", 1e-9), ("3", 1e-3)):
        hits = DS.to_target(d["tuned"]["runs"], t)
        n = len(hits)
        k = sum(h is not None for h in hits)
        tot = sorted([h[0] + h[1] for h in hits if h is not None] + [DS.INF] * (n - k))
        pas = sorted([h[0] for h in hits if h is not None] + [DS.INF] * (n - k))
        sec = sorted([h[2] for h in hits if h is not None] + [DS.INF] * (n - k))
        med = lambda v: (v[n // 2 - 1] + v[n // 2]) / 2 if n % 2 == 0 else v[n // 2]
        fin = lambda x: x if math.isfinite(x) else None
        out["k" + key], out["n"] = k, n
        out["sum" + key], out["pas" + key], out["sec" + key] = fin(med(tot)), fin(med(pas)), fin(med(sec))
    # settling: first checkpoint from which every later recorded gap (within 100 passes) stays at or below 1e-6
    hits = [settle(r["points"], 1e-6) for r in d["tuned"]["runs"]]
    n = len(hits); k = sum(h is not None for h in hits)
    tot = sorted([h[0] + h[1] for h in hits if h is not None] + [DS.INF] * (n - k))
    pas = sorted([h[0] for h in hits if h is not None] + [DS.INF] * (n - k))
    m_ = lambda v: (v[n // 2 - 1] + v[n // 2]) / 2 if n % 2 == 0 else v[n // 2]
    out["kset"] = k
    out["sumset"] = m_(tot) if math.isfinite(m_(tot)) else None
    out["passet"] = m_(pas) if math.isfinite(m_(pas)) else None
    if d.get("default") and d["default"].get("runs"):
        hits = DS.to_target(d["default"]["runs"], 1e-6)
        n = len(hits); k = sum(h is not None for h in hits)
        tot = sorted([h[0] + h[1] for h in hits if h is not None] + [DS.INF] * (n - k))
        m = (tot[n // 2 - 1] + tot[n // 2]) / 2 if n % 2 == 0 else tot[n // 2]
        out["dflt_k"], out["dflt_sum"] = k, (m if math.isfinite(m) else None)
        out["dflt_cfg"] = d["default"].get("cfg")
    return out

def settle(points, target):
    last_bad = -1
    pts = [p for p in points if p[0] <= 100 + 1e-9]
    for i, p in enumerate(pts):
        if not (isinstance(p[2], (int, float)) and p[2] <= target):
            last_bad = i
    if last_bad + 1 >= len(pts):
        return None
    p = pts[last_bad + 1]
    return (float(p[0]), float(p[3] or 0.0), float(p[1]))


plan = {}
for ds in DATASETS:
    P = {"cands": {}, "pub": {}}
    for m in CANDS:
        c = cell(EVAL, ds, EVAL / LAM / ds / f"{m}.json")
        if c:
            P["cands"][m] = c
    for root, added in ((REPO, False), (EVAL, True)):
        for f in sorted((root / LAM / ds).glob("*.json")):
            if "__b" in f.name or f.name.startswith("_"):
                continue
            c = cell(root, ds, f)
            if not c or c["role"] != "published" or c["method"] in CANDS:
                continue
            if added and (REPO / LAM / ds / f.name).exists():
                continue
            c["added"] = added
            c["fig6"] = c["sum6"] if added else c["pas6"]     # A4.3 / A5.3
            c["fig9"] = c["sum9"] if added else c["pas9"]
            c["figset"] = c["sumset"] if added else c["passet"]
            c["reachset"] = c["kset"] >= 0.6 * c["n"]
            c["reach6"] = c["k6"] >= 0.6 * c["n"]
            c["reach9"] = c["k9"] >= 0.6 * c["n"]
            P["pub"][c["method"]] = c
    plan[ds] = P
(HERE / "work" / "plan.json").write_text(json.dumps(plan, indent=1))
for ds in DATASETS:
    P = plan[ds]
    pubs = sorted((c for c in P["pub"].values() if c["reach6"] and c["fig6"] is not None), key=lambda c: c["fig6"])
    print(f"\n{ds}: published reaching 1e-6: {len(pubs)} of {len(P['pub'])}")
    for c in pubs[:5]:
        print(f"   pub  {c['method']:<18} fig6 {c['fig6']:.4g} (passes {c['pas6']:.4g}, sum {c['sum6']:.4g}) {c['k6']}/{c['n']} | "
              f"1e-9 {c['fig9']} {c['k9']}/{c['n']} | sec6 {c['sec6']} | {'added' if c['added'] else 'roster'} {c['cfg']}")
    for m, c in P["cands"].items():
        print(f"   cand {m:<18} sum6 {c['sum6']} (passes {c['pas6']}) {c['k6']}/{c['n']} | 1e-9 {c['sum9']} {c['k9']}/{c['n']} | "
              f"dflt {c.get('dflt_sum')} {c.get('dflt_k')} | sec6 {c['sec6']} | {c['cfg']}{' EDGE' if c['edge'] else ''}")
