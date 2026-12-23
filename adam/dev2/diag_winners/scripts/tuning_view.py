"""Print the tuning record of stored cells (diagnostic): every configuration, its score, per-seed status and gap."""
import json, sys
from pathlib import Path
REPO = Path(sys.argv[1])
for spec in sys.argv[2:]:
    ds, m = spec.split("/")
    f = REPO / "adam/results/bench/scaled/main" / ds / f"{m}.json"
    d = json.loads(f.read_text())
    t = d["tuned"]
    print(f"== {ds}/{m}: hypers {d['hypers']}; selected {t['selected']} score {t.get('selected_score')} "
          f"edge {t.get('selected_at_edge_of_tried_values')} reach {t.get('configurations_reaching_target')} "
          f"diverged {t.get('configurations_diverged')} of {t.get('configurations')}")
    for c in t.get("tuning", []):
        runs = "; ".join(f"{r['status'][:18]} {r['passes']:.0f}p gap {r['final_gap']}" for r in c["runs"])
        print(f"   {c['stage'][:6]:6s} {json.dumps(c['cfg'])[:60]:60s} score {c['score']}  | {runs}")
    # reporting seeds: final status
    st = [(r["seed"], r["status"][:30], r["passes"], r["points"][-1][2]) for r in t["runs"]]
    print("   reporting:", "; ".join(f"s{a} {b} {c:.0f}p gap {e}" for a, b, c, e in st))
