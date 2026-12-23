"""Tuning landscape of a method, dataset by dataset (from the stored cells of this copy).
Usage (from the root of the development copy): python3 work/landscape.py [method] [lam]
Prints: configurations tried, configurations reaching 1e-6 on the two tuning seeds, the selected configuration, its
tuning score, whether it is at the edge of the tried values, and the tuning scores of its grid neighbours."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
method = sys.argv[1] if len(sys.argv) > 1 else "adam_visit"
lam = sys.argv[2] if len(sys.argv) > 2 else "main"
base = ROOT / "adam" / "results" / "bench" / "scaled" / lam
print("| dataset | configurations tried | reaching 1e-6 | selected | tuning score | at the edge | wall s of the cell |")
print("|---|---|---|---|---|---|---|")
for ds in ("mushrooms phishing codrna shuttle ijcnn1 protein w8a seismic connect4 sensorless rcv1 realsim news20 "
           "mnist").split():
    f = base / ds / f"{method}.json"
    if not f.exists():
        print(f"| {ds} | not run | | | | | |")
        continue
    d = json.loads(f.read_text())
    t = d["tuned"]
    sel = t["selected"]
    s = ", ".join(f"{k} {v:.3g}" for k, v in sel.items() if not k.startswith("_"))
    sc = t["selected_score"]
    sc = f"{sc:.4g}" if isinstance(sc, (int, float)) else str(sc)
    print(f"| {ds} | {t['configurations']} | {t['configurations_reaching_target']} | {s} | {sc} | "
          f"{t['selected_at_edge_of_tried_values']} | {d['wall_seconds']} |")
