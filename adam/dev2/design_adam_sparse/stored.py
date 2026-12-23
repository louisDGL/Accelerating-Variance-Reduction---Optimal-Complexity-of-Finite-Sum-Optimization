"""Stored cells of the repository for some methods (first rungs of the ladder): ten-seed median of passes + matrix
passes to 1e-6, read as adam/tools/dev_score.py reads them.
Usage (from the root of the development copy): python3 work/stored.py adam,table_adam,adamsaga [lam]"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "adam" / "tools"))
import dev_score as DS  # noqa: E402

methods = sys.argv[1].split(",")
lam = sys.argv[2] if len(sys.argv) > 2 else "main"
base = DS.repo_root() / "adam" / "results" / "bench" / "scaled" / lam
dss = "mushrooms phishing codrna shuttle ijcnn1 protein w8a seismic connect4 sensorless rcv1 realsim news20 mnist".split()
print("| dataset | " + " | ".join(methods) + " |")
print("|---|" + "---|" * len(methods))
for ds in dss:
    row = []
    for m in methods:
        f = base / ds / f"{m}.json"
        if not f.exists():
            row.append("no cell")
            continue
        d = json.loads(f.read_text())
        if not d.get("tuned") or not d["tuned"].get("runs"):
            row.append("no runs")
            continue
        st = DS.stat(DS.to_target(d["tuned"]["runs"], 1e-6))
        row.append((f"{st['v']:.4g}" if st["reach"] else "not reached") + f" ({st['k']}/10; {DS.g(st['sec'])} s)")
    print(f"| {ds} | " + " | ".join(row) + " |")
