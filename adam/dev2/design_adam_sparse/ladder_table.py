"""The ablation ladder as one table: ten-seed medians of passes + matrix passes to 1e-6 (dev_score's reading).
Usage (from the root of the development copy): python3 work/ladder_table.py [lam]
The first two rungs (adam, table_adam) are the stored cells of the repository; the others are cells of this copy."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "adam" / "tools"))
import dev_score as DS  # noqa: E402

lam = sys.argv[1] if len(sys.argv) > 1 else "main"
cols = [("adam", "repo"), ("table_adam", "repo"), ("tas_fi", "copy"), ("tas_fr", "copy"), ("tas_fr0", "copy"),
        ("adam_visit", "copy"), ("tas_vfull", "copy")]
dss = "mushrooms phishing codrna shuttle ijcnn1 protein w8a seismic connect4 sensorless rcv1 realsim mnist".split()
print("| dataset | " + " | ".join(m for m, _ in cols) + " |")
print("|---|" + "---|" * len(cols))
for ds in dss:
    row = []
    for m, where in cols:
        base = (DS.repo_root() if where == "repo" else ROOT) / "adam" / "results" / "bench" / "scaled" / lam
        f = base / ds / f"{m}.json"
        if not f.exists():
            row.append("not run")
            continue
        d = json.loads(f.read_text())
        st = DS.stat(DS.to_target(d["tuned"]["runs"], 1e-6))
        s = f"{st['v']:.4g}" if st["reach"] else "-"
        row.append(s + ("" if st["k"] == 10 else f" ({st['k']}/10)"))
    print(f"| {ds} | " + " | ".join(row) + " |")
