"""Compact matrix of stored figures (diagnostic): per dataset and method, median passes to 1e-3/1e-6/1e-9 over the
ten reporting seeds (failure = inf; reached with >= 6 of 10), with '+m' the matrix passes added (dev_score's rule).
Reads the repository tree (argv[1]) or the private copy for newton_exact."""
import json, math, sys
from pathlib import Path
sys.path.insert(0, "adam/tools")
import dev_score as S
REPO = Path(sys.argv[1]); COPY = Path(".")
methods = sys.argv[2].split(",")
datasets = ["mushrooms", "phishing", "codrna", "shuttle", "ijcnn1", "protein", "w8a", "seismic", "connect4",
            "sensorless", "rcv1", "realsim", "mnist"]
def cell(ds, m):
    for root in (REPO, COPY):
        f = root / "adam/results/bench/scaled/main" / ds / f"{m}.json"
        if f.exists():
            d = json.loads(f.read_text())
            runs = d["tuned"]["runs"]
            if sorted(r["seed"] for r in runs) != list(range(10, 20)):
                return None
            return {t: S.stat(S.to_target(runs, t)) for t in (1e-3, 1e-6, 1e-9)}
    return None
def fmt(st, add):
    if st is None: return "-"
    if not st["reach"]: return f"x{st['k']}"
    if add:
        return S.g(st["v"])
    # passes only: median over seeds of passes (failure inf)
    return S.g(st["v"] - 0) if st["matrix"] == 0 else f"{S.g(st['passes'])}+{S.g(st['matrix'])}m"
print("dataset    " + " ".join(f"{m[:14]:>15}" for m in methods))
for t in (1e-3, 1e-6, 1e-9):
    print(f"--- target {t:g} (median passes; 'a+bm' = passes a with b matrix passes; xk = k/10 seeds reach)")
    for ds in datasets:
        row = []
        for m in methods:
            c = cell(ds, m)
            row.append(fmt(c[t] if c else None, False))
        print(f"{ds:10s} " + " ".join(f"{r:>15}" for r in row))
