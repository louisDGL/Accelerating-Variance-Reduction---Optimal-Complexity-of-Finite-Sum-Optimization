#!/usr/bin/env python3
"""Development helper: the ablation ladder as a markdown table. Stored cells (repository) for `adam` and
`table_adam`, cells of the private copy for the other files; passes + matrix passes to 1e-6, median of the ten
reporting seeds when at least 6 reach ("f k/10" otherwise), and the number of datasets where the value is strictly
below the median passes of the best published method (the count of dev_score.py).
python3 work/ladder.py"""
import importlib.util, math, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("dev_score", os.path.join(ROOT, "adam", "tools", "dev_score.py"))
DS = importlib.util.module_from_spec(spec); spec.loader.exec_module(DS)
repo = DS.repo_root()
sys.path.insert(0, str(repo / "adam" / "bench"))
import headline as H  # noqa
tree = H.Tree(repo / "adam" / "results" / "bench", "scaled", "main", 128)
pub = tree.beat_methods(("published",), None)
datasets = [d for d in DS.HELD_OUT + ["mnist"] if d != "news20"]
priv = DS.ROOT
RUNGS = [("adam", repo), ("tadL1", priv), ("tadL2", priv), ("table_adam", repo), ("tad_strat", priv),
         ("tad_geo", priv), ("tad_gate", priv), ("tad_floor", priv)]


def cell(root, ds, m):
    DS.ROOT = root
    c, why = DS.read_method(ds, "main", m)
    DS.ROOT = priv
    return None if c is None or c["tuned"] is None else c["tuned"]["1e-6"]


def target(ds):
    bv = math.inf
    for m in pub:
        c = tree.cell(ds, m)
        if c["status"] == "ok" and c["tuned"] is not None and c["tuned"][H.HEAD] is not None:
            h = c["tuned"][H.HEAD]
            if h["reach"] and h["med"] < bv:
                bv = h["med"]
    return bv


wins = {m: 0 for m, _ in RUNGS}
ran = {m: 0 for m, _ in RUNGS}
print("| dataset (target) | " + " | ".join(f"`{m}`" for m, _ in RUNGS) + " |")
print("|---|" + "---|" * len(RUNGS))
for ds in datasets:
    t = target(ds)
    row = [f"{ds} ({DS.g(t) if math.isfinite(t) else 'none'})"]
    for m, root in RUNGS:
        r = cell(root, ds, m)
        if r is None:
            row.append("not run")
            continue
        ran[m] += 1
        if not r["reach"]:
            row.append(f"f {r['k']}/10")
            continue
        better = r["v"] < t
        wins[m] += better
        row.append(f"{'**' if better else ''}{DS.g(r['v'])}{'**' if better else ''}" + ("" if r["k"] == 10 else f" ({r['k']}/10)"))
    print("| " + " | ".join(row) + " |")
print("| strictly below the target (datasets run) | " + " | ".join(f"{wins[m]} ({ran[m]})" for m, _ in RUNGS) + " |")
