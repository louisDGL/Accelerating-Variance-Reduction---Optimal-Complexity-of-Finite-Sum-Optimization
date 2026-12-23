#!/usr/bin/env python3
"""Development helper: for each dataset, the cell of the best published method (the target of dev_score.py), read
from the stored results of the repository, with its loop seconds to 1e-6 (median over the seeds that reach), next to
the cells of the methods named (read from the private copy). Also prints stored cells of any repository method.
python3 work/secs.py --mine tad_floor,tad_gate [--stored adam,table_adam]"""
import argparse, importlib.util, math, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("dev_score", os.path.join(ROOT, "adam", "tools", "dev_score.py"))
DS = importlib.util.module_from_spec(spec); spec.loader.exec_module(DS)
ap = argparse.ArgumentParser(); ap.add_argument("--mine", default=""); ap.add_argument("--stored", default="")
a = ap.parse_args()
repo = DS.repo_root()
sys.path.insert(0, str(repo / "adam" / "bench"))
import headline as H  # noqa
tree = H.Tree(repo / "adam" / "results" / "bench", "scaled", "main", 128)
pub = tree.beat_methods(("published",), None)
datasets = [d for d in DS.HELD_OUT + ["mnist"] if d != "news20"]
priv = DS.ROOT


def cell(root, ds, m):
    DS.ROOT = root
    c, why = DS.read_method(ds, "main", m)
    DS.ROOT = priv
    if c is None or c["tuned"] is None:
        return None
    return c["tuned"]["1e-6"]


def show(r):
    if r is None:
        return "not run"
    if not r["reach"]:
        return f"fails {r['k']}/10"
    return f"{DS.g(r['v'])} ({r['k']}/10, loop s {DS.g(r['sec'])})"


for ds in datasets:
    bv, bm = math.inf, None
    for m in pub:
        c = tree.cell(ds, m)
        if c["status"] == "ok" and c["tuned"] is not None and c["tuned"][H.HEAD] is not None:
            h = c["tuned"][H.HEAD]
            if h["reach"] and h["med"] < bv:
                bv, bm = h["med"], m
    line = [f"{ds:<11} target {bm}: {show(cell(repo, ds, bm)) if bm else 'none reaches'}"]
    for m in [x for x in a.stored.split(",") if x]:
        line.append(f"{m}: {show(cell(repo, ds, m))}")
    for m in [x for x in a.mine.split(",") if x]:
        line.append(f"{m}: {show(cell(priv, ds, m))}")
    print(" | ".join(line))
