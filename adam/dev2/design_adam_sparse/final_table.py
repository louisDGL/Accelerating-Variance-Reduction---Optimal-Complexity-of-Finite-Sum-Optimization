"""Table of the note: the final method against the best published method, dataset by dataset.
Usage (from the root of the development copy): python3 work/final_table.py [method] [lam]
Reads the method's ten-seed cells from this copy and the targets from the stored results of the repository (the
same reading as adam/tools/dev_score.py: first checkpoint at or below 1e-6, passes + matrix passes, median of ten
seeds with a failure counted as infinite). Adds: the number of seeds strictly below the target, the seeds that
leave the target after reaching it (a later checkpoint ten times above it), and the loop seconds (tuning pool,
indicative) of both sides."""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "adam" / "tools"))
import dev_score as DS  # noqa: E402

method = sys.argv[1] if len(sys.argv) > 1 else "adam_visit"
lam = sys.argv[2] if len(sys.argv) > 2 else "main"
repo = DS.repo_root()
sys.path.insert(0, str(repo / "adam" / "bench"))
import headline as H  # noqa: E402

tree = H.Tree(repo / "adam" / "results" / "bench", "scaled", lam, 128)
pub = tree.beat_methods(("published",), None)
datasets = DS.HELD_OUT + (["mnist"] if lam == "main" else [])
print(f"method {method}, lam {lam}; development results (A4.2); printed by work/final_table.py")
print("| dataset | target (best published) | its loop s | method: median [min, max] | reach | seeds below target | leave "
      "after | loop s | passes to 1e-9 (reach) | default track | selected (lr, eps_rel) |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
wins = 0
for ds in datasets:
    bv, bm = math.inf, None
    for m in pub:
        c = tree.cell(ds, m)
        if c["status"] != "ok" or c["tuned"] is None or c["tuned"][H.HEAD] is None:
            continue
        h = c["tuned"][H.HEAD]
        if h["reach"] and h["med"] < bv:
            bv, bm = h["med"], m
    tsec = "-"
    if bm:
        d = json.loads((repo / "adam" / "results" / "bench" / "scaled" / lam / ds / f"{bm}.json").read_text())
        hits = DS.to_target(d["tuned"]["runs"], 1e-6)
        ok = sorted(h[2] for h in hits if h is not None)
        tsec = f"{ok[len(ok) // 2]:.3g}" if ok else "-"
    f = ROOT / "adam" / "results" / "bench" / "scaled" / lam / ds / f"{method}.json"
    lacking = sum(tree.cell(ds, x)["status"] not in ("ok", "na") for x in pub)
    tgt = f"{bv:.4g} ({bm})" if bm else "none reaches"
    if lacking:
        tgt = "incomplete"
    if not f.exists():
        print(f"| {ds} | {tgt} | {tsec} | not run | | | | | | | |")
        continue
    d = json.loads(f.read_text())
    runs = d["tuned"]["runs"]
    hits = DS.to_target(runs, 1e-6)
    st = DS.stat(hits)
    below = sum(h is not None and h[0] + h[1] < bv for h in hits) if bm else sum(h is not None for h in hits)
    leave = 0
    for r, h in zip(runs, hits):
        if h is None:
            continue
        after = [p[2] for p in r["points"] if p[0] > h[0] and isinstance(p[2], (int, float))]
        leave += bool(after and max(after) > 1e-5)
    s9 = DS.stat(DS.to_target(runs, 1e-9))
    df = d.get("default")
    sd = DS.stat(DS.to_target(df["runs"], 1e-6)) if df else None
    better = st["reach"] and not lacking and (st["v"] < bv)
    wins += bool(better)
    fig = f"{st['v']:.4g} [{st['lo']:.4g}, {st['hi']:.4g}]" if st["reach"] else "not reached"
    sel = d["tuned"]["selected"]
    print(f"| {ds} | {tgt} | {tsec} | {'**' if better else ''}{fig}{'**' if better else ''} | {st['k']}/10 | {below}/10 | "
          f"{leave} | {DS.g(st['sec'])} | {(DS.g(s9['v']) if s9['reach'] else 'not reached')} ({s9['k']}/10) | "
          f"{(DS.g(sd['v']) if sd['reach'] else 'not reached') + ' (%d/10)' % sd['k'] if sd else 'none'} | "
          f"({sel.get('lr', float('nan')):.3g}, {sel.get('eps_rel', sel.get('q', float('nan'))):.3g}) |")
print(f"better than the best published method on {wins} of {len(datasets)} datasets")
