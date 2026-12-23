#!/usr/bin/env python3
"""Feedback loop of the second round: one development method against the stored table of the methods to beat.

Run from the root of a private copy of the harness (adam/tools/dev_copy.sh) or of the repository:
  python3 adam/tools/dev_score.py --methods my_method[,other] [--lam main|ill] [--targets-root DIR]

For each dataset of the stage (lam main: the 13 held-out datasets and mnist; lam ill: the 13 held-out datasets) it
prints, by the rule of protocol Amendment 4 (A4.3), tuned track, ten reporting seeds:
  target      median passes to 1e-6 of the best PUBLISHED method (its matrix passes are not added), read from the
              stored results of the repository with the functions of adam/bench/headline.py;
  method      median over the ten seeds of (passes + matrix passes) at the first checkpoint whose relative gap is at
              most 1e-6, a seed that does not reach counted as infinite; k/10 seeds reaching; reached if k >= 6;
  better      "yes" when the method reaches and its figure is strictly below the target, or when it reaches and no
              published method does;
then the same against the published methods and the study baselines together, the figures at 1e-9, the default
track, and the count of datasets on which the method is better. A cell that is absent, or that has fewer than ten
reporting seeds, is "not run" and counts as not better. The results of the method are read from THIS tree
(adam/results/bench/scaled/<lam>/<dataset>/<method>.json), the targets from --targets-root (default: the repository
that the link adam/data of a private copy points to, or this tree).

These are development results (Amendment 4, A4.2): the datasets were used to design the method.
"""
import argparse, json, math, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INF = float("inf")
HELD_OUT = ["mushrooms", "phishing", "codrna", "shuttle", "ijcnn1", "protein", "w8a", "seismic", "connect4",
            "sensorless", "rcv1", "realsim", "news20"]
SEEDS = list(range(10, 20))


def repo_root():
    data = ROOT / "adam" / "data"
    return data.resolve().parents[1] if data.is_symlink() else ROOT


def g(x):
    return "-" if x is None or not math.isfinite(x) else f"{x:.4g}"


def to_target(runs, target):
    """Per seed: passes, matrix passes and loop seconds at the first checkpoint at or below the target (None if none
    within 100 passes)."""
    out = []
    for r in runs:
        hit = None
        for p in r["points"]:
            if p[0] > 100 + 1e-9:
                break
            if p[2] is not None and isinstance(p[2], (int, float)) and p[2] <= target:
                hit = (float(p[0]), float(p[3] or 0.0), float(p[1]))
                break
        out.append(hit)
    return out


def stat(hits):
    n = len(hits)
    tot = sorted([h[0] + h[1] for h in hits if h is not None] + [INF] * sum(h is None for h in hits))
    k = sum(h is not None for h in hits)
    med = (tot[n // 2 - 1] + tot[n // 2]) / 2 if n % 2 == 0 else tot[n // 2]
    reach = k >= 6 and n == 10
    ok = [h for h in hits if h is not None]
    return {"k": k, "n": n, "reach": reach, "v": med if reach else INF,
            "lo": min((h[0] + h[1] for h in ok), default=None), "hi": max((h[0] + h[1] for h in ok), default=None),
            "passes": sorted(h[0] for h in ok)[len(ok) // 2] if ok else None,
            "matrix": max((h[1] for h in ok), default=0.0),
            "sec": sorted(h[2] for h in ok)[len(ok) // 2] if ok else None}


def read_method(ds, lam, m):
    f = ROOT / "adam" / "results" / "bench" / "scaled" / lam / ds / f"{m}.json"
    if not f.exists():
        return None, "not run"
    try:
        d = json.loads(f.read_text())
    except (OSError, ValueError):
        return None, "unreadable result"
    bad = [k for k, v in (("method", m), ("dataset", ds), ("lam_name", lam), ("track", "scaled")) if d.get(k) != v]
    if bad or d.get("b", 128) != 128 or d.get("override"):
        return None, "result of another cell or with an override"
    if sorted(d.get("reporting_seeds") or []) != SEEDS:
        return None, f"{len(d.get('reporting_seeds') or [])} reporting seeds (not the ten seeds 10 to 19): not counted"
    out = {}
    for trk in ("tuned", "default"):
        blk = d.get(trk)
        if not blk or sorted(r.get("seed", -1) for r in blk.get("runs", [])) != SEEDS:
            out[trk] = None
            continue
        out[trk] = {"1e-6": stat(to_target(blk["runs"], 1e-6)), "1e-9": stat(to_target(blk["runs"], 1e-9)),
                    "1e-3": stat(to_target(blk["runs"], 1e-3)),
                    "cfg": (blk.get("selected") if trk == "tuned" else blk.get("cfg")) or {},
                    "edge": any((blk.get("selected_at_edge_of_tried_values") or {}).values()) if trk == "tuned" else False}
    return out, ""


def eval_base():
    """Shared folder of the evaluation service of the second round (adam/tools/eval_queue.py, scoreboard.py)."""
    return Path(os.environ.get("ADAM_DEV_BASE") or (Path.home() / "adam-study-v2")) / "_eval"


def load_extra(lam):
    """Targets lowered by published methods added during the second round (protocol A4.6 and A5.3), written by
    adam/tools/scoreboard.py --baselines from the evaluator's tree: {dataset: {"v", "method", "v9", "method9"}},
    each figure a ten-seed median of passes + matrix passes. Empty when the file does not exist."""
    try:
        d = json.loads((eval_base() / "extra_targets.json").read_text())
        x = d.get(lam, {}) if isinstance(d, dict) else {}
        return x if isinstance(x, dict) else {}
    except (OSError, ValueError):
        return {}


def base_targets(H, tree, datasets):
    """Per dataset: the figures to beat at 1e-6 (published; published and study baselines) and at 1e-9, read from
    the stored tree with the functions of headline.py."""
    pub = tree.beat_methods(("published",), None)
    both = tree.beat_methods(("published", "study-baseline"), None)

    def best(ds, names, key):
        bv, bm = INF, None
        for m in names:
            c = tree.cell(ds, m)
            if c["status"] != "ok" or c["tuned"] is None or c["tuned"][key] is None:
                continue
            h = c["tuned"][key]
            if h["reach"] and h["med"] < bv:
                bv, bm = h["med"], m
        return bv, bm

    out = {}
    for ds in datasets:
        t6, m6 = best(ds, pub, H.HEAD)
        s6, sm6 = best(ds, both, H.HEAD)
        t9, m9 = best(ds, pub, H.DEEP)
        n_pub = sum(tree.cell(ds, x)["status"] == "ok" for x in pub)
        lacking = sum(tree.cell(ds, x)["status"] not in ("ok", "na") for x in pub)
        out[ds] = {"t6": t6, "m6": m6, "s6": s6, "sm6": sm6, "t9": t9, "m9": m9, "n_pub": n_pub, "lacking": lacking}
    return out


def tree_stamp(repo, lam):
    """Number of stored result files of the stage and the date of the latest: the stored targets are read again
    only when this changes."""
    n, mt = 0, 0.0
    for d in os.scandir(repo / "adam" / "results" / "bench" / "scaled" / lam):
        if d.is_dir():
            for f in os.scandir(d.path):
                if f.name.endswith(".json"):
                    n += 1
                    mt = max(mt, f.stat().st_mtime)
    return [n, round(mt, 3)]


def stored_targets(repo, lam, datasets):
    """(targets of base_targets, number of warnings of headline.py). Reading the stored tree takes about ten seconds
    of one core and every agent of the round asks for it, so the answer is kept in the shared evaluation folder and
    reused while the stored tree does not change (24 Dec 2026)."""
    stamp, cache = tree_stamp(repo, lam), eval_base() / f"targets_cache_{lam}.json"
    try:
        c = json.loads(cache.read_text())
        if c["stamp"] == stamp and c["datasets"] == datasets and c["repo"] == str(repo):
            return ({ds: {k: (INF if v is None and k in ("t6", "s6", "t9") else v) for k, v in t.items()}
                     for ds, t in c["tg"].items()}, c["warnings"])
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    sys.path.insert(0, str(repo / "adam" / "bench"))
    import headline as H                                   # the registered reading of the stored results
    tree = H.Tree(repo / "adam" / "results" / "bench", "scaled", lam, 128)
    tg = base_targets(H, tree, datasets)
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(str(cache) + f".tmp{os.getpid()}")
        tmp.write_text(json.dumps({"stamp": stamp, "datasets": datasets, "repo": str(repo), "warnings": len(tree.warnings),
                                   "tg": {ds: {k: (None if isinstance(v, float) and not math.isfinite(v) else v)
                                               for k, v in t.items()} for ds, t in tg.items()}}))
        os.replace(tmp, cache)
    except OSError:
        pass
    return tg, len(tree.warnings)


def apply_extra(tg, extra):
    """The targets lowered by the added baselines of `extra` (load_extra)."""
    out = {}
    for ds, t in tg.items():
        t = dict(t)
        x = extra.get(ds) or {}
        if isinstance(x.get("v"), (int, float)):
            if x["v"] < t["t6"]:
                t["t6"], t["m6"] = float(x["v"]), f"{x.get('method')}, added"
            if x["v"] < t["s6"]:
                t["s6"], t["sm6"] = float(x["v"]), f"{x.get('method')}, added"
        if isinstance(x.get("v9"), (int, float)) and x["v9"] < t["t9"]:
            t["t9"], t["m9"] = float(x["v9"]), f"{x.get('method9') or x.get('method')}, added"
        out[ds] = t
    return out


def score(m, lam, datasets, tg):
    """The printed rows and the counts of one method of THIS tree against the targets `tg`."""
    res = {"method": m, "wins": 0, "wins2": 0, "wins9": 0, "wd": 0, "ran": 0, "rows": [], "per": {}}
    for ds in datasets:
        T = tg[ds]
        t6, m6, s6, sm6, t9, m9, n_pub = T["t6"], T["m6"], T["s6"], T["sm6"], T["t9"], T["m9"], T["n_pub"]
        c, why = read_method(ds, lam, m)
        tgt = f"{g(t6)} ({m6})" if m6 else "none reaches"
        if T["lacking"]:                   # A4.3: a dataset counts only if both sides are run (news20 on 23 Dec)
            tgt, n_pub = f"INCOMPLETE ({T['lacking']} published cells lack)", 0
        if c is None or c["tuned"] is None:
            res["rows"].append(f"  {ds:<11} target {tgt:<28} method: {why or 'no tuned track'}")
            res["per"][ds] = {"state": why or "no tuned track", "counted": n_pub > 0}
            continue
        res["ran"] += 1
        r6, r9 = c["tuned"]["1e-6"], c["tuned"]["1e-9"]
        better = bool(r6["reach"] and n_pub > 0 and r6["v"] < t6)
        better2 = bool(r6["reach"] and n_pub > 0 and r6["v"] < s6)
        better9 = bool(r9["reach"] and n_pub > 0 and r9["v"] < t9)
        res["wins"] += better; res["wins2"] += better2; res["wins9"] += better9
        dflt = c["default"]["1e-6"] if c["default"] else None
        bd = bool(dflt and dflt["reach"] and n_pub > 0 and dflt["v"] < t6)
        res["wd"] += bd
        fig = (f"{g(r6['v'])} [{g(r6['lo'])}, {g(r6['hi'])}] {r6['k']}/10" if r6["reach"]
               else f"not reached {r6['k']}/10")
        res["rows"].append(
            f"  {ds:<11} target {tgt:<28} method {fig:<28} (passes {g(r6['passes'])}, matrix {g(r6['matrix'])}, "
            f"loop s {g(r6['sec'])})  better: {'YES' if better else 'no ':<3} | with study baselines "
            f"{g(s6)} ({sm6}): {'yes' if better2 else 'no'} | 1e-9: {g(r9['v']) if r9['reach'] else 'not reached'} "
            f"{r9['k']}/10 against {g(t9)} ({m9}): {'yes' if better9 else 'no'} | default track: "
            f"{(g(dflt['v']) if dflt['reach'] else 'not reached') if dflt else 'none'} | "
            f"{c['tuned']['cfg']}{' EDGE of the box' if c['tuned']['edge'] else ''}")
        res["per"][ds] = {"state": "run", "counted": n_pub > 0, "reach": r6["reach"], "k": r6["k"],
                          "v": r6["v"] if r6["reach"] else None, "passes": r6["passes"], "matrix": r6["matrix"],
                          "sec": r6["sec"], "better": better, "better2": better2, "better9": better9,
                          "better_default": bd, "reach9": r9["reach"], "k9": r9["k"],
                          "v9": r9["v"] if r9["reach"] else None, "cfg": c["tuned"]["cfg"], "edge": c["tuned"]["edge"],
                          "target": t6 if math.isfinite(t6) else None}
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methods", required=True); ap.add_argument("--lam", default="main", choices=("main", "ill"))
    ap.add_argument("--targets-root", default=None)
    a = ap.parse_args()
    repo = Path(a.targets_root) if a.targets_root else repo_root()
    datasets = HELD_OUT + (["mnist"] if a.lam == "main" else [])
    tg, n_warn = stored_targets(repo, a.lam, datasets)
    tg = apply_extra(tg, load_extra(a.lam))

    print(f"targets read from the stored results of the repository, lam {a.lam}; development results (A4.2)")
    low = [f"{ds} {g(tg[ds]['t6'])} ({tg[ds]['m6']})" for ds in datasets if str(tg[ds]["m6"]).endswith(", added")]
    if low:
        print("targets lowered by published methods added in the second round (A4.6, A5.3; their figure is passes + "
              "matrix passes, ten-seed median measured by the evaluator): " + "; ".join(low))
    for m in a.methods.split(","):
        r = score(m, a.lam, datasets, tg)
        print(f"\n== {m} (tuned track, passes + matrix passes to 1e-6, median of ten seeds)")
        print("\n".join(r["rows"]))
        print(f"  BETTER THAN THE BEST PUBLISHED METHOD ON {r['wins']} OF {len(datasets)} DATASETS ({r['ran']} run; "
              f"goal at lam main: at least 8 of 14). Against published and study baselines together: {r['wins2']}. "
              f"At 1e-9: {r['wins9']}. Default track against the tuned published best: {r['wd']}.")
    if n_warn:
        print(f"\n({n_warn} warnings of headline.py on the stored tree; run headline.py status to read them)")


if __name__ == "__main__":
    main()
