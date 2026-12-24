#!/usr/bin/env python3
"""The count of protocol Amendment 4 (A4.3) on any stage of the benchmark: on how many datasets is a method strictly
below the best published method?

Run from the root of the repository (or of the evaluator's copy):
  python3 adam/tools/count.py --stage C|F|P|A|B --methods a,b [--lam main|ill] [--added x,y] [--without x,y]
                              [--root DIR] [--added-root DIR] [--out FILE]

  --stage       C = the seven datasets seen in the first round, F = the fresh datasets (opened after the freeze only),
                P = the proxy problems (make_proxies.py; development data),
                A and B = the held-out datasets of the first round (development data of the second one)
  --added       published methods added in the second round (A4.6, A5.3): counted with their matrix passes. Default:
                the list kept by adam/tools/scoreboard.py in the shared evaluation folder
  --without     added methods left out of a SECOND count, printed next to the first one (for instance the batch-one
                dual method; A7.2)
  --root        tree that holds the results of the methods to count and of the added methods (default: this tree)
The published methods of the first roster are read from the repository with the registered reader (headline.py); their
matrix passes are not added (rule of A4.3, in their favour). Datasets of drive.APART are printed and never counted. A figure is the median over the ten reporting seeds of
passes + matrix passes to the target; a method reaches with at least six seeds of ten. A dataset on which a published
cell lacks is marked and is not counted as better.
"""
import argparse, json, math, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dev_score as D  # noqa: E402

TARGETS = (("1e-6", "t6", "m6"), ("1e-9", "t9", "m9"))


def table(methods, stage_sets, lam, added, repo, root):
    """{dataset: {"target": {...}, "methods": {...}}} for the targets 1e-6 and 1e-9."""
    sys.path.insert(0, str(repo / "adam" / "bench"))
    import headline as H
    tree = H.Tree(repo / "adam" / "results" / "bench", "scaled", lam, 128)
    base = D.base_targets(H, tree, stage_sets)
    D.ROOT = Path(root)
    out = {}
    for ds in stage_sets:
        T, extra, absent = base[ds], {}, []
        for b in added:
            c, why = D.read_method(ds, lam, b)
            if c is None or c["tuned"] is None:
                absent.append(b)
                continue
            extra[b] = {t: (c["tuned"][t]["v"] if c["tuned"][t]["reach"] else math.inf) for t, _, _ in TARGETS}
        mine = {}
        for m in methods:
            c, why = D.read_method(ds, lam, m)
            mine[m] = None if c is None or c["tuned"] is None else c
        out[ds] = {"base": T, "extra": extra, "absent": absent, "mine": mine}
    return out


def best(row, t, tk, mk, skip=()):
    """(figure, method) to beat at the target t."""
    v, m = row["base"][tk], row["base"][mk]
    for b, e in row["extra"].items():
        if b not in skip and e[t] < v:
            v, m = e[t], b + " (added)"
    return v, m


def verdict(row, m, t, tk, mk, skip=()):
    """(figure or None, k, better)"""
    c = row["mine"][m]
    if c is None:
        return None, 0, False
    r = c["tuned"][t]
    if not r["reach"]:
        return math.inf, r["k"], False
    return r["v"], r["k"], row["base"]["n_pub"] > 0 and not row["base"]["lacking"] and r["v"] < best(row, t, tk, mk, skip)[0]


def report(rows, methods, stage, lam, skip, apart):
    n = sum(ds not in apart for ds in rows)
    L = [f"# Count of A4.3, stage {stage}, lam = {lam}", "",
         f"Written {time.strftime('%d %b %Y, %H:%M')} by `adam/tools/count.py`. Figure: median over ten seeds of passes "
         f"(+ matrix passes for the counted methods and for the added published ones) to the target; `*` = strictly "
         f"below the best published method; `k/10` when not every seed reaches.", ""]
    for t, tk, mk in TARGETS:
        L += [f"## Target {t}", "", "| dataset | best published | " + " | ".join(f"`{m}`" for m in methods) + " |",
              "|" + "---|" * (2 + len(methods))]
        wins, wins2, ran = {m: 0 for m in methods}, {m: 0 for m in methods}, {m: 0 for m in methods}
        for ds, row in rows.items():
            v, bm = best(row, t, tk, mk)
            note = f"; not counted: {apart[ds]}" if ds in apart else ""
            note += f"; {row['base']['lacking']} published cells lack" if row["base"]["lacking"] else ""
            note += f"; {len(row['absent'])} added cells lack" if row["absent"] else ""
            cells = []
            for m in methods:
                f, k, w = verdict(row, m, t, tk, mk)
                if ds not in apart:
                    wins[m] += w; wins2[m] += verdict(row, m, t, tk, mk, skip)[2]; ran[m] += f is not None
                cells.append("not run" if f is None else f"fail {k}/10" if math.isinf(f) else
                             f"{D.g(f)}{'*' if w else ''}" + ("" if k == 10 else f" ({k}/10)"))
            L.append(f"| {ds} | {D.g(v) + ' (' + bm + ')' if bm else 'none reaches'}{note} | " + " | ".join(cells) + " |")
        L.append(f"| **better on** | of {n} | " + " | ".join(f"**{wins[m]}** ({ran[m]} run)" for m in methods) + " |")
        if skip:
            L.append(f"| better on, without {', '.join(skip)} | of {n} | " + " | ".join(str(wins2[m]) for m in methods) + " |")
        L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=("A", "B", "C", "F", "P")); ap.add_argument("--methods", required=True)
    ap.add_argument("--lam", default="", choices=("", "main", "ill")); ap.add_argument("--added", default=None)
    ap.add_argument("--without", default=""); ap.add_argument("--root", default=""); ap.add_argument("--out", default="")
    a = ap.parse_args()
    repo = D.repo_root()
    sys.path.insert(0, str(repo / "adam" / "bench"))
    import drive
    lam = a.lam or ("ill" if a.stage == "B" else "main")
    sets = [d for d, l in drive.STAGES[a.stage] if l == lam]
    if not sets:
        sys.exit(f"count.py: stage {a.stage} has no dataset at lam {lam}")
    if a.added is None:
        try:
            added = json.loads((D.eval_base() / "extra_targets.json").read_text()).get("baselines_" + lam, [])
        except (OSError, ValueError):
            added = []
    else:
        added = [x for x in a.added.split(",") if x]
    methods = [m for m in a.methods.split(",") if m]
    rows = table(methods, sets, lam, added, repo, a.root or D.ROOT)
    text = report(rows, methods, a.stage, lam, tuple(x for x in a.without.split(",") if x), drive.APART)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
