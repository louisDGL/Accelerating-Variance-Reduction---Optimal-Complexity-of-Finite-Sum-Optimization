#!/usr/bin/env python3
"""Every number and every table of the benchmark in the report, computed from the stored results.

Run from the root of the repository (about twenty seconds of one core):
  python3 paper/adam/report/make_numbers.py --method at_table1 --root ~/adam-study-v2/evaluator --name "TableAdam"
                                            [--added a,b] [--added-root DIR] [--out DIR]

  --method      method file of our method (the frozen one in the end)
  --root        tree that holds its results (adam/results/bench/scaled/<lam>/<dataset>/<method>.json)
  --name        name printed in the report (macro \\OurMethod)
  --added       published methods added in the second round; default: the list of the evaluation service
  --added-root  tree that holds their results and their method files (default: --root)
  --out         folder of the files written (default: the folder of this script)

Macros: \\<What><Stage><Lambda><Gap><Track> with What = Wins, Ran, Reach, AllSeeds (counted datasets on which our method is
better, was run, reaches the gap, reaches it with ten seeds of ten), Ratio (geometric mean of our figure over the best
published one, on the RatioCount datasets where both reach), RatioWorst (largest, rounded up); Stage = Dev, Transfer, Small, Fresh;
Lambda = Main (1/n), Ill (1e-2/n); Gap = Three, nothing (1e-6), Nine; Track = nothing (tuned), Default (our default against
the TUNED published best). Then \\Counted<Stage><Lambda>, \\OurMethod, \\Num..., \\Dev... (sizes): see numbers.tex.

It writes numbers.tex (macros), tab_dev.tex (table of the body), tab_<stage>_<lam>.tex (tables of the appendix; stages
A and B = development, C = transfer check, P = small problems, F = fresh; a stage without a result of our method gives a
table that says so) and tab_roster.tex. The rule of the count is that of adam/tools/count.py (table, best, verdict) and
adam/tools/dev_score.py (read_method); this script adds the target 1e-3, the default tracks and the layout, nothing else.
A figure is the median over ten seeds of passes + matrix passes (matrix passes are not added for the methods of the
first list: rule of protocol A4.3). Words on the published methods: roster.py.
"""
import argparse, functools, json, math, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path[:0] = [str(HERE), str(REPO / "adam" / "tools"), str(REPO / "adam" / "bench")]
import count as C          # noqa: E402
import dev_score as D      # noqa: E402
import drive               # noqa: E402
import headline as H       # noqa: E402
import roster as R         # noqa: E402

INF = math.inf
TARGETS = (("1e-3", "t3", "m3"), ("1e-6", "t6", "m6"), ("1e-9", "t9", "m9"))
C.TARGETS = TARGETS                                        # count.py then reads the added methods at the three targets
H.Tree = functools.lru_cache(maxsize=None)(H.Tree)         # one reading of the stored tree for all the tables
LAMS = {"main": "$\\lambda=1/n$", "ill": "$\\lambda=10^{-2}/n$"}
POW = {"1e-3": "$10^{-3}$", "1e-6": "$10^{-6}$", "1e-9": "$10^{-9}$"}
STAGE = {"A": ("Dev", "development datasets", "Development result"),
         "C": ("Transfer", "datasets of the transfer check", "Development result"),
         "P": ("Small", "small problems cut from the development data", "Development result"),
         "F": ("Fresh", "fresh datasets", "Fresh test, one run of the frozen method")}
WORD = {"1e-3": "Three", "1e-6": "", "1e-9": "Nine"}
SHORT_DS = {"covtype_bin": "covtype (binary)", "connect4": "connect-4", "mnist": "MNIST"}


def tex(s):
    return s.replace("_", "\\_")


def fig(x):
    """A figure of a table: three significant digits, no more than two decimals."""
    if x is None:
        return "--"
    if not math.isfinite(x):
        return "fails"
    return f"{x:.0f}" if x >= 99.95 else f"{x:.1f}" if x >= 9.995 else f"{x:.2f}"


def thousands(n):
    return f"{int(n):,}".replace(",", "{,}")


# ------------------------------------------------------------------ results
def tree_of(lam):
    return H.Tree(REPO / "adam" / "results" / "bench", "scaled", lam, 128)


def best_published(tree, ds, key, track):
    """(figure, file) of the best method of the first list at one target (passes; see the rule in the header)."""
    v, m = INF, None
    for p in tree.beat_methods(("published",), None):
        c = tree.cell(ds, p)
        if c["status"] == "ok" and c[track] is not None and c[track][key] is not None and c[track][key]["reach"] \
                and c[track][key]["med"] < v:
            v, m = c[track][key]["med"], p
    return v, m


def sizes(tree, ds, roots, lam, names):
    """n, d, K of a dataset, read in any stored result."""
    for p in tree.roster:
        i = tree.cell(ds, p).get("info")
        if i and i.get("n"):
            return i["n"], i["d"], i["K"]
    for r in roots:
        for m in names:
            f = Path(r) / "adam" / "results" / "bench" / "scaled" / lam / ds / f"{m}.json"
            if f.exists():
                j = json.loads(f.read_text())
                return j["n"], j["d"], j["K"]
    return None


def stage_rows(stage, lam, method, root, added, added_root):
    """{dataset: row} with the row of count.table completed by the target 1e-3, the default tracks and the sizes."""
    sets = [d for s in ("AB" if stage == "A" else stage) for d, l in drive.STAGES[s] if l == lam]     # A: lambda = 1/n, B: 1e-2/n
    if not sets:
        return {}
    tree = tree_of(lam)
    if Path(root) == Path(added_root):
        rows = C.table([method], sets, lam, added, REPO, root)
    else:
        rows = C.table([method], sets, lam, [], REPO, root)
        for ds, r in C.table([method], sets, lam, added, REPO, added_root).items():
            rows[ds]["extra"], rows[ds]["absent"] = r["extra"], r["absent"]
    D.ROOT = Path(added_root)
    for ds, row in rows.items():
        row["base"]["t3"], row["base"]["m3"] = best_published(tree, ds, H.LOW, "tuned")
        row["dflt"] = {}
        for t, _, _ in TARGETS:
            v, m = best_published(tree, ds, {"1e-3": H.LOW, "1e-6": H.HEAD, "1e-9": H.DEEP}[t], "default")
            for b in added:
                c, _ = D.read_method(ds, lam, b)
                if c and c["default"] and c["default"][t]["reach"] and c["default"][t]["v"] < v:
                    v, m = c["default"][t]["v"], b
            row["dflt"][t] = (v, m)
        row["size"] = sizes(tree, ds, (root, added_root), lam, [method] + added)
    return rows


def ours(row, method, t, track):
    """(figure or None, seeds that reach) of our method."""
    c = row["mine"][method]
    if c is None or c[track] is None:
        return None, 0
    r = c[track][t]
    return (r["v"] if r["reach"] else INF), r["k"]


def target(row, t):
    tk, mk = next((a, b) for x, a, b in TARGETS if x == t)
    v, m = C.best(row, t, tk, mk)
    return v, (m or "").replace(" (added)", "") or None


def comparable(ds, row):
    """The dataset is in the denominator (as in count.py: every dataset that is not set apart)."""
    return ds not in drive.APART


def complete(row):
    """Every published cell of the first list is there; otherwise our method is never called better (count.verdict)."""
    return row["base"]["n_pub"] > 0 and not row["base"]["lacking"]


def better(row, method, t, track):
    if track == "tuned":
        tk, mk = next((a, b) for x, a, b in TARGETS if x == t)
        return C.verdict(row, method, t, tk, mk)[2]
    v, _ = ours(row, method, t, "default")                  # our default rule against the TUNED published best
    return complete(row) and v is not None and math.isfinite(v) and v < target(row, t)[0]


def aggregate(rows, method, t, track):
    cnt = [r for ds, r in rows.items() if comparable(ds, r)]
    ran = [r for r in cnt if ours(r, method, t, track)[0] is not None]
    ratio = [ours(r, method, t, track)[0] / target(r, t)[0] for r in ran
             if complete(r) and math.isfinite(ours(r, method, t, track)[0]) and math.isfinite(target(r, t)[0])]
    return {"counted": len(cnt), "ran": len(ran), "wins": sum(better(r, method, t, track) for r in ran),
            "reach": sum(math.isfinite(ours(r, method, t, track)[0]) for r in ran),
            "all_seeds": sum(ours(r, method, t, track)[1] == 10 for r in ran),
            "geo": math.exp(sum(map(math.log, ratio)) / len(ratio)) if ratio else None, "n_ratio": len(ratio),
            "worst": max(ratio, default=None), "best": min(ratio, default=None)}


# ------------------------------------------------------------------ tables
def cell_ours(row, method, t, track, count=True):
    v, k = ours(row, method, t, track)
    if v is None:
        return "--"
    if not math.isfinite(v):
        return f"fails ({k})"
    s = fig(v)
    if count and better(row, method, t, track):
        s = f"\\textbf{{{s}}}"
    return s + ("" if k == 10 else f" ({k})")


def cell_best(vm, names=True):
    v, m = vm
    if m is None:
        return "none"
    return fig(v) + (f" {{\\scriptsize {R.ROSTER[m]['short']}}}" if names else "")


def mark(ds, row):
    if ds in drive.APART:
        return "$^\\dagger$"
    return "" if complete(row) else "$^\\ddagger$"


def notes(rows):
    out = []
    apart = [ds for ds in rows if ds in drive.APART]
    lack = [ds for ds, r in rows.items() if ds not in drive.APART and not complete(r)]
    if apart:
        out.append("$^\\dagger$ printed, not counted (" + "; ".join(
            f"{tex(d)}: {'some published cells were not run' if 'lack' in drive.APART[d] else 'built from MNIST'}"
            for d in apart) + ").")
    if "mnist" in rows:
        out.append("MNIST keeps the setting of paper~S at every $\\lambda$: pixels divided by 255 and $\\lambda=10^{-4}$.")
    if lack:
        out.append("$^\\ddagger$ some published cells are missing: in the total, but ours cannot be called better.")
    return " ".join(out)


def full_table(stage, lam, rows, method, name):
    """One stage and one lambda: the three targets, tuned and default."""
    key, words, kind = STAGE[stage]
    if not rows or all(r["mine"][method] is None for r in rows.values()):
        return (f"\\par\\noindent\\emph{{[Not run yet: \\OurMethod{{}} on the {words}, {LAMS[lam]}.]}}\\par\n")
    L = ["\\begin{table}[htbp]",
         f"\\caption{{{kind}: \\OurMethod{{}} and the best published method on each of the {words}, {LAMS[lam]}, $b=128$. Passes plus matrix "
         "passes to three relative gaps, median over ten seeds. \\emph{Best}: smallest figure of a method to beat (Table~\\ref{tab:roster}), tuned "
         "or with its default rule. Bold: strictly below the best \\emph{tuned} figure. Last line: counted datasets on which ours is "
         "better than the best tuned figure, of those on which it was run. In brackets: seeds "
         f"that reach the gap, when fewer than ten do; fewer than six is a failure; ``--'': not run. {notes(rows)}}}"
         f"\\label{{tab:{key.lower()}-{lam}}}",
         "\\centering\\scriptsize\\setlength{\\tabcolsep}{2.5pt}",
         "\\begin{tabular}{@{}l*{3}{rrrr}@{}}", "\\toprule",
         " & " + " & ".join(f"\\multicolumn{{4}}{{c}}{{gap {POW[t]}}}" for t, _, _ in TARGETS) + "\\\\",
         "".join(f"\\cmidrule(lr){{{a}-{a + 3}}}" for a in (2, 6, 10)),
         " & \\multicolumn{2}{c}{tuned} & \\multicolumn{2}{c}{default}" * 3 + "\\\\",
         "dataset" + " & best & ours & best & ours" * 3 + "\\\\", "\\midrule"]
    for ds, r in rows.items():
        L.append(tex(SHORT_DS.get(ds, ds)) + mark(ds, r) + " & " + " & ".join(
            f"{cell_best(target(r, t), t == '1e-6')} & {cell_ours(r, method, t, 'tuned')} & {cell_best(r['dflt'][t], False)} & "
            f"{cell_ours(r, method, t, 'default')}" for t, _, _ in TARGETS) + "\\\\")
    L.append("\\midrule")
    L.append("better on" + "".join(
        " & & " + f"{a['wins']} of {a['ran']}" + " & & " + f"{b['wins']} of {b['ran']}"
        for a, b in ((aggregate(rows, method, t, "tuned"), aggregate(rows, method, t, "default")) for t, _, _ in TARGETS)) + "\\\\")
    return "\n".join(L + ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])


def body_table(stage, rows, ill, method):
    """The table of the body: sizes, the gap 1e-6 at both values of lambda, the gap 1e-9 at the first one."""
    key, words, kind = STAGE[stage]
    if not rows or all(r["mine"][method] is None for r in rows.values()):
        return f"\\par\\noindent\\emph{{[Not run yet: \\OurMethod{{}} on the {words}.]}}\\par\n"
    lack = {ds: r for ds, r in ill.items() if ds not in drive.APART and not complete(r)}      # for the note of the caption
    L = ["\\begin{table}[t]",
         f"\\caption{{{kind}: the {words}. Passes plus matrix passes, median over ten seeds, $b=128$. "
         "\\emph{Best}: smallest figure of a tuned method to beat (Table~\\ref{tab:roster}). Bold: strictly below it. Last line: "
         "counted datasets on which ours is better, of those on which it was run. In "
         "brackets: seeds that reach the gap, when fewer than ten do; ``--'': not run. "
         f"{notes({**rows, **lack})}}}\\label{{tab:{key.lower()}}}",
         "\\centering\\footnotesize\\setlength{\\tabcolsep}{3.5pt}", "\\begin{tabular}{@{}lrrrlrrrrrr@{}}", "\\toprule",
         f" & & & & \\multicolumn{{3}}{{c}}{{{LAMS['main']}, gap {POW['1e-6']}}} & \\multicolumn{{2}}{{c}}{{{LAMS['main']}, {POW['1e-9']}}} & "
         f"\\multicolumn{{2}}{{c}}{{{LAMS['ill']}, {POW['1e-6']}}}\\\\",
         "\\cmidrule(lr){5-7}\\cmidrule(lr){8-9}\\cmidrule(l){10-11}",
         "dataset & rows & features & classes & best & ours & default & best & ours & best & ours\\\\", "\\midrule"]
    for ds, r in rows.items():
        n, d, k = r["size"] or (0, 0, 0)
        i = ill.get(ds)
        L.append(" & ".join([
            tex(SHORT_DS.get(ds, ds)) + mark(ds, r), thousands(n), thousands(d), str(k), cell_best(target(r, "1e-6")),
            cell_ours(r, method, "1e-6", "tuned"), cell_ours(r, method, "1e-6", "default"), cell_best(target(r, "1e-9"), False),
            cell_ours(r, method, "1e-9", "tuned"), cell_best(target(i, "1e-6"), False) + ("" if complete(i) or ds in drive.APART else "$^\\ddagger$") if i else "--",
            cell_ours(i, method, "1e-6", "tuned") if i else "--"]) + "\\\\")
    a, b, c = (aggregate(rows, method, t, k) for t, k in (("1e-6", "tuned"), ("1e-6", "default"), ("1e-9", "tuned")))
    e = aggregate(ill, method, "1e-6", "tuned") if ill else {"wins": 0, "ran": 0}
    L += ["\\midrule", f"better on & & & & & {a['wins']} of {a['ran']} & {b['wins']} of {b['ran']} & & {c['wins']} of {c['ran']} & & "
          f"{e['wins']} of {e['ran']}\\\\", "\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(L)


# ------------------------------------------------------------------ roster of the published methods
def spec(m, added_root):
    """SPEC of a method file: the repository first, then the tree of the added methods."""
    for base in (REPO, Path(added_root)):
        if (base / "adam" / "bench" / "methods" / f"{m}.py").exists():
            drive.BENCH = base / "adam" / "bench"
            return drive.spec_of(m)
    sys.exit(f"make_numbers.py: no method file for {m}")


def published_files(added):
    tree = tree_of("main")
    return [m for m in tree.beat_methods(("published",), None)] + [b for b in added if b not in tree.roster]


def verdicts():
    """{method file: verdict of the auditors}, empty when there is no record."""
    try:
        return {m: (v or {}).get("verdict") for m, v in json.loads((D.eval_base() / "audit.json").read_text()).items()}
    except (OSError, ValueError):
        return {}


def read_files(files):
    """Files read by an agent other than their author: note named in roster.py, or a verdict 'pass' of the auditors."""
    v = verdicts()
    return {m for m in files if R.ROSTER[m]["read"] or v.get(m) == "pass"}


def roster_table(files, read, added_root):
    missing = [m for m in files if m not in R.ROSTER]
    if missing:
        sys.exit("make_numbers.py: add to roster.py a line for " + ", ".join(missing))
    L = ["\\begingroup\\scriptsize\\setlength{\\tabcolsep}{3pt}\\setlength{\\LTcapwidth}{\\textwidth}\\renewcommand{\\arraystretch}{1.08}",
         "\\begin{longtable}{@{}>{\\raggedright\\arraybackslash}p{0.21\\textwidth}>{\\raggedright\\arraybackslash}p{0.42\\textwidth}"
         ">{\\raggedright\\arraybackslash}p{0.19\\textwidth}>{\\raggedright\\arraybackslash}p{0.11\\textwidth}@{}}",
         "\\caption{The methods to beat: one line per implementation. \\emph{Tuned}: the hyperparameters tuned on each dataset ("
         "at most two); every other constant has one value on all the datasets. $^\\circ$: no reading by a second agent on record when this table "
         "was made. $^\\ast$: judged and tuned at the gap $10^{-3}$ only. $^{\\mathrm{d}}$: dense data only.}\\label{tab:roster}\\\\",
         "\\toprule", "method & what it does & tuned & reference\\\\", "\\midrule", "\\endfirsthead",
         "\\toprule", "method & what it does & tuned & reference\\\\", "\\midrule", "\\endhead", "\\bottomrule", "\\endfoot"]
    info = {}
    for fam, title in R.FAMILIES:
        L.append(f"\\multicolumn{{4}}{{@{{}}l}}{{\\emph{{{title}}}}}\\\\*")
        for m in R.ROSTER:                                  # the order of roster.py
            if m not in files or R.ROSTER[m]["family"] != fam:
                continue
            e, s = R.ROSTER[m], spec(m, added_root)
            hyp = [R.HYPERS.get((m, h)) or R.HYPERS[h] for h in s["hypers"]]
            low = s.get("targets") == [1e-3]
            info[m] = {"low": low, "n_hyp": len(hyp)}
            marks = ("$^\\circ$" if m not in read else "") + ("$^\\ast$" if low else "") + ("$^{\\mathrm{d}}$" if s.get("needs_dense") else "")
            ref = f"\\cite{{{e['cite']}}}" if e["cite"] else ("this project" if e["origin"] == "project" else "no source opened"
                                                            if m == "sgd" else "code of SciPy")
            what = e["what"] + (f" \\emph{{({e['variant']})}}" if e["variant"] else "")
            L.append(f"{e['method']}{marks} & {what} & {', '.join(hyp) or 'none'} & {ref}\\\\")
    return "\n".join(L + ["\\end{longtable}", "\\endgroup", ""]), info


# ------------------------------------------------------------------ macros
def queue_numbers():
    """Submissions to the evaluator that are not published methods, and the lines of work they come from."""
    req = []
    for f in sorted((D.eval_base() / "inbox").glob("*/request.json")):
        try:
            req.append(json.loads(f.read_text()))
        except (OSError, ValueError):
            pass
    own = [r for r in req if r.get("tier") != "published"]
    try:
        ranked = {m["method"] for m in json.loads((D.eval_base() / "scoreboard_main.json").read_text())["methods"]}
    except (OSError, ValueError, KeyError):
        ranked = set()
    return {"NumSubmissions": len({r["method"] for r in own}), "NumLineages": len({r["lineage"] for r in own}),
            "NumSubmissionsMeasured": len({r["method"] for r in own} & ranked),
            "NumSubmissionsStrict": sum(r.get("tier") == "strict" for r in own)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", required=True); ap.add_argument("--root", required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--added", default=None); ap.add_argument("--added-root", default=""); ap.add_argument("--out", default=str(HERE))
    a = ap.parse_args()
    root = Path(a.root).expanduser().resolve()
    aroot = Path(a.added_root).expanduser().resolve() if a.added_root else root
    out = Path(a.out)
    if a.added is None:
        try:
            x = json.loads((D.eval_base() / "extra_targets.json").read_text())
        except (OSError, ValueError):
            sys.exit("make_numbers.py: no list of added methods found; give --added (an empty text for none)")
        added = {l: x.get("baselines_" + l, []) for l in LAMS}
    else:
        added = {l: [m for m in a.added.split(",") if m] for l in LAMS}
    files = published_files(sorted(set(added["main"]) | set(added["ill"])))
    lost = [m for m in files if m not in R.ROSTER]
    if lost:
        sys.exit("make_numbers.py: add to roster.py a line for " + ", ".join(lost))

    head = (f"% Generated by make_numbers.py on {time.strftime('%d %b %Y, %H:%M')} for the method {a.method}: do not edit.\n")
    macro, tables = {}, {}
    rows = {(s, l): stage_rows(s, l, a.method, root, added[l], aroot) for s in STAGE for l in LAMS}
    for (s, l), r in rows.items():
        if not r:
            continue
        for t, _, _ in TARGETS:
            for track, tw in (("tuned", ""), ("default", "Default")):
                g = aggregate(r, a.method, t, track)
                p = STAGE[s][0] + {"main": "Main", "ill": "Ill"}[l] + WORD[t] + tw
                macro["Wins" + p] = str(g["wins"])
                macro["Ran" + p] = str(g["ran"])
                macro["Reach" + p] = str(g["reach"])
                macro["AllSeeds" + p] = str(g["all_seeds"])
                macro["Ratio" + p] = "--" if g["geo"] is None else f"{g['geo']:.2f}"
                macro["RatioWorst" + p] = "--" if g["worst"] is None else f"{math.ceil(1000 * g['worst'] - 1e-9) / 1000:.3f}"
                macro["RatioCount" + p] = str(g["n_ratio"])
        macro["Counted" + STAGE[s][0] + {"main": "Main", "ill": "Ill"}[l]] = str(aggregate(r, a.method, "1e-6", "tuned")["counted"])
        tables[f"tab_{STAGE[s][0].lower()}_{l}"] = full_table(s, l, r, a.method, a.name)
    for s in ("A", "F"):
        tables[f"tab_{STAGE[s][0].lower()}"] = body_table(s, rows[s, "main"], rows[s, "ill"], a.method)

    read = read_files(files)
    tables["tab_roster"], info = roster_table(files, read, aroot)
    printed = [m for m in files if R.ROSTER[m]["origin"] == "print"]
    size = {ds: r["size"] for ds, r in rows["A", "main"].items() if comparable(ds, r)}
    lib = [v for ds, v in size.items() if ds != "mnist"]
    macro.update({
        "OurMethod": a.name, "OurFile": f"\\texttt{{{tex(a.method)}}}",
        "NumPublished": len({R.ROSTER[m]["method"] for m in printed}), "NumPublishedFiles": len(printed),
        "NumProjectMethods": len({R.ROSTER[m]["method"] for m in files if m not in printed}), "NumFiles": len(files),
        "NumFilesProject": len(files) - len(printed),
        "NumFilesRead": len(read), "NumFilesNotRead": len(files) - len(read),
        "NumFilesLowTarget": sum(i["low"] for i in info.values()), "NumFilesNoTuning": sum(i["n_hyp"] == 0 for i in info.values()),
        "NumAdamVariants": len({R.ROSTER[m]["method"] for m in printed if R.ROSTER[m]["family"] == "adam"}),
        "NumDevLibsvm": len(lib), "NumDevCounted": len(size),
        "DevRowsMin": thousands(min(v[0] for v in lib)), "DevRowsMax": thousands(max(v[0] for v in lib)),
        "DevFeaturesMin": thousands(min(v[1] for v in lib)), "DevFeaturesMax": thousands(max(v[1] for v in lib)),
        "DevClassesMin": min(v[2] for v in lib), "DevClassesMax": max(v[2] for v in lib)})
    macro.update(queue_numbers())
    v = list(verdicts().values())
    macro.update({"NumAuditPass": v.count("pass"), "NumAuditDoubt": v.count("doubt")})
    text = head + "".join(f"\\providecommand{{\\{k}}}{{}}\\renewcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(macro.items()))
    for f, t in [("numbers", text)] + [(k, head + v) for k, v in tables.items()]:
        tmp = out / f"{f}.tex.tmp{os.getpid()}"
        tmp.write_text(t)
        os.replace(tmp, out / f"{f}.tex")
    print(f"make_numbers.py: {len(macro)} macros, {len(tables)} tables; {a.method} on the development data: better on "
          f"{macro['WinsDevMain']} of {macro['RanDevMain']} run ({macro['CountedDevMain']} counted); published methods {macro['NumPublished']} "
          f"({macro['NumPublishedFiles']} files), of the project {macro['NumProjectMethods']}")


if __name__ == "__main__":
    main()
