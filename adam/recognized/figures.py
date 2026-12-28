#!/usr/bin/env python3
"""Tables and figures of the test on recognized benchmarks, from the result files only (stats.py reads and computes; nothing is typed here).

  python3 adam/recognized/figures.py [--out DIR] [SOURCE and options of stats.py]
      SOURCE: --results DIR (default adam/results/recognized), or --bench --evaluator DIR1,DIR2 (development cells: an --out folder is then required)

Written in --out (default paper/adam/report, figures in its folder figs/). <m>: grit, ct_adam12, the two registered methods; their printed names: stats.NAMES. "Design": see stats.py.
  numbers_rec.tex             macros \\Rec<Method><What><Gap><Cost> (Method: Grit, Mat; Gap: Two, Three, Six; Cost: Reads, Seconds, SecondsNumpy, Arithmetic), \\Rec<Method>Verdict,
                              \\RecLevel, \\RecNeed, \\RecFamiliesNeed; \\RecHeld<Method><Reads, Seconds, Gap, Tasks>: where the held-out accuracy settles (also Adam, AdamDefault, Lbfgs)
  tab_rec_primary.tex         the eight tests, then the counts that decide nothing (gap 1e-2, arithmetic, numpy, the fastest standard solver of each task)     (design, Sections 5 and 6)
  tab_rec_settings.tex        the eight tests again in the three other settings                                      (2, 4, 6)
  tab_rec_sizes.tex           quartiles, geometric means with intervals, worst tasks, failing seeds                  (6)
  tab_rec_groups_<m>.tex      the four tests of a method by declared group                                           (7)
  tab_rec_engines.tex         only when the sizes choose the second form of grit on some tasks: its four tests for the tasks of each form, and the first form alone next to the second; described
  tab_rec_main_three.tex, tab_rec_main_six.tex      THE MAIN TABLE, one line per task, at the gaps 1e-3 and 1e-6: reads, milliseconds, multiplications, memory
  tab_rec_rivals_<m>.tex      m against each published row method, as published and in the metric of grit                 (8.4)
  tab_rec_others_<m>.tex      m against the arms of Adam, the standard solvers, the methods in numpy; the oracle     (8.1, 8.3, 8.5, 8.6)
  tab_rec_<suite>_<lam>.tex   the other suites
  fig_rec.tex                 the figures with their captions
  fig_rec_ratios.pdf          THE FIGURE OF THE BODY: cost over that of tuned Adam, task by task, at 1e-3 in reads and in seconds; fig_rec_ratios_six.pdf: at 1e-6
  fig_rec_solved.pdf          share of tasks solved                       fig_rec_profiles.pdf   performance profiles of all the methods
  fig_rec_heldout.pdf         when the held-out accuracy stops changing (9)
  fig_rec_promise_<lam>.pdf   suite B: share of the problems solved to the gap of the source, never opened before and opened apart (3)
Colours: one per method in every figure (STYLE), checked for colour-blind readers; line styles and marks differ too, so that the figures can be read in grey. Fonts and sizes: those of
paper/adam/report/figs/make_fig_f2.py. A ratio is never printed where one side does not arrive.
"""
import argparse, collections, logging, math, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stats as S  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
logging.getLogger("fontTools").setLevel(logging.ERROR)
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

REPORT = S.ROOT / "paper" / "adam" / "report"
sys.path.append(str(REPORT))
INF = math.inf
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, ROSE, ORANGE, AQUA, VIOLET, GREY = "#257de0", "#c2255c", "#f47230", "#00b894", "#6a4ce2", "#b5b5b5"
STYLE = {"grit": (BLUE, "-"), "ct_adam12": (ROSE, (0, (8, 2, 2, 2))), "adam_star": (ORANGE, (0, (5, 2))), "adam": (ORANGE, (0, (5, 2))), "pub_point_saga": (VIOLET, (0, (3, 1, 1, 1, 1, 1))),
         "lbfgs": (AQUA, (0, (1, 1.2))), "own_lbfgs": (AQUA, (0, (1, 1.2)))}                       # a colour belongs to a method in every figure; all the others in grey
MARK = {"grit": ("o", True), "ct_adam12": ("D", False)}                                            # mark of the points, full or open
LABEL = {"grit": S.ROW, "ct_adam12": S.MATRIX, "adam_star": "tuned Adam", "adam_metric": f"tuned Adam, metric of {S.LINEAR}", "laplace": S.NAMES["laplace"], "adam_one": "Adam, one setting for all", "adam_default": "Adam, default step",
         "pub_point_saga": "Point-SAGA", "pub_bs_point_saga": "BS-Point-SAGA", "pub_sdca": "SDCA", "pub_saga": "SAGA", "pub_sag": "SAG", "pub_sag_ls": "SAG, line search", "pub_svrg": "SVRG",
         "pub_katyusha": "Katyusha", "pub_spdhg": "SPDHG", "pub_da_spdhg": "DA-SPDHG", "pub_isgd": "implicit SGD", "own_newton": "Newton (compiled by us)", "own_newton_growing": "Newton, growing sample (by us)",
         "own_lbfgs": "L-BFGS (compiled by us)", "own_lbfgs_scaled": "L-BFGS, scaled (by us)", "own_tron": "TRON (compiled by us)", "own_mm": "Newton from Bohning's bound (by us)"}
MACRO = {"grit": "Grit", "ct_adam12": "Mat", "adam_star": "Adam", "adam_default": "AdamDefault", "lbfgs": "Lbfgs"}
HEAD = {"grit": S.ROW[:4], "ct_adam12": S.MATRIX[:2]}                                                           # heads of the narrow columns of the main table (explained in its caption when they are not the names)
GAP = {1e-2: "$10^{-2}$", 1e-3: "$10^{-3}$", 1e-6: "$10^{-6}$", 1e-9: "$10^{-9}$"}
WORD = {1e-2: "Two", 1e-3: "Three", 1e-6: "Six"}
UNIT = {"reads": "reads", "strict": "reads, strict", "rows": "rows only", "arithmetic": "arithmetic", "seconds": "seconds", "seconds_numpy": "seconds (numpy)"}
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "legend.fontsize": 7.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "font.family": "serif", "mathtext.fontset": "cm", "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "text.color": INK, "axes.linewidth": 0.6, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})


# ------------------------------------------------------------------ words and numbers
def tex(s):
    return re.sub(r"([_%&#])", r"\\\1", str(s))


def gap(t):
    """A relative gap, or a target of a source: "abs" (the absolute gap of PROMISE), "opt:x" (x times the optimal value, Benchopt)."""
    return GAP[t] if t in GAP else "source" if t == "abs" else GAP.get(float(t[4:]), "$10^{" + f"{math.log10(float(t[4:])):.0f}" + "}$") + r" of $F^\star$"


def fig(x):
    """A figure of a table: three significant digits (rule of paper/adam/report/make_numbers.py), or "fails"."""
    if x is None:
        return "--"
    if x == INF:
        return "fails"
    return power(x) if x >= 1e6 else f"{x:.0f}" if x >= 99.95 else f"{x:.1f}" if x >= 9.995 else f"{x:.2f}" if x >= 0.0995 else f"{x:.3f}" if x >= 0.00995 else f"{x:.4f}" if x >= 1e-3 else power(x)


def short(x):
    """The same in at most four or five characters, for the table with one line per task (k: thousands, M: millions, G: billions)."""
    for size, letter in ((1e9, "G"), (1e6, "M"), (1e3, "k")):
        if x >= 9.995 * size or size > 1e3 and x >= 0.9995 * size:
            return (f"{x / size:.0f}" if x >= 9.95 * size else f"{x / size:.1f}") + letter
    return f"{x:.0f}" if x >= 99.95 else f"{x:.1f}" if x >= 9.995 else f"{x:.2f}" if x >= 0.0995 else f"{x:.3f}"


def power(x):
    m, e = f"{x:.1e}".split("e")
    return f"${m}\\cdot10^{{{int(e)}}}$"


def prob(p):
    return f"{p:.2f}" if p >= 0.1 else f"{p:.3f}" if p >= 1e-3 else power(p)


def ratio(x):
    """A quantile of ratios; "alone": only ours arrives, "absent": only the other one (never a number)."""
    return "--" if x is None else r"\emph{alone}" if x == 0 else r"\emph{absent}" if x == INF else fig(x)


ALONE = r" \emph{Alone} (\emph{absent}): at this place of the list only our method (only the other one) arrives, and there is no ratio."


def mean(m):
    return "--" if m[0] is None else f"{fig(m[0])} [{fig(m[1])}, {fig(m[2])}]"


def upper(text):
    return text[0].upper() + text[1:]


def label(method):
    """Name printed for a method: LABEL, or that of the report (roster.py)."""
    try:
        import roster
        names = {k: v["short"] for k, v in roster.ROSTER.items()}
    except ImportError:
        names = {}
    b = S.stem(method)
    if b in LABEL:
        return LABEL[b]
    if b.endswith("P") and b[:-1] in LABEL:
        return LABEL[b[:-1]] + f", metric of {S.LINEAR}"
    return "scikit-learn " + tex(b[8:]) if b.startswith("sklearn_") else names.get(b, tex(b)) + (" (default)" if method.endswith(":default") else "")


class Job:
    """What is compared, and the folder where it is written."""

    def __init__(self, a):
        self.D, self.P, self.methods, self.adam, self.count, self.families = S.source(a)
        self.lam, self.bench, self.suite = a.lam, a.bench, a.suite
        self.V = [S.everything(self.D, m, self.adam, self.P, self.lam, self.count, self.families, S.asks_settings(a, self.P), a.provisional) for m in self.methods]
        self.out = Path(a.out)
        self.figs = self.out / "figs"
        self.figs.mkdir(parents=True, exist_ok=True)
        self.kinds = S.kinds(self.D, self.lam, self.adam)
        self.what = f"Not the test but {tex(w)}: nothing may be concluded. " if (w := S.not_the_test(a)) else ""

    def seconds_note(self, *rs):
        how = set().union(*[r["how"] for r in rs if r["unit"].startswith("seconds")] or [set()])
        return " Seconds measured while other runs shared the machine: indicative." if "pool" in how else ""

    def compare(self, m, other, t, u):
        return S.compare(self.D, m, other, t, u, self.P, self.lam)

    def table(self, name, body):
        (self.out / name).write_text("% Generated by adam/recognized/figures.py: do not edit.\n" + "\n".join(body) + "\n")
        print("wrote", name)

    def save(self, f, name):
        f.savefig(self.figs / name, metadata={"CreationDate": None}, bbox_inches="tight")
        plt.close(f)
        print("wrote figs/" + name)


# ------------------------------------------------------------------ tables
def small_table(caption, label_, columns, head, rows, sep=3):
    return [r"\begin{table}[htbp]", r"\caption{" + caption + r"}\label{" + label_ + "}", r"\centering\scriptsize\setlength{\tabcolsep}{" + str(sep) + "pt}",
            r"\begin{tabular}{@{}" + columns + r"@{}}", r"\toprule", *head, r"\midrule", *rows, r"\bottomrule", r"\end{tabular}", r"\end{table}"]


def band(text, columns, first=False):
    """A line of a table that names the block below it."""
    return ("" if first else r"\addlinespace[3pt]") + rf"\multicolumn{{{columns}}}{{@{{}}l}}{{\emph{{{text}}}}}\\"


def wlt(r, count=None):
    """won--lost--tied, bold when the tests say better, in italics when they say worse, with the number of tasks when some are missing."""
    if not r["n"]:
        return "--"
    t = f"{r['win']}--{r['loss']}--{r['tie']}"
    return {"better": rf"\textbf{{{t}}}", "worse": rf"\emph{{{t}}}"}.get(r.get("state"), t) + (f" (of {r['n']})" if count and r["n"] != count else "")


COUNT_TEXT = (r" A task is won when our method needs less (in seconds: by more than 10\,\%), or arrives when the other does not (number in brackets); a tie: equal, both fail, or undecided. "
              r"Families: tasks made from the same raw data count once, by their median ratio. Wilcoxon: signed ranks over the families; a failure has the last rank (the "
              r"probability that decides), or is charged the whole of its runs. Median: of the ratios (ours over the other), failures included.")


def count_row(r, decides=True):
    w, st = r["wilcoxon"], r.get("state")
    res = "" if not decides or st is None else {"open": "no difference shown", "worse": "Adam is better"}.get(st, st)
    return " & ".join([gap(r["target"]), UNIT[r["unit"]], str(r["n"]), f"{r['win']} ({r['win_alone']})", str(r["loss"]), str(r["tie"]), prob(r["sign_p"]),
                       f"{r['family_win']} of {r['families']}", prob(w["extreme"][0]), prob(w["budget"][0]), ratio(r["quartiles"][1]) if r["quartiles"] else "--", res]) + r"\\"


COUNT_HEAD = [r" & & \multicolumn{4}{c}{tasks} & sign & families & \multicolumn{2}{c}{Wilcoxon $p$, a failure is} & median & \\", r"\cmidrule(lr){3-6}\cmidrule(lr){9-10}",
              r"gap & cost & all & won & lost & tied & $p$ & won & last & charged & ratio & result\\"]


def tab_counts(J, name, caption, label_, blocks):
    """Counts and tests, one line per gap and cost. blocks: [(title, comparisons, whether they decide)]."""
    rows, every, head, last = [], [r for _, rs, _ in blocks for r in rs], COUNT_HEAD, any(d for _, _, d in blocks)
    for i, (title_, rs, decides) in enumerate(blocks):
        rows += [band(title_, 11 + last, i == 0)] + [count_row(r, decides) for r in rs]
    if not last:
        head, rows = [h.replace(" & result", "").replace(" & median & ", " & median ") for h in head], [x.replace(r" & \\", r"\\") for x in rows]
    J.table(name, small_table(J.what + caption + COUNT_TEXT + ALONE + J.seconds_note(*every), label_, "llrrrrrrrrr" + "l" * last, head, rows))


def tab_primary(J):
    need = next(((r["need"], r["n"], r["family_need"], r["families"]) for V in J.V for r in V["rs"] if r["need"] and r["family_need"]), None)
    blocks = [(f"{upper(V['name'])} against {label(J.adam)}: the four tests", V["rs"], True) for V in J.V]
    for V in J.V:
        strict = list(V["strict"].values()) if S.stem(V["ours"]) == "grit" else []          # the matrix method already pays these rows
        also = [J.compare(V["ours"], J.adam, 1e-2, u) for u in ("reads", "seconds")] + strict + list(V["arithmetic"].values()) + [r for r in V["numpy"] or [] if r["unit"] == "seconds_numpy"]
        blocks.append((f"{upper(V['name'])} against {label(J.adam)}: comparisons that decide nothing", [r for r in also if r["n"]], False))
        blocks.append((f"{upper(V['name'])} against the fastest standard solver of each task: decides nothing, but tells what the tests at {GAP[1e-6]} are worth", [r for r in V["standard"].values() if r["n"]], False))
    tab_counts(J, "tab_rec_primary.tex", r"The eight tests: the two registered methods, each with its default rule, against tuned Adam. \emph{Better} needs "
               + (f"at least {need[0]} of {need[1]} tasks and {need[2]} of {need[3]} families won" if need else "a count of tasks and of families")
               + rf", a Wilcoxon probability below ${S.LEVEL:g}$ and a median ratio of at most ${S.RATIO:.2f}$. Strict: one more read for each row whose products of columns enter a matrix during its visit.",
               "tab:rec-primary", [b for b in blocks if b[1]])


def tab_settings(J):
    rows = []
    for i, V in enumerate(J.V):
        rows.append(band(upper(V["name"]), 5, i == 0))
        for name, rs, n in [("the test", V["rs"], J.count)] + [(tex(l).replace("1e-2/n", "$10^{-2}/n$").replace(" (no centring)", ""), rs, n) for l, _, rs, n in V["settings"]]:
            rows.append(" & ".join([name] + [wlt(r, n) + (f", {r['family_win']}/{r['families']}, " + (ratio(r["quartiles"][1]) if r["quartiles"] else "--") if r["n"] else "") for r in rs]) + r"\\")
            rows.append(" & ".join([r"\quad " + (f"{n} tasks; " if n != J.count else "") + "not solved"] + [f"{r['fails'][0]} ({r['fail_seeds'][0]}) / {r['fails'][1]} ({r['fail_seeds'][1]})" if r["n"] else "" for r in rs]) + r"\\")
            if rs is V["rs"]:
                rows += [" & ".join([rf"Adam {100 * (1 - f):.0f}\,\% cheaper"] + [wlt(r) + f", {r['family_win']}/{r['families']}, " + (ratio(r["quartiles"][1]) if r["quartiles"] else "--") if r["n"] else "--" for r in S.judge(e)]) + r"\\" for f, e in V["eased"].items()]
    left = {J.count - n for V in J.V for *_, n in V["settings"]} - {0}
    J.table("tab_rec_settings.tex", small_table(
        J.what + r"The tests again in the three other settings: tasks won--lost--tied against Adam, families won, median ratio. The test: ridge $1/n$, centred columns, tuned Adam. Second scaling: "
        r"columns divided by their root mean square, not centred. Bold: better, italic: worse, by the four conditions of the test. A verdict that changes from one setting to another "
        r"adds words to the sentences. Adam cheaper: every cost of Adam lowered, to see what would remain if a better tuning were found. Not solved: tasks on which our method / Adam does not arrive (in brackets: seeds that do not arrive, of ten for each task)."
        + (f" {S.NAMES[S.METRIC]} is not run on the {max(left)} largest tasks, because of the cost of its search." if left else "") + ALONE, "tab:rec-settings", "lllll", [" & ".join(["setting"] + [f"{gap(t)}, {UNIT[u]}" for t, u in S.PRIMARY]) + r"\\"], rows, 4))


def tab_sizes(J):
    rows, every = [], [r for V in J.V for r in V["rs"]]
    for i, V in enumerate(J.V):
        rows.append(band(upper(V["name"]), 11, i == 0))
        for r in V["rs"]:
            q = r["quartiles"] or (None,) * 3
            worst = ", ".join(f"{tex(S.title(p))} {ratio(v)}" for p, v in r["worst"][:5]) or "none lost"
            rows.append(" & ".join([gap(r["target"]), UNIT[r["unit"]], ratio(q[0]), ratio(q[1]), ratio(q[2]), mean(r["mean"]) + f" ({r['both_arrive']})",
                                    "--" if r["mean_family"][0] is None else f"[{fig(r['mean_family'][1])}, {fig(r['mean_family'][2])}]",
                                    str(r["lost25"]), str(r["lost2"]), f"{r['fail_seeds'][0]} / {r['fail_seeds'][1]}", worst]) + r"\\")
    J.table("tab_rec_sizes.tex", small_table(
        J.what + r"Size of the differences: ratios of the costs, our method over tuned Adam. Quartiles over all the tasks. Geometric mean where "
        r"both arrive (number of tasks in brackets), with bootstrap intervals at 95\,\% over the tasks, then over the families. Then: tasks lost by a factor above $1.25$ and above $2$, "
        r"seeds that do not arrive (ours / Adam), the five worst tasks." + ALONE + J.seconds_note(*every), "tab:rec-sizes", r"llrrrllrrr>{\raggedright\arraybackslash}p{3.4cm}",
        [r" & & \multicolumn{3}{c}{quartiles} & geometric mean & families & \multicolumn{2}{c}{lost by more than} & failing & \\", r"\cmidrule(lr){3-5}\cmidrule(lr){8-9}",
         r"gap & cost & 25\,\% & 50\,\% & 75\,\% & [95\,\%] & [95\,\%] & $1.25$ & $2$ & seeds & worst tasks\\"], rows))


def tab_groups(J, V):
    rs, name = V["rs"], V["name"]
    L, missing = [], [g for g in S.DECIDED if not any(rs[0]["groups"][(g, c)]["n"] for c in S.DECIDED[g])]
    for part in (S.DECIDED, S.DESCRIBED):
        L.append(band("Groups on which a decision is taken" if part is S.DECIDED else "Groups described only", 1 + 2 * len(rs), part is S.DECIDED))
        for g, cs in part.items():
            for c in cs:
                cells = [f"{tex(g) if g != 'D' else '$D$'}: {c}"]
                for r in rs:
                    v = r["groups"][(g, c)]
                    cells += [wlt(v), ratio(v["quartiles"][1]) if v["quartiles"] else "--"]
                if any(r["groups"][(g, c)]["n"] for r in rs):
                    L.append(" & ".join(cells) + r"\\")
    J.table(f"tab_rec_groups_{S.stem(V['ours'])}.tex", small_table(
        J.what + rf"The four tests by group of tasks declared in advance: tasks won--lost--tied by {name} against tuned Adam, and median ratio of the costs. Bold: better, italic: worse, by the sign test "
        r"inside the group with the correction of Holm over the 24 combinations of group, gap and cost at 5\,\%." + ALONE + (f" Not available: {', '.join(missing)}." if missing else "") + J.seconds_note(*rs),
        f"tab:rec-groups-{S.stem(V['ours'])}", "l" + "lr" * len(rs),
        [" & " + " & ".join(r"\multicolumn{2}{c}{" + f"{gap(r['target'])}, {UNIT[r['unit']]}" + "}" for r in rs) + r"\\",
         "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(rs))), "group" + " & count & median" * len(rs) + r"\\"], L, 4))


def tab_engines(J):
    """The tests of grit for the tasks of each of its two forms, when both run (stats.by_engine)."""
    blocks = [(upper(w), [r for r in rs if r["n"]], False) for V in J.V for w, rs in V["engines"]]
    if blocks:
        tab_counts(J, "tab_rec_engines.tex", rf"The four tests of {S.ROW} for the tasks of each of its two forms, {S.ENGINES['ramp']} and {S.ENGINES['quad']}; the sizes of the task ($n$, $d$, $K$) alone choose between them. "
                   rf"{S.NAMES['grit_ramp']}: the first form on the tasks of the second. Nothing is decided on this table.", "tab:rec-engines", blocks)


def tab_main(J, t):
    """The main table, one line per task (stats.main_table). A dash: the method does not arrive; empty: it was not run."""
    cols, lines = S.main_table(J.D, t, J.P, J.lam, J.adam, tuple(J.methods))
    heads = {**{S.NAMES[k]: v for k, v in HEAD.items()}, "tuned Adam": "Adam", "Point-SAGA": "PS", "SPDHG": "PD", "dual asc.": "DA", "SAGA": "SA", "standard": "std", "published": "pub"}
    scale, margin = {"reads": 1.0, "seconds": 1e3, "arithmetic": 1e-6}, {"reads": 0.0, "seconds": S.TIE_SECONDS, "arithmetic": 0.0}
    words = {"reads": "reads of the data", "seconds": "milliseconds", "arithmetic": r"$10^6$ mult."}
    blocks = [(u, [i for i, c in enumerate(cols) if c[0] == u]) for u in ("reads", "seconds", "arithmetic")]
    at, rule = 5, ""
    for _, b in blocks + [("", [0, 0])]:
        rule, at = rule + rf"\cmidrule(lr){{{at}-{at + len(b) - 1}}}", at + len(b)
    head = [" & & & & " + " & ".join(rf"\multicolumn{{{len(b)}}}{{c}}{{{words[u]}}}" for u, b in blocks) + r" & \multicolumn{2}{c}{memory, kB}\\", rule,
            "task & $n$ & $d$ & $K$ & " + " & ".join(heads.get(c[1], c[1]) for c in cols) + rf" & {heads.get(S.name_of(J.methods[0]), '')} & Adam\\", r"\midrule"]
    other = {x["engine"] for x in lines} - {"ramp", None}
    names = [collections.Counter(label(x["cells"][i]["method"]) for x in lines if x["cells"][i] and x["cells"][i]["v"] < INF) for i, c in enumerate(cols) if c[1] in ("standard", "published")]
    who = "; ".join(f"{w}: " + (", ".join(f"{m} {k}" for m, k in c.most_common()) or "none") for w, c in zip(("std", "pub"), names))
    caption = (rf"Every task, relative gap {GAP[t]}: median over ten seeds of the reads of the data, of the milliseconds in compiled code on one core and of all the multiplications, in millions; memory "
               rf"beyond the data ({S.ROW}: with its copy of the data in single precision; Adam: its smallest state). {''.join(f'{v}: {S.NAMES[k]}; ' for k, v in HEAD.items() if v != S.NAMES[k])}Adam: tuned for each task, gap and cost; PS, PD, DA, SA: "
               r"Point-SAGA, SPDHG, dual coordinate ascent and SAGA, tuned in the same way; std: the fastest standard solver of the task; pub: the fastest published row method as published. "
               r"A dash: the method does not arrive; empty: not run. Exponent: seeds that arrive when fewer than ten do. Bold: the smallest figure of a block, and for the times those within "
               rf"10\,\% of it. k: thousands, M: millions. The fastest on how many tasks, {who}."
               + (rf" {S.ROW} runs as {S.ENGINES['ramp']}" + (rf", on the tasks marked $\dagger$ as {', '.join(S.ENGINES.get(e, e) for e in sorted(other))}; the sizes choose." if other else " on every task.")))
    L = [r"{\tiny\setlength{\tabcolsep}{1.7pt}\setlength{\LTcapwidth}{\textwidth}", r"\begin{longtable}{@{}lrrr" + "r" * (len(cols) + 2) + r"@{}}",
         r"\caption{" + J.what + caption + r"}\label{tab:rec-main-" + WORD[t].lower() + r"}\\", r"\toprule", *head, r"\endfirsthead", r"\toprule", *head, r"\endhead", r"\bottomrule", r"\endlastfoot"]
    for x in lines:
        cells = [tex(S.title(x["problem"])[:24]) + r"$^\dagger$" * (x["engine"] in other), *(str(v or "") for v in x["size"])]
        for u, b in blocks:
            v = [x["cells"][i] for i in b]
            least = min([f["v"] for f in v if f] + [INF])
            for f in v:
                s = "" if f is None else "--" if f["v"] == INF else short(f["v"] * scale[u]) + (f"$^{{{f['k']}}}$" if f["n"] == 10 and f["k"] < 10 else "")
                cells.append(rf"\textbf{{\boldmath {s}}}" if s and f["v"] < INF and f["v"] <= least * math.exp(margin[u]) else s)
        L.append(" & ".join(cells + ([short(v / 1e3) for v in x["memory"]] if x["memory"] else ["", ""])) + r"\\")
    J.table(f"tab_rec_main_{WORD[t].lower()}.tex", L + [r"\end{longtable}}"])


def other_rows(J, ours, others, ranked=True):
    """One line per method: tasks solved, count and median ratio of ours against it, at both gaps and in both costs. ranked: those that solve most tasks first."""
    rows = []
    for m in others:
        rs = [J.compare(ours, m, t, u) for t, u in S.PRIMARY]
        if any(r["n"] for r in rs):
            c = [label(m)]
            for r in rs:
                c += [f"{r['b_arrives']}/{r['n']}", wlt(r), ratio(r["quartiles"][1])] if r["n"] else ["", "", ""]
            rows.append(((-rs[2]["b_arrives"] - rs[3]["b_arrives"], -rs[0]["b_arrives"]), " & ".join(c) + r"\\"))
    return [r for _, r in (sorted(rows) if ranked else rows)]


OTHER_HEAD = [" & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{GAP[t]}, {u}}}" for t, u in S.PRIMARY) + r"\\", "".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(4)),
              "method" + " & solved & count & ratio" * 4 + r"\\"]
OTHER_TEXT = (r" on the tasks of the test: tasks solved by the method over tasks run; tasks won--lost--tied by {0}; median ratio of the costs ({0} over the method). Seconds: compiled code on both sides, "
              r"scikit-learn as distributed; empty: no such figure.")


def tab_others(J, V):
    m, name, k = V["ours"], V["name"], J.kinds
    near = [x for x in k["rows"] + k["numpy"] if S.stem(x) in S.RELATIVES]
    blocks = [("Published row methods, as published", [x for x in k["rows"] if x not in near]), (f"The same in the metric of {S.LINEAR} (statistics of the columns charged)", k["metric"]),
              (f"Relatives of {S.ENGINES['quad']}", near)]
    rows = [x for i, (w, ms) in enumerate(blocks) if (r := other_rows(J, m, ms)) for x in [band(w, 13, i == 0)] + r]
    if rows:
        J.table(f"tab_rec_rivals_{S.stem(m)}.tex", small_table(J.what + f"{upper(name)} against the published methods that read one row or a few rows at a time, each one tuned for every task, gap and cost,"
                                                               + OTHER_TEXT.replace("{0}", name) + " Laplace propagation: run by our compiled code, nothing to tune; NIM: in numpy, reads only." * bool(near) + ALONE, f"tab:rec-rivals-{S.stem(m)}", r">{\raggedright\arraybackslash}p{3.6cm}" + "rlr" * 4, OTHER_HEAD, rows, 2))
    blocks = [("Adam", [J.adam] + k["adam"]), ("The other registered method", [x for x in J.methods if x != m]), ("Standard solvers", k["standard"]), ("Published methods, numpy: reads only", [x for x in k["numpy"] if x not in near])]
    rows = [x for i, (w, ms) in enumerate(blocks) if (r := other_rows(J, m, ms, w != "Adam")) for x in [band(w, 13, i == 0)] + r]
    rows.append(band("The best of all the others on each task, which no single method achieves", 13))
    for wide, w in ((False, "Adam, published methods; standard solvers in seconds"), (True, f"with the other registered method and {S.NAMES[S.METRIC]}")):
        os = [S.oracle(J.D, m, S.everyone(J.D, m, u, J.lam, J.adam, wide), t, u, J.P, J.lam) for t, u in S.PRIMARY]
        rows.append(" & ".join([w] + [f"\\multicolumn{{2}}{{l}}{{first on {o['first']} of {o['n']}}} & {ratio(o['median'])}" for o in os]) + r"\\")
    J.table(f"tab_rec_others_{S.stem(m)}.tex", small_table(J.what + f"{upper(name)} against the arms of Adam, the standard solvers and the other methods" + OTHER_TEXT.replace("{0}", name) + ALONE,
                                                           f"tab:rec-others-{S.stem(m)}", r">{\raggedright\arraybackslash}p{3.6cm}" + "rlr" * 4, OTHER_HEAD, rows, 2))


def tab_suites(J):
    """The other suites: described, never decided."""
    for suite, l in sorted({(S.suite_of(p), l) for p, l, _ in J.D.cells}):
        if l == "none" or (suite, l) == (J.suite, J.lam) or (suite, l) in {x[:2] for x in S.SETTINGS}:      # suite G without a ridge: accuracies, in the text of stats.py
            continue
        every = J.D.problems(suite, l)
        blocks = []
        for m in J.methods:
            for st in ("fresh", "opened"):
                P = [p for p in every if ((S.tasks().get(p) or {}).get("status") or "opened") == st]
                every_, w = [*S.PRIMARY, *((t, u) for t in S.SUITE_TARGETS.get(suite, ()) for u in ("reads", "seconds"))] if P else [], "problems never opened before" if st == "fresh" else "opened problems (development data)"
                for who, r in ((label(J.adam), [S.compare(J.D, m, J.adam, t, u, P, l) for t, u in every_]), (LABEL["adam_default"], [S.compare(J.D, m, "adam_default", t, u, P, l) for t, u in every_]),
                               ("the fastest standard solver of each problem", [S.best_of(J.D, m, S.kinds(J.D, l, J.adam)["standard"], t, u, P, l) for t, u in every_ if u == "seconds"])):
                    blocks.append((f"{upper(S.name_of(m))} against {who}, {w}", [x for x in r if x["n"]], False))
        blocks = [b for b in blocks if b[1]]
        if blocks:
            tab_counts(J, f"tab_rec_{suite}_{l}.tex", rf"Suite {tex(S.SUITE_NAMES.get(suite, suite))}, ridge \texttt{{{tex(l)}}}: the two registered methods; nothing is decided on this table.",
                       f"tab:rec-{suite}-{l}", blocks)


def numbers(J):
    L = []

    def macro(k, v):
        L.append(rf"\providecommand{{\{k}}}{{}}\renewcommand{{\{k}}}{{{v}}}")
    macro("RecLevel", f"{S.LEVEL:g}"); macro("RecNeed", S.threshold(J.count) or "--"); macro("RecFamiliesNeed", S.threshold(J.families) or "--")
    macro("RecTasks", J.count); macro("RecFamilies", J.families)
    macro("RecTasksOtherEngine", sum(S.engine_of(J.D, p) not in ("ramp", None) for p in J.P))
    for V in J.V:
        m = V["ours"]
        pre = "Rec" + MACRO.get(S.stem(m), S.stem(m).title().replace("_", ""))
        for r in V["rs"] + [x for x in V["numpy"] or [] if x["unit"] == "seconds_numpy"] + list(V["arithmetic"].values()) + [J.compare(m, J.adam, 1e-2, u) for u in ("reads", "seconds")]:
            s = WORD[r["target"]] + {"seconds_numpy": "SecondsNumpy"}.get(r["unit"], r["unit"].capitalize())
            q = r["quartiles"] or (None,) * 3
            for k, v in (("All", r["n"]), ("Won", r["win"]), ("WonAlone", r["win_alone"]), ("Lost", r["loss"]), ("Tied", r["tie"]), ("BothFail", r["both_fail"]), ("Undecided", r["undecided"]),
                         ("OursSolves", r["a_arrives"]), ("AdamSolves", r["b_arrives"]), ("OursFails", r["fails"][0]), ("AdamFails", r["fails"][1]), ("OursSeedsFail", r["fail_seeds"][0]), ("AdamSeedsFail", r["fail_seeds"][1]), ("AloneNeeds", fig(r["alone"][1])), ("Families", r["families"]), ("FamiliesWon", r["family_win"]),
                         ("SignP", prob(r["sign_p"])), ("WilcoxonP", prob(r["wilcoxon"]["extreme"][0])), ("WilcoxonBudgetP", prob(r["wilcoxon"]["budget"][0])), ("Median", ratio(q[1])),
                         ("QuartileLow", ratio(q[0])), ("QuartileHigh", ratio(q[2])), ("Mean", fig(r["mean"][0])), ("MeanLow", fig(r["mean"][1])), ("MeanHigh", fig(r["mean"][2])), ("MeanCount", r["both_arrive"]),
                         ("LostQuarter", r["lost25"]), ("LostTwice", r["lost2"]), ("WonSmallD", r["without"]["win"]), ("AllSmallD", r["without"]["n"]), *((("State", r["state"]),) if "state" in r else ())):
                macro(pre + k + s, v)
            if r["unit"] == "seconds" and r["rows"]:
                for w, x in zip(("One", "Ten", "Hundred"), S.share([x["break_even"] for x in r["rows"]], (1, 10, 100))):
                    macro(pre + "BreakEven" + w + s, f"{100 * x:.0f}")
        for r in [x for x in V["strict"].values()]:
            for k, v in (("Won", r["win"]), ("Lost", r["loss"]), ("Tied", r["tie"]), ("FamiliesWon", r["family_win"]), ("Median", ratio((r["quartiles"] or (None,) * 3)[1]))):
                macro(pre + k + WORD[r["target"]] + "Strict", v)
        for f, rs in V["eased"].items():
            for r in rs:
                for k, v in (("Won", r["win"]), ("Lost", r["loss"]), ("Tied", r["tie"]), ("FamiliesWon", r["family_win"]), ("Median", ratio((r["quartiles"] or (None,) * 3)[1]))):
                    macro(pre + k + WORD[r["target"]] + r["unit"].capitalize() + {0.9: "Tenth", 0.8: "Fifth"}[f], v)
        for t, u in S.PRIMARY:
            for wide in (False, True):
                o = S.oracle(J.D, m, S.everyone(J.D, m, u, J.lam, J.adam, wide), t, u, J.P, J.lam)
                w = ("Wide" if wide else "") + WORD[t] + u.capitalize()
                macro(pre + "First" + w, o["first"]); macro(pre + "FirstOf" + w, o["n"]); macro(pre + "FirstMedian" + w, ratio(o["median"]))
        for t in (1e-3, 1e-6):
            q = V["standard"][t]
            macro(pre + "StandardFaster" + WORD[t], q["loss"]); macro(pre + "StandardSlower" + WORD[t], q["win"]); macro(pre + "StandardOf" + WORD[t], q["n"])
            for u in ("reads", "seconds"):
                k = sorted(x[0] or INF for x in S.tuning_prices(J.D, m, t, J.P, J.lam, u).values())
                if k:
                    macro(pre + "TrialsMedian" + WORD[t] + u.capitalize(), fig(S.between(k, 0.5)).replace("fails", "more than all the draws")); macro(pre + "TrialsCount" + WORD[t] + u.capitalize(), len(k))
        text = tex(" ".join(V["sentences"]))
        macro(pre + "Verdict", re.sub(r"\b1e-(\d)(/n)?", lambda x: f"$10^{{-{x[1]}}}{x[2] or ''}$", text).replace("ridge 1/n", "ridge $1/n$").replace(" > ", " $>$ "))
    for m, v in S.usefulness(J.D, J.P, J.lam, J.methods, J.adam).items():
        if w := [x for x in v if x]:                   # held-out rows (Section 9): medians over the tasks, and the number of tasks
            pre = "RecHeld" + MACRO.get(S.stem(m), S.stem(m).title().replace("_", ""))
            macro(pre + "Tasks", len(w))
            for i, k in enumerate(("Reads", "Seconds", "Gap")):
                macro(pre + k, fig(S.between([x[i] for x in w], 0.5)).replace("fails", "--"))
    J.table("numbers_rec.tex", L)


# ------------------------------------------------------------------ figures
def frame(ax, letter, title_):
    ax.set_title(f"({letter}) {title_}", loc="left")
    ax.grid(True, which="major", color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def style(method):
    return STYLE.get(S.stem(method), (GREY, "-"))


def fig_ratios(J, t, name):
    """For each task the cost of a registered method over that of tuned Adam, sorted; reads on the left, seconds on the right. A failure of one side is a triangle at the bottom or at the top.
    Grey band: the ties in seconds. Dashed: the number of wins that the test needs: a method passes the sign test when its marks are below the line (the band) up to there."""
    f, axes = plt.subplots(1, 2, figsize=(6.5, 2.75), constrained_layout=True)
    for ax, u, l in zip(axes, ("reads", "seconds"), "ab"):
        rs = {m: next((r for V in J.V if V["ours"] == m for r in V["rs"] if (r["target"], r["unit"]) == (t, u)), None) or J.compare(m, J.adam, t, u) for m in J.methods}
        ok = [q["x"] for r in rs.values() for q in r["rows"] if abs(q["x"]) < INF]
        top = max([max(ok, default=0.0), math.log(2)]) + 0.25
        low = min([min(ok, default=0.0), -math.log(4)]) - 0.25
        N = max([r["n"] for r in rs.values()] + [1])
        if u == "seconds":
            ax.axhspan(-S.TIE_SECONDS, S.TIE_SECONDS, color="#dcdcdc", lw=0, zorder=0)
        ax.axhline(0, color=MUTED, lw=0.8, zorder=1)
        need = next((V["rs"][0]["need"] for V in J.V if V["rs"][0]["need"]), None)
        if need:
            ax.plot([need, need], [low - 0.12, 0], color=MUTED, lw=0.9, ls=(0, (6, 4)), zorder=1)
            ax.text(need, low, f" {need} wins needed", ha="left", va="bottom", fontsize=6.5, color=MUTED)
        marks = []
        for m in reversed(J.methods):
            x, (col, _), (mark, full) = sorted(q["x"] for q in rs[m]["rows"]), style(m), MARK.get(S.stem(m), ("s", True))
            for part, y, mk in ((-INF, low, "v"), (INF, top, "^"), (None, None, mark)):
                at = [(i + 1, v if y is None else y) for i, v in enumerate(x) if (v == part if y is not None else abs(v) < INF)]
                if at:
                    marks += at
                    ax.plot(*zip(*at), ls="none", marker=mk, ms=4.2 if y is None else 4.6, color=col, mfc=col if full else "white", mew=0.9, zorder=3, clip_on=False)
            r = rs[m]
            ax.plot([], [], ls="none", marker=mark, ms=4.6, color=col, mfc=col if full else "white", mew=0.9, label=f"{LABEL[S.stem(m)]}: {r['win']} won, {r['loss']} lost, {r['tie']} tied")
        ax.set_ylim(low - 0.12, top + 0.12)
        ax.set_xlim(0, N + 1)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        k = next(k for k in (1, 2, 3, 4, 5, 10, 20) if (top - low) / math.log(2) / k <= 8)
        ticks = [2.0 ** (k * j) for j in range(-40, 41) if low <= k * j * math.log(2) <= top]
        ax.set_yticks([math.log(v) for v in ticks])
        ax.set_yticklabels([f"{v:g}" if v >= 1 else f"1/{1 / v:g}" for v in ticks])
        ax.set_xlabel(f"the {N} tasks, sorted for each method")
        frame(ax, l, {"reads": "reads of the data", "seconds": "seconds, compiled code"}[u])
        h, n = ax.get_legend_handles_labels()
        box = ax.legend(h[::-1], n[::-1], loc="upper left", frameon=False, handletextpad=0.3, borderaxespad=0.1, labelspacing=0.3)
        f.canvas.draw()
        box, (y0, y1) = box.get_window_extent().transformed(ax.transData.inverted()), ax.get_ylim()
        if any(i <= box.x1 + 0.02 * N and v >= box.y0 - 0.02 * (y1 - y0) for i, v in marks):      # no mark under the legend: a free strip at the top
            ax.set_ylim(y0, y0 + (y1 - y0) / (1 - (y1 - box.y0) / (y1 - y0)))
    axes[0].set_ylabel("cost / cost of tuned Adam")
    J.save(f, name)


def step_line(ax, v, hi, lo, **k):
    """Share of the problems whose value is at most x, as a step line from lo to hi."""
    xs = [lo] + sorted(x for x in v if x < INF and x <= hi) + [hi]
    ys = S.share(v, xs)
    ax.step(xs, ys, where="post", **k)
    return ys[-1]


def limits(values):
    ok = [v for v in values if 0 < v < INF]
    return (min(ok) / 1.3, max(ok) * 1.3) if ok else (0.5, 100.0)


def log_axis(ax, lo, hi):
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    if hi / lo < 500:                                  # a short range: more labels than the powers of ten
        t = [m * 10.0 ** e for e in range(-6, 7) for m in ((1, 2, 5) if hi / lo < 60 else (1, 3)) if lo <= m * 10.0 ** e <= hi]
        ax.set_xticks(t)
        ax.set_xticklabels([f"{v:g}" for v in t])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def top_legend(f, axes, order=1):
    """One legend above the figure, with every name that a panel has."""
    seen = {}
    for ax in axes:
        for h, n in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(n, h)
    items = list(seen.items())[::order]
    f.legend([h for _, h in items], [n for n, _ in items], loc="lower center", ncol=min(len(items), 6), frameon=False, bbox_to_anchor=(0.5, 1.0), handlelength=2.8, columnspacing=1.4)


def fig_solved(J):
    f, axes = plt.subplots(2, 2, figsize=(6.5, 4.0), constrained_layout=True, sharey=True)
    ms = J.methods + [J.adam]
    for ax, (t, u), l in zip(axes.flat, S.PRIMARY, "abcd"):
        T = S.costs(J.D, ms, t, u, J.P, J.lam)
        lo, hi = limits(T.ravel())
        for j, m in enumerate(ms):
            step_line(ax, T[:, j], hi, lo, color=style(m)[0], ls=style(m)[1], lw=1.4, label=label(m))
        log_axis(ax, lo, hi)
        ax.set_ylim(0, 1.03)
        frame(ax, l, f"gap {GAP[t]}")
        ax.set_xlabel({"reads": "reads of the data", "seconds": "seconds"}[u])
    for ax in axes[:, 0]:
        ax.set_ylabel("share of tasks solved")
    top_legend(f, [axes[0, 0]])
    J.save(f, "fig_rec_solved.pdf")


def fig_source(J, suite="promise"):
    """Suite B (design, Section 3): share of the problems solved to the gap of the source, against reads and against seconds, the problems never opened before and the opened ones apart. One
    figure for each ridge; returns their names."""
    made, status = [], lambda p: (S.tasks().get(p) or {}).get("status") or "opened"
    for l in sorted({l for p, l, _ in J.D.cells if S.suite_of(p) == suite}):
        every = J.D.problems(suite, l)
        parts = [(w, P) for st, w in (("fresh", "never opened before"), ("opened", "opened")) if (P := [p for p in every if status(p) == st])]
        f, axes = plt.subplots(len(parts), 2, figsize=(6.5, 0.4 + 1.8 * len(parts)), constrained_layout=True, sharey=True, squeeze=False)
        for i, (w, P) in enumerate(parts):
            for ax, u, letter in zip(axes[i], ("reads", "seconds"), "abcd"[2 * i:]):
                ms = J.methods + [J.adam, "adam_default", "lbfgs:default" if u == "reads" else "own_lbfgs:default"]
                T = S.costs(J.D, ms, S.SUITE_TARGETS[suite][0], u, P, l)
                lo, hi = limits(T.ravel())
                for j, m in enumerate(ms):
                    if np_any(T[:, j]):
                        col, ls = (INK, (0, (4, 1.5, 1, 1.5))) if S.stem(m) == "adam_default" else style(m)
                        step_line(ax, T[:, j], hi, lo, color=col, ls=ls, lw=1.4, label="L-BFGS" if "lbfgs" in m else label(m))
                log_axis(ax, lo, hi)
                ax.set_ylim(0, 1.03)
                frame(ax, letter, f"{len(P)} problems, {w}")
                ax.set_xlabel({"reads": "reads of the data", "seconds": "seconds"}[u])
            axes[i, 0].set_ylabel("share solved")
        top_legend(f, axes.flat)
        made.append(f"{suite}_{l}")
        J.save(f, f"fig_rec_{made[-1]}.pdf")
    return made


def fig_profiles(J):
    """Every method that has a figure in the unit; the names of STYLE in colour, the others in grey."""
    f, axes = plt.subplots(2, 2, figsize=(6.5, 4.2), constrained_layout=True, sharey=True)
    empty = 0
    for ax, (t, u), l in zip(axes.flat, S.PRIMARY, "abcd"):
        ms = J.methods + S.everyone(J.D, J.methods[0], u, J.lam, J.adam)
        T = S.costs(J.D, ms, t, u, J.P, J.lam)
        keep = [j for j in range(len(ms)) if np_any(T[:, j])]
        if not keep:                                   # for instance no seconds yet
            log_axis(ax, 1.0, 2.0)
            ax.text(0.5, 0.5, "no result yet", transform=ax.transAxes, ha="center", va="center", color=GREY)
            frame(ax, l, f"gap {GAP[t]}, {UNIT[u]}")
            empty += 1
            continue
        ms, T = [ms[j] for j in keep], S.performance(T[:, keep])
        hi, grey = max(limits(T.ravel())[1], 2.0), [m for m in ms if S.stem(m) not in STYLE]
        for j in reversed(range(len(ms))):
            named = S.stem(ms[j]) in STYLE
            text = {"lbfgs": "L-BFGS", "own_lbfgs": "L-BFGS"}.get(S.stem(ms[j]), label(ms[j])) if named else "the others" if ms[j] == grey[-1] else None
            step_line(ax, T[:, j], hi, 1.0, color=style(ms[j])[0], ls=style(ms[j])[1], lw=1.4 if named else 0.6, zorder=3 if named else 1, label=text)
        log_axis(ax, 1.0, hi)
        ax.set_ylim(0, 1.03)
        frame(ax, l, f"gap {GAP[t]}, {UNIT[u]}, {len(ms)} methods")
    for ax in axes[1]:
        ax.set_xlabel("cost / smallest cost on the task")
    for ax in axes[:, 0]:
        ax.set_ylabel("share of tasks")
    if empty == 4:
        print("no method arrives anywhere: fig_rec_profiles.pdf not made")
        plt.close(f)
        return 0
    top_legend(f, axes.flat, -1)
    J.save(f, "fig_rec_profiles.pdf")
    return 4 - empty


def np_any(column):
    return any(v < INF for v in column)


def fig_heldout(J):
    """Where the accuracy on the held-out rows is within half a point of its final value for good: against reads, seconds and the gap (Section 9)."""
    looks = {"adam_default": (INK, (0, (4, 1.5, 1, 1.5))), "lbfgs": STYLE["lbfgs"]}
    got = S.usefulness(J.D, J.P, J.lam, J.methods, J.adam)
    n = len(got[J.methods[0]])
    shown = [k for k in got if n and all(got[k])]
    if len(shown) < 2:
        print("no held-out figures for two methods: fig_rec_heldout.pdf not made")
        return 0
    f, axes = plt.subplots(1, 3, figsize=(6.5, 2.1), constrained_layout=True, sharey=True)
    for i, (ax, text) in enumerate(zip(axes, ("reads of the data", "seconds", "relative gap reached"))):
        v = {k: [x[i] if i < 2 else -math.log10(max(x[i], 1e-12)) if x[0] < INF else INF for x in got[k]] for k in shown}
        every = [x for y in v.values() for x in y]
        lo, hi = limits(every) if i < 2 else (0, max([x for x in every if x < INF] + [3]) + 0.5)
        if i < 2:
            log_axis(ax, lo, hi)
        else:
            t = range(0, int(hi) + 1, 1 if hi < 6 else 3)
            ax.set_xlim(lo, hi)
            ax.set_xticks(t)
            ax.set_xticklabels([f"$10^{{{-x}}}$" if x else "1" for x in t])
            ax.axvline(3, color=MUTED, lw=0.8, ls=(0, (6, 4)))
        for k in shown:
            if any(x < INF for x in v[k]):
                col, ls = looks.get(k) or style(k)
                step_line(ax, v[k], hi, lo, color=col, ls=ls, lw=1.4, label="L-BFGS" if k == "lbfgs" else label(k))
        ax.set_ylim(0, 1.03)
        ax.set_xlabel(text)
        frame(ax, "abc"[i], S.plural(n) if i == 0 else "")
    axes[0].set_ylabel("share, final accuracy")
    top_legend(f, axes)
    J.save(f, "fig_rec_heldout.pdf")
    return n


def captions(J, held, profiles, sources=()):
    """fig_rec.tex: the figures with their captions."""
    pool = J.seconds_note(*[r for V in J.V for r in V["rs"]])
    marks = (r"one mark per task, sorted for each method; logarithmic scale. A triangle at the bottom (at the top): only our method (only Adam) arrives. On the line: equal, both fail, or undecided. "
             r"Grey band: times within 10\,\%, counted as ties. Dashed: the number of wins that the test needs.")
    C = [("ratios", rf"Cost of the two registered methods divided by the cost of tuned Adam to the relative gap {GAP[1e-3]}, (a) in reads of the data, (b) in seconds: " + marks + pool),
         ("ratios_six", rf"The same as Figure~\ref{{fig:rec-ratios}} at the relative gap {GAP[1e-6]}." + pool),
         ("solved", r"Share of the " + str(len(J.P)) + r" tasks solved, against reads of the data and against seconds." + pool)]
    if profiles:
        C.append(("profiles", r"Performance profiles (Dolan and Mor\'e) of all the methods that have the cost in question: share of the tasks on which the cost of a method is at most a given multiple of the smallest "
                  r"cost. The height at $1$ is the share of the tasks on which the method is the best. Seconds: compiled code, scikit-learn as distributed." + pool))
    if held:
        C.append(("heldout", r"Accuracy on the held-out rows, " + str(held) + r" problems: share of the tasks on which it is within half a point of its final value and stays there, "
                  r"(a) against reads of the data, (b) against seconds, (c) against the relative gap of the training loss at that moment (dashed: $10^{-3}$). Tuned Adam: the best, on each "
                  r"problem, of the configurations chosen for the gaps and costs of the test."))
    C += [(k, rf"Suite {tex(S.SUITE_NAMES[k.split('_')[0]])}, ridge \texttt{{{tex(k.split('_')[1])}}}: share of the problems solved to the gap that the source asks for, against reads of the data and against "
              r"seconds; the problems that the study had opened before the freeze are development data. Described, nothing is decided." + pool) for k in sources]
    J.table("fig_rec.tex", [x for k, c in C for x in (r"\begin{figure}[htbp]\centering", rf"\includegraphics[width=\linewidth]{{fig_rec_{k}}}",
                                                      r"\caption{" + J.what + c + rf"}}\label{{fig:rec-{k.replace('_', '-')}}}", r"\end{figure}")])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    S.arguments(ap)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if S.not_the_test(a) and not a.out:
        ap.error("development data, rehearsals and the other suites alone are not written in the folder of the report: give --out")
    a.out = a.out or str(REPORT)
    J = Job(a)
    numbers(J)
    tab_primary(J)
    tab_settings(J)
    tab_sizes(J)
    for V in J.V:
        tab_groups(J, V)
        tab_others(J, V)
    tab_engines(J)
    for t in (1e-3, 1e-6):
        tab_main(J, t)
    if not J.bench:
        tab_suites(J)
    fig_ratios(J, 1e-3, "fig_rec_ratios.pdf")
    fig_ratios(J, 1e-6, "fig_rec_ratios_six.pdf")
    fig_solved(J)
    profiles = fig_profiles(J)
    captions(J, fig_heldout(J), profiles, () if J.bench else fig_source(J))
    for V in J.V:
        print(f"\nWhat Section 6 of the design allows for {V['name']}{' (NOT THE TEST: it means nothing)' if J.what else ''}:", *["  " + s for s in V["sentences"]], *["  next to it: " + s for s in V["facts"]], *["  missing: " + s for s in V["missing"]], sep="\n")


if __name__ == "__main__":
    main()
