#!/usr/bin/env python3
"""Tables and figures of the test on recognized benchmarks, from the result files only (stats.py reads and computes; nothing is typed here).

  python3 adam/recognized/figures.py [--out DIR] [SOURCE and options of stats.py] [--methods m1,m2,...] [--name CT-Adam]
      SOURCE: --results DIR (default adam/results/recognized), or --bench --evaluator DIR1,DIR2 (development cells: an --out folder is then required)
      --methods: the methods of the profiles and of the table of methods (default: all those that were run)

Written in --out (default paper/adam/report, figures in its folder figs/); macro of the report used: \\OurMethod. "Design": see stats.py.
  numbers_rec.tex             macros \\Rec<What><Gap><Cost> (Gap: Three, Six; Cost: Reads, Seconds, SecondsNumpy, Arithmetic), \\RecVerdict
  tab_rec_primary.tex         the four tests, then the counts that decide nothing (gap 1e-2, arithmetic, numpy)      (design, Sections 5 and 6)
  tab_rec_sizes.tex           quartiles, geometric means with intervals, worst tasks, failing seeds                  (Section 6)
  tab_rec_groups.tex          the four tests by declared group                                                       (Section 7)
  tab_rec_reads.tex           every task: reads and arithmetic            tab_rec_seconds.tex    every task: seconds, four columns, and numpy (8.3)
  tab_rec_methods.tex         every method against ours, and the oracle   tab_rec_<suite>_<lam>.tex    the other suites and settings
  fig_rec.tex                 the figures with their captions
  fig_rec_ratios.pdf          cost ratio task by task                     fig_rec_solved.pdf     share of tasks solved, method and Adam
  fig_rec_profiles.pdf        performance profiles of all the methods     fig_rec_heldout.pdf    when the held-out accuracy stops changing (9)
Colours, fonts and sizes: those of paper/adam/report/figs/make_fig_f2.py; the line styles differ too, so that the figures can be read in grey.
"""
import argparse, logging, math, re, sys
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
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
STYLE = {"ours": (BLUE, "-"), "adam": (ORANGE, (0, (5, 2)))}                                       # a colour belongs to a method in every figure
EXTRA = {"lbfgs": (AQUA, (0, (1, 1.2))), "saga": (VIOLET, (0, (4, 1.5, 1, 1.5)))}                  # named in the profiles; all the others in grey
GAP = {1e-2: "$10^{-2}$", 1e-3: "$10^{-3}$", 1e-6: "$10^{-6}$", 1e-9: "$10^{-9}$"}
WORD = {1e-3: "Three", 1e-6: "Six"}
UNIT = {"reads": "reads", "rows": "rows only", "arithmetic": "arithmetic", "seconds": "seconds", "seconds_numpy": "seconds (numpy)"}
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


def power(x):
    m, e = f"{x:.1e}".split("e")
    return f"${m}\\cdot10^{{{int(e)}}}$"


def prob(p):
    return f"{p:.2f}" if p >= 0.1 else f"{p:.3f}" if p >= 1e-3 else power(p)


def ratio(x):
    return "--" if x is None else "$0$" if x == 0 else r"$\infty$" if x == INF else fig(x)


def mean(m):
    return "--" if m[0] is None else f"{fig(m[0])} [{fig(m[1])}, {fig(m[2])}]"


def short(method):
    """Name printed for a method: that of the report (roster.py) when it has one."""
    try:
        import roster
        names = {k: v["short"] for k, v in roster.ROSTER.items()}
    except ImportError:
        names = {}
    out = []
    for m in method.split(","):
        base, _, d = m.partition(":")
        out.append(names.get(base, tex(base)) + (" (default)" if d else ""))
    return ", ".join(out)


class Job:
    """What is compared, and the folder where it is written."""

    def __init__(self, a):
        self.D, self.P, self.ours, self.adam, self.count, self.families = S.source(a)
        self.lam, self.name, self.bench, self.suite = a.lam, a.name, a.bench, a.suite
        self.V = S.everything(self.D, self.ours, self.adam, self.P, self.lam, self.count, self.families, not a.bench)
        self.rs = self.V["rs"]
        self.out = Path(a.out)
        self.figs = self.out / "figs"
        self.figs.mkdir(parents=True, exist_ok=True)
        skip = set(self.ours.split(",")) | set(self.adam.split(","))
        default = [m for m in self.D.methods(self.lam) if m.partition(":")[0] != self.ours.partition(":")[0]]
        self.others = [m for m in (a.methods.split(",") if a.methods else default) if m and m not in skip]
        self.standard = [m for m in self.others if m.startswith("sklearn_")]
        self.published = [m for m in self.others if m not in self.standard and not m.startswith("adam_")]
        self.what = "Development result. " if a.bench else ""

    def seconds_note(self, *rs):
        how = set().union(*[r["how"] for r in rs if r["unit"].startswith("seconds")] or [set()])
        return " Seconds measured while other runs shared the machine: indicative." if "pool" in how else ""

    def same_code(self, m, unit):
        """The unit in which ours and m are compared fairly: numpy seconds on both sides when m has no compiled code (the published methods; and the
        groups of methods, where scikit-learn keeps its own seconds). Our compiled code meets the compiled Adam and scikit-learn only."""
        comp = "," not in m and (m.startswith("sklearn_") or any(k[2] == m.replace(":default", "") + "_compiled" + (":default" if ":" in m else "") for k in self.D.cells))
        return "seconds_numpy" if unit == "seconds" and not comp and m != self.ours else unit

    def table(self, name, body):
        (self.out / name).write_text("% Generated by adam/recognized/figures.py: do not edit.\n" + "\n".join(body) + "\n")
        print("wrote", name)

    def save(self, f, name):
        f.savefig(self.figs / name, metadata={"CreationDate": None}, bbox_inches="tight")
        plt.close(f)
        print("wrote figs/" + name)


# ------------------------------------------------------------------ tables
def small_table(caption, label, columns, head, rows, sep=3):
    return [r"\begin{table}[htbp]", r"\caption{" + caption + r"}\label{" + label + "}", r"\centering\scriptsize\setlength{\tabcolsep}{" + str(sep) + "pt}",
            r"\begin{tabular}{@{}" + columns + r"@{}}", r"\toprule", *head, r"\midrule", *rows, r"\bottomrule", r"\end{tabular}", r"\end{table}"]


COUNT_TEXT = (r" A task is won when \OurMethod{} needs less (in seconds: by more than 10\,\%), or arrives when Adam does not (number in brackets); a tie: equal, or both fail. "
              r"Families: tasks made from the same raw data count once, by their median ratio. Wilcoxon: signed ranks over the families; a failure has the last rank (the "
              r"probability that decides), or is charged the whole of its runs. Median: of the ratios (\OurMethod{} over Adam), failures included.")


def tab_counts(J, rs, name, caption, label, lines=()):
    """Counts and tests, one line per gap and cost; `lines`: comparisons printed below, which decide nothing."""
    def row(r):
        w, st = r["wilcoxon"], r.get("state")
        res = "" if r in lines or st is None else {"open": "no difference shown", "worse": "Adam is better"}.get(st, st)
        return " & ".join([gap(r["target"]), UNIT[r["unit"]], str(r["n"]), f"{r['win']} ({r['win_alone']})", str(r["loss"]), str(r["tie"]), prob(r["sign_p"]),
                           f"{r['family_win']} of {r['families']}", prob(w["extreme"][0]), prob(w["budget"][0]), ratio(r["quartiles"][1]) if r["quartiles"] else "--", res]) + r"\\"
    head = [r" & & \multicolumn{4}{c}{tasks} & sign & families & \multicolumn{2}{c}{Wilcoxon $p$, a failure is} & median & \\", r"\cmidrule(lr){3-6}\cmidrule(lr){9-10}",
            r"gap & cost & all & won & lost & tied & $p$ & won & last & charged & ratio & result\\"]
    rows = [row(r) for r in rs] + ([r"\midrule"] + [row(r) for r in lines] if lines else [])
    J.table(name, small_table(caption + COUNT_TEXT + J.seconds_note(*rs, *lines), label, "llrrrrrrrrrl", head, rows))


def tab_sizes(J, rs):
    rows = []
    for r in rs:
        q = r["quartiles"] or (None,) * 3
        worst = ", ".join(f"{tex(S.title(p))} {ratio(v)}" for p, v in r["worst"][:5]) or "none lost"
        rows.append(" & ".join([gap(r["target"]), UNIT[r["unit"]], ratio(q[0]), ratio(q[1]), ratio(q[2]), mean(r["mean"]) + f" ({r['both_arrive']})",
                                "--" if r["mean_family"][0] is None else f"[{fig(r['mean_family'][1])}, {fig(r['mean_family'][2])}]",
                                str(r["lost25"]), str(r["lost2"]), f"{r['fail_seeds'][0]} / {r['fail_seeds'][1]}", worst]) + r"\\")
    J.table("tab_rec_sizes.tex", small_table(
        J.what + r"Size of the differences: ratios of the costs, \OurMethod{} over tuned Adam. Quartiles over all the tasks ($0$: only \OurMethod{} arrives; $\infty$: only Adam). Geometric mean where "
        r"both arrive (number of tasks in brackets), with bootstrap intervals at 95\,\% over the tasks, then over the families. Then: tasks lost by a factor above $1.25$ and above $2$, "
        r"seeds that do not arrive (\OurMethod{} / Adam), the five worst tasks." + J.seconds_note(*rs), "tab:rec-sizes", r"llrrrllrrr>{\raggedright\arraybackslash}p{3.4cm}",
        [r" & & \multicolumn{3}{c}{quartiles} & geometric mean & families & \multicolumn{2}{c}{lost by more than} & failing & \\", r"\cmidrule(lr){3-5}\cmidrule(lr){8-9}",
         r"gap & cost & 25\,\% & 50\,\% & 75\,\% & [95\,\%] & [95\,\%] & $1.25$ & $2$ & seeds & worst tasks\\"], rows))


def tab_groups(J, rs):
    L, missing = [], [g for g in S.DECIDED if not any(rs[0]["groups"][(g, c)]["n"] for c in S.DECIDED[g])]
    for part in (S.DECIDED, S.DESCRIBED):
        L.append(r"\multicolumn{" + str(1 + 2 * len(rs)) + r"}{@{}l}{\emph{" + ("Groups on which a decision is taken" if part is S.DECIDED else "Groups described only") + r"}}\\")
        for g, cs in part.items():
            for c in cs:
                cells = [f"{tex(g) if g not in ('D', 'n/D') else '$' + g + '$'}: {c}"]
                for r in rs:
                    v = r["groups"][(g, c)]
                    t = f"{v['win']}--{v['loss']}--{v['tie']}" if v["n"] else "--"
                    cells += [{"better": rf"\textbf{{{t}}}", "worse": rf"\emph{{{t}}}"}.get(v.get("state"), t), ratio(v["quartiles"][1]) if v["quartiles"] else "--"]
                if any(r["groups"][(g, c)]["n"] for r in rs):
                    L.append(" & ".join(cells) + r"\\")
        L.append(r"\addlinespace[3pt]")
    J.table("tab_rec_groups.tex", small_table(
        J.what + r"The four tests by group of tasks declared in advance: tasks won--lost--tied by \OurMethod{}, and median ratio of the costs. Bold: better, italic: worse, by the sign test inside the "
        r"group with the correction of Holm over the 24 combinations of group, gap and cost at 5\,\%." + (f" Not available: {', '.join(missing)}." if missing else "") + J.seconds_note(*rs), "tab:rec-groups", "l" + "lr" * len(rs),
        [" & " + " & ".join(r"\multicolumn{2}{c}{" + f"{gap(r['target'])}, {UNIT[r['unit']]}" + "}" for r in rs) + r"\\",
         "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(rs))), "group" + " & count & median" * len(rs) + r"\\"], L[:-1], 4))


def tab_tasks(J, name, caption, label, blocks):
    """One line per task. blocks: [(title, [(column, method, target, unit)], margin of a tie)]; the smallest figure of a block is in bold."""
    head = [" & & & & " + " & ".join(rf"\multicolumn{{{len(c)}}}{{c}}{{{t}}}" for t, c, _ in blocks) + r"\\",
            r"task & $n$ & $d$ & $K$ & " + " & ".join(x[0] for _, c, _ in blocks for x in c) + r"\\", r"\midrule"]
    L = [r"{\scriptsize\setlength{\tabcolsep}{2.2pt}", r"\begin{longtable}{@{}lrrr" + "".join("r" * len(c) for _, c, _ in blocks) + r"@{}}",
         r"\caption{" + J.what + caption + r"}\label{" + label + r"}\\", r"\toprule", *head, r"\endfirsthead", r"\toprule", *head, r"\endhead", r"\bottomrule", r"\endlastfoot"]
    for p in sorted(J.P, key=lambda p: S.title(p).lower()):
        n, d, K = S.size(J.D, p)
        cells = [tex(S.title(p)), str(n or "--"), str(d or "--"), str(K or "--")]
        for _, cols, margin in blocks:
            v = [J.D.value(p, J.lam, m, t, u) if m else None for _, m, t, u in cols]
            least = min([x["v"] for x in v if x] + [INF])
            for x in v:
                t = "--" if x is None else fig(x["v"]) + (f" ({x['k']})" if x["n"] == 10 and x["k"] < 10 and x["v"] < INF else "")
                cells.append(rf"\textbf{{\boldmath {t}}}" if x and x["v"] < INF and x["v"] <= least * math.exp(margin) else t)
        L.append(" & ".join(cells) + r"\\")
    J.table(name, L + [r"\end{longtable}}"])


def tab_methods(J):
    rows = []
    for m in [J.ours, J.adam] + J.others:
        c = [r"\OurMethod{} (default)" if m == J.ours and m.endswith(":default") else r"\OurMethod{}" if m == J.ours else "tuned Adam" if m == J.adam else short(m)]
        key = []
        for t, u in S.PRIMARY:
            r = S.compare(J.D, J.ours, m, t, J.same_code(m, u), J.P, J.lam)
            c += [f"{r['b_arrives']}/{r['n']}"] if u == "reads" else []
            c += ["", ""] if m == J.ours else [f"{r['win']}--{r['loss']}--{r['tie']}", ratio(r["quartiles"][1]) if r["quartiles"] else "--"]
            key.append(-r["b_arrives"])
        rows.append((0 if m == J.ours else 1 if m == J.adam else 2, key[2], key[0], c))
    rows = [" & ".join(c) + r"\\" for *_, c in sorted(rows, key=lambda x: x[:3])]
    if J.others:
        c = ["best of all the others"]
        for t, u in S.PRIMARY:
            r = S.compare(J.D, J.ours, ",".join([J.adam] + J.others), t, J.same_code(",", u), J.P, J.lam)
            c += ([f"{r['b_arrives']}/{r['n']}"] if u == "reads" else []) + [f"{r['win']}--{r['loss']}--{r['tie']}", ratio(r["quartiles"][1]) if r["quartiles"] else "--"]
        rows += [r"\midrule", " & ".join(c) + r"\\"]
    J.table("tab_rec_methods.tex", small_table(
        J.what + r"\OurMethod{} against each method on the " + str(len(J.P)) + r" tasks: tasks solved over tasks run; tasks won--lost--tied by \OurMethod{}; median ratio of the "
        r"costs (\OurMethod{} over the method; $0$: the method does not arrive). Last line: against the best of the others on each task, which no single method achieves. "
        r"Seconds: compiled code on both sides for tuned Adam, our compiled code against scikit-learn, numpy on both sides for the other methods and for the last line." + J.seconds_note(*J.rs),
        "tab:rec-methods", "l" + "rlrlr" * 2, [r" & \multicolumn{5}{c}{gap $10^{-3}$} & \multicolumn{5}{c}{gap $10^{-6}$}\\", r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}",
                                              r" & & \multicolumn{2}{c}{reads} & \multicolumn{2}{c}{seconds}" * 2 + r"\\", r"method" + r" & solved & count & ratio & count & ratio" * 2 + r"\\"], rows))


def numbers(J):
    L = []

    def macro(k, v):
        L.append(rf"\providecommand{{\{k}}}{{}}\renewcommand{{\{k}}}{{{v}}}")
    for r in J.rs + J.V["numpy"][1::2] + list(J.V["arithmetic"].values()):
        s = WORD[r["target"]] + {"seconds_numpy": "SecondsNumpy"}.get(r["unit"], r["unit"].capitalize())
        q = r["quartiles"] or (None,) * 3
        for k, v in (("All", r["n"]), ("Won", r["win"]), ("WonAlone", r["win_alone"]), ("Lost", r["loss"]), ("Tied", r["tie"]), ("BothFail", r["both_fail"]),
                     ("OursSolves", r["a_arrives"]), ("AdamSolves", r["b_arrives"]), ("Families", r["families"]), ("FamiliesWon", r["family_win"]), ("SignP", prob(r["sign_p"])),
                     ("WilcoxonP", prob(r["wilcoxon"]["extreme"][0])), ("WilcoxonBudgetP", prob(r["wilcoxon"]["budget"][0])), ("Median", ratio(q[1])), ("QuartileLow", ratio(q[0])),
                     ("QuartileHigh", ratio(q[2])), ("Mean", fig(r["mean"][0])), ("MeanLow", fig(r["mean"][1])), ("MeanHigh", fig(r["mean"][2])), ("MeanCount", r["both_arrive"]),
                     ("LostQuarter", r["lost25"]), ("LostTwice", r["lost2"]), ("WonSmallD", r["without"]["win"]), ("AllSmallD", r["without"]["n"]),
                     *((("SignHolm", prob(r["sign_holm"])), ("Need", r["need"] or "--"), ("FamiliesNeed", r["family_need"] or "--"), ("State", r["state"])) if "state" in r else ())):
            macro("Rec" + k + s, v)
        if r["unit"] == "seconds" and r["rows"]:
            for w, x in zip(("One", "Ten", "Hundred"), S.share([x["break_even"] for x in r["rows"]], (1, 10, 100))):
                macro("RecBreakEven" + w + s, f"{100 * x:.0f}")
    for t, u in S.PRIMARY:
        if J.others:
            win, med, n = S.first_of_all(J.D, J.ours, [J.adam] + J.others, t, J.same_code(",", u), J.P, J.lam)
            macro("RecFirst" + WORD[t] + u.capitalize(), win); macro("RecFirstOf" + WORD[t] + u.capitalize(), n); macro("RecFirstMedian" + WORD[t] + u.capitalize(), ratio(med))
    for t in (1e-3, 1e-6):
        k = sorted(x[0] or INF for x in S.tuning_prices(J.D, J.ours, t, J.P, J.lam).values())
        if k:
            macro("RecTrialsMedian" + WORD[t], ratio(S.between(k, 0.5))); macro("RecTrialsCount" + WORD[t], len(k))
    text = tex(" ".join(J.V["sentences"]))
    macro("RecVerdict", re.sub(r"(?<![\d.])(0\.001|1e-06)\b", lambda m: {"0.001": "$10^{-3}$", "1e-06": "$10^{-6}$"}[m[0]], text).replace("ridge 1/n", "ridge $1/n$").replace(" > ", " $>$ "))
    J.table("numbers_rec.tex", L)


# ------------------------------------------------------------------ figures
def frame(ax, letter, title_):
    ax.set_title(f"({letter}) {title_}", loc="left")
    ax.grid(True, which="major", color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def fig_ratios(J, rs):
    """One dot per problem, sorted; a failure of one side is a triangle on the border of the panel."""
    f, axes = plt.subplots(2, 2, figsize=(6.5, 4.0), constrained_layout=True)
    for ax, r, l in zip(axes.flat, rs, "abcd"):
        x = sorted(q["x"] for q in r["rows"])
        ok = [v for v in x if abs(v) < INF]
        top = max([abs(v) for v in ok] + [math.log(4)]) * 1.15
        margin = S.TIE_SECONDS if r["unit"] == "seconds" else 0.0
        for i, v in enumerate(x):
            col = BLUE if v < -margin else ORANGE if v > margin else MUTED
            y = max(-top, min(top, v))
            mark = "v" if v == -INF else "^" if v == INF else "o"
            ax.plot([i, i], [0, y], color=col, lw=0.7, zorder=2)
            ax.plot([i], [y], marker=mark, ms=3.6, color=col, mfc=col if v < 0 else "white", mew=0.9, zorder=3, clip_on=False)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_ylim(-top, 1.25 * top)                  # room for the line of text
        k = next(k for k in (1, 2, 3, 5, 10, 20) if top / math.log(2) / k <= 4.5)
        t = [2.0 ** (k * j) for j in range(-5, 6) if abs(k * j * math.log(2)) <= top]
        ax.set_yticks([math.log(v) for v in t])
        ax.set_yticklabels([f"{v:g}" if v >= 1 else f"1/{1 / v:g}" for v in t])
        ax.set_xticks([])
        frame(ax, l, f"gap {gap(r['target'])}, {UNIT[r['unit']]}")
        ax.text(0.03, 0.97, f"{J.name} wins {r['win']}, Adam {r['loss']}, of {r['n']}", transform=ax.transAxes, va="top", fontsize=7.5)
    for ax in axes[1]:
        ax.set_xlabel("tasks, sorted by ratio")
    for ax in axes[:, 0]:
        ax.set_ylabel(f"cost of {J.name} / cost of Adam")
    J.save(f, "fig_rec_ratios.pdf")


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


def top_legend(f, ax, order=1):
    h, n = ax.get_legend_handles_labels()
    f.legend(h[::order], n[::order], loc="lower center", ncol=len(n), frameon=False, bbox_to_anchor=(0.5, 1.0), handlelength=2.6)


def fig_solved(J):
    f, axes = plt.subplots(2, 2, figsize=(6.5, 4.0), constrained_layout=True, sharey=True)
    for ax, (t, u), l in zip(axes.flat, S.PRIMARY, "abcd"):
        T = S.costs(J.D, [J.ours, J.adam], t, u, J.P, J.lam)
        lo, hi = limits(T.ravel())
        for j, (k, name) in enumerate((("ours", J.name), ("adam", "tuned Adam"))):
            step_line(ax, T[:, j], hi, lo, color=STYLE[k][0], ls=STYLE[k][1], lw=1.4, label=name)
        log_axis(ax, lo, hi)
        ax.set_ylim(0, 1.03)
        frame(ax, l, f"gap {GAP[t]}")
        ax.set_xlabel({"reads": "reads of the data", "seconds": "seconds"}[u])
    for ax in axes[:, 0]:
        ax.set_ylabel("share of tasks solved")
    top_legend(f, axes[0, 0])
    J.save(f, "fig_rec_solved.pdf")


def fig_profiles(J):
    ms = [J.ours, J.adam] + J.others
    f, axes = plt.subplots(2, 2, figsize=(6.5, 4.0), constrained_layout=True, sharey=True)
    for ax, (t, u), l in zip(axes.flat, S.PRIMARY, "abcd"):
        T = S.performance(S.costs(J.D, ms, t, J.same_code(",", u), J.P, J.lam))
        hi, first = max(limits(T.ravel())[1], 2.0), True
        for j in reversed(range(len(ms))):
            base = ms[j].partition(":")[0]
            col, ls = STYLE["ours"] if j == 0 else STYLE["adam"] if j == 1 else EXTRA.get(base, ("#b5b5b5", "-"))
            named = j < 2 or base in EXTRA
            label = J.name if j == 0 else "tuned Adam" if j == 1 else short(ms[j]).replace("\\", "") if named else f"{sum(m.partition(':')[0] not in EXTRA for m in J.others)} others" if first else None
            first = first and named
            step_line(ax, T[:, j], hi, 1.0, color=col, ls=ls, lw=1.4 if named else 0.6, zorder=3 if named else 1, label=label)
        log_axis(ax, 1.0, hi)
        ax.set_ylim(0, 1.03)
        frame(ax, l, f"gap {GAP[t]}, {UNIT[J.same_code(',', u)]}")
    for ax in axes[1]:
        ax.set_xlabel("cost / smallest cost on the task")
    for ax in axes[:, 0]:
        ax.set_ylabel("share of tasks")
    top_legend(f, axes[0, 0], -1)
    J.save(f, "fig_rec_profiles.pdf")


HELD = (("ours", "ours", BLUE, "-"), ("adam", "tuned Adam", ORANGE, (0, (5, 2))), ("adam_default", "Adam, default step", MUTED, (0, (4, 1.5, 1, 1.5))),
        ("lbfgs", "L-BFGS", *EXTRA["lbfgs"]))


def fig_heldout(J):
    """Where the accuracy on the held-out rows is within half a point of its final value for good: against reads, seconds and the gap (Section 9)."""
    names = {"ours": [J.ours], "adam": J.adam.split(","), "adam_default": ["adam_default", "adam_default:default"], "lbfgs": ["lbfgs:default", "lbfgs"]}
    got = {k: [] for k in names}
    for p in J.P:
        g = S.settled(S.held_runs(J.D, p, J.lam, sum(names.values(), [])))
        if J.ours in g:
            for k, ms in names.items():
                v = [(g[m][0], g[m][1] * (S.pace(J.D, p, J.lam, m) or INF), g[m][2]) for m in ms if m in g]
                got[k].append(min(v) if v else None)
    n = len(got["ours"])
    shown = [h for h in HELD if n and all(got[h[0]])]
    if len(shown) < 2:
        print("no held-out figures for two methods: fig_rec_heldout.pdf not made")
        return 0
    f, axes = plt.subplots(1, 3, figsize=(6.5, 2.1), constrained_layout=True, sharey=True)
    for i, (ax, label) in enumerate(zip(axes, ("reads of the data", "seconds", "relative gap reached"))):
        v = {h[0]: [x[i] if i < 2 else -math.log10(max(x[i], 1e-12)) if x[0] < INF else INF for x in got[h[0]]] for h in shown}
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
        for k, name, col, ls in shown:
            if any(x < INF for x in v[k]):
                step_line(ax, v[k], hi, lo, color=col, ls=ls, lw=1.4, label=J.name if k == "ours" else name)
        ax.set_ylim(0, 1.03)
        ax.set_xlabel(label)
        frame(ax, "abc"[i], f"{n} tasks" if i == 0 else "")
    axes[0].set_ylabel("share, final accuracy")
    top_legend(f, axes[0])
    J.save(f, "fig_rec_heldout.pdf")
    return n


def captions(J, rs, held):
    """fig_rec.tex: the figures with their captions."""
    pool = J.seconds_note(*rs)
    C = [("ratios", r"Cost of \OurMethod{} divided by the cost of Adam, one mark per task, sorted; logarithmic scale. Full marks: won by \OurMethod{}; open marks: lost; grey: tied. "
          r"A triangle on the lower (upper) border: Adam (\OurMethod{}) does not arrive. On the line: equal, or both fail." + pool),
         ("solved", r"Share of the " + str(len(J.P)) + r" tasks solved, against reads of the data and against seconds, for \OurMethod{} and Adam." + pool),
         ("profiles", r"Performance profiles (Dolan and Mor\'e) of all the methods: share of the tasks on which the cost of a method is at most a given multiple of the smallest "
          r"cost. The height at $1$ is the share of the tasks on which the method is the best. Seconds: numpy code for every method, scikit-learn as distributed." + pool)]
    if held:
        C.append(("heldout", r"Accuracy on the held-out rows, " + str(held) + r" problems: share of the tasks on which it is within half a point of its final value and stays there, "
                  r"(a) against reads of the data, (b) against seconds, (c) against the relative gap of the training loss at that moment (dashed: $10^{-3}$)."))
    J.table("fig_rec.tex", [x for k, c in C for x in (r"\begin{figure}[htbp]\centering", rf"\includegraphics[width=\linewidth]{{fig_rec_{k}}}",
                                                      r"\caption{" + J.what + c + rf"}}\label{{fig:rec-{k}}}", r"\end{figure}")])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    S.arguments(ap)
    ap.add_argument("--out", default=""); ap.add_argument("--methods", default=""); ap.add_argument("--name", default="CT-Adam")
    a = ap.parse_args()
    if a.bench and not a.out:
        ap.error("development data are not written in the folder of the report: give --out")
    a.out = a.out or str(REPORT)
    J = Job(a)
    rs, D, lam = J.rs, J.D, J.lam
    numbers(J)
    also = [S.compare(D, J.ours, J.adam, t, u, J.P, lam) for t, u in ((1e-2, "reads"), (1e-2, "seconds"))] + list(J.V["arithmetic"].values()) + [r for r in J.V["numpy"] if r["unit"] == "seconds_numpy"]
    need = next((f"at least {r['need']} of {r['n']} tasks and {r['family_need']} of {r['families']} families won" for r in rs if r["need"] and r["family_need"]), "a count of tasks and of families")
    tab_counts(J, rs, "tab_rec_primary.tex", J.what + r"The four tests: \OurMethod{} with its default rule against tuned Adam. \emph{Better} needs " + need
               + rf", a Wilcoxon probability below ${S.LEVEL:g}$ and a median ratio of at most ${S.RATIO:.2f}$. Below the line: comparisons that decide nothing.", "tab:rec-primary", [r for r in also if r["n"]])
    tab_sizes(J, rs)
    tab_groups(J, rs)
    pair = lambda t, u: [("ours", J.ours, t, u), ("Adam", J.adam, t, u)]  # noqa: E731
    tab_tasks(J, "tab_rec_reads.tex", r"Every task: reads of the data and arithmetic (multiplications), median over ten seeds. Bold: the smaller figure. In brackets: seeds that "
              r"arrive, when fewer than ten do; fewer than six is a failure.", "tab:rec-reads", [(f"{GAP[t]}, {u}", pair(t, u), 0.0) for t in (1e-3, 1e-6) for u in ("reads", "arithmetic")])
    comp = lambda t: pair(t, "seconds") + [("standard", ",".join(J.standard), t, "seconds")]  # noqa: E731
    nump = lambda t: pair(t, "seconds_numpy") + [("published", ",".join(J.published), t, "seconds_numpy")]  # noqa: E731
    tab_tasks(J, "tab_rec_seconds.tex", r"Every task: seconds of \OurMethod{}, of tuned Adam, of the best standard solver (scikit-learn, as distributed) and, in numpy, of the best published "
              r"method. Bold: the smallest figure of a block and those within 10\,\% of it." + J.seconds_note(*rs), "tab:rec-seconds", [(f"{GAP[t]}, {w}", c(t), S.TIE_SECONDS) for t in (1e-3, 1e-6) for w, c in (("compiled", comp), ("numpy", nump))])
    tab_methods(J)
    if not J.bench:                                    # the other suites, scalings and ridges: described, never decided
        for suite, l in sorted({(S.suite_of(p), l) for p, l, _ in D.cells}):
            if l == "none":                            # suite G without a ridge: accuracies, in the text of stats.py
                continue
            P = [p for p in D.problems(suite, l) if suite not in ("cc18", "cc18rms") or S.tasks().get(p, {}).get("status") == "fresh"]
            r = [S.compare(D, J.ours, J.adam, t, u, P, l) for t, u in (*S.PRIMARY, *((t, u) for t in S.SUITE_TARGETS.get(suite, ()) for u in ("reads", "seconds")))] if (suite, l) != (J.suite, lam) else []
            if any(x["n"] for x in r):
                tab_counts(J, r, f"tab_rec_{suite}_{l}.tex", rf"\OurMethod{{}} against tuned Adam, problems \texttt{{{tex(suite)}}}, ridge \texttt{{{tex(l)}}}; nothing is decided on this table.", f"tab:rec-{suite}-{l}")
    fig_ratios(J, rs)
    fig_solved(J)
    fig_profiles(J)
    captions(J, rs, fig_heldout(J))
    print("\nWhat Section 6 of the design allows:", *["  " + s for s in J.V["sentences"]], *["  missing: " + s for s in J.V["missing"]], *["  remark: " + s for s in J.V["remarks"]], sep="\n")


if __name__ == "__main__":
    main()
