#!/usr/bin/env python3
"""Tables and figures of the test on recognized benchmarks, from the result files only (stats.py reads and computes; nothing is typed here).

  python3 adam/recognized/figures.py [--out DIR] [SOURCE and options of stats.py] [--methods m1,m2,...] [--name CT-Adam]
      SOURCE: --results DIR (default adam/results/recognized), or --bench --evaluator DIR1,DIR2 (development cells: an --out folder is then required)
      --methods: the methods of the profiles and of the table of methods (default: all those that were run)

Written in --out (default paper/adam/report, figures in its folder figs/); macros of the report used: \\OurMethod.
  numbers_rec.tex             macros \\Rec<What><Gap><Unit> of the primary test, \\RecVerdict
  tab_rec_primary.tex         the four primary tests (design, Section 6)         tab_rec_groups.tex     the same by declared group
  tab_rec_<suite>_<lam>.tex   the same comparison for every other suite and ridge (descriptive: no decision is taken there)
  tab_rec_methods.tex         every method: problems solved, ratios to it        tab_rec_problems.tex   every problem of the primary suite
  fig_rec_ratios.pdf          cost ratio problem by problem                      fig_rec_solved.pdf     share of problems solved, method and Adam
  fig_rec_profiles.pdf        performance profiles of all the methods            fig_rec_heldout.pdf    when the held-out accuracy stops changing
Colours, fonts and sizes: those of paper/adam/report/figs/make_fig_f2.py; the line styles differ too, so that the figures can be read in grey.
"""
import argparse, math, re, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stats as S  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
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
UNIT = {"passes": "passes", "rows": "rows only", "seconds": "seconds"}
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "legend.fontsize": 7.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "font.family": "serif", "mathtext.fontset": "cm", "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "text.color": INK, "axes.linewidth": 0.6, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})


# ------------------------------------------------------------------ words and numbers
def tex(s):
    return re.sub(r"([_%&#])", r"\\\1", str(s))


def fig(x):
    """A figure of a table: three significant digits (rule of paper/adam/report/make_numbers.py), or "fails"."""
    if x is None:
        return "--"
    if x == INF:
        return "fails"
    return f"{x:.0f}" if x >= 99.95 else f"{x:.1f}" if x >= 9.995 else f"{x:.2f}" if x >= 0.0995 else f"{x:.2g}" if x >= 1e-3 else power(x)


def power(x):
    m, e = f"{x:.1e}".split("e")
    return f"${m}\\cdot10^{{{int(e)}}}$"


def prob(p):
    return f"{p:.2f}" if p >= 0.1 else f"{p:.3f}" if p >= 1e-3 else power(p)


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
        self.D, self.P, self.ours, self.adam = S.source(a)
        self.lam, self.name, self.bench, self.suite = a.lam, a.name, a.bench, a.suite
        self.out = Path(a.out)
        self.figs = self.out / "figs"
        self.figs.mkdir(parents=True, exist_ok=True)
        skip = set(self.ours.split(",")) | set(self.adam.split(","))
        default = [m for m in self.D.methods(self.lam) if m.partition(":")[0] != self.ours.partition(":")[0] and m not in skip]
        self.others = [m for m in (a.methods.split(",") if a.methods else default) if m and m not in skip]
        self.what = "Development result. " if a.bench else ""
        self.adam_name = "Adam (tuned as in the protocol)" if a.bench else "tuned Adam"

    def table(self, name, body):
        (self.out / name).write_text("% Generated by adam/recognized/figures.py: do not edit.\n" + "\n".join(body) + "\n")
        print("wrote", name)

    def save(self, f, name):
        f.savefig(self.figs / name, metadata={"CreationDate": None})
        plt.close(f)
        print("wrote figs/" + name)


# ------------------------------------------------------------------ tables
def tab_pair(J, rs, name, caption, label, decided):
    """One line per target and unit. decided: with the decision of the primary test."""
    L = [r"\begin{table}[htbp]", r"\caption{" + caption + r"}\label{" + label + "}", r"\centering\scriptsize\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular}{@{}ll" + "r" * 4 + "l" * 4 + "r" + ("l" if decided else "") + r"@{}}", r"\toprule",
         r" & & \multicolumn{4}{c}{problems} & sign & \multicolumn{2}{c}{Wilcoxon $p$} & ratio of the costs, & families" + (r" & \\" if decided else r"\\"),
         r"\cmidrule(lr){3-6}\cmidrule(lr){8-9}",
         r"gap & unit & all & won & lost & tied & $p$ & fail.\ = last & fail.\ = budget & geometric mean & won" + (r" & result\\" if decided else r"\\"), r"\midrule"]
    for r in rs:
        w = r["wilcoxon"]
        p = (r["sign_holm"], r["wilcoxon_holm"]["extreme"], r["wilcoxon_holm"]["budget"]) if decided else (r["sign_p"], w["extreme"][0], w["budget"][0])
        note = "" if r["alone"] else r"$^\ddagger$"
        L.append(" & ".join([GAP[r["target"]], UNIT[r["unit"]] + note, str(r["n"]), str(r["win"]), str(r["loss"]),
                             f"{r['tie']} ({r['both_fail']})", *map(prob, p), mean(r["mean"]) + f" ({r['both_arrive']})",
                             f"{r['family_win']} of {r['families']}"] + ([{"open": "not decided"}.get(r["state"], r["state"])] if decided else [])) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    J.table(name, L)


PAIR_TEXT = (r" A problem is won when \OurMethod{} needs less, or arrives when Adam does not; in brackets after the ties: problems where both fail. "
             r"Wilcoxon: signed ranks of the logarithms of the ratios; a failure has the last rank, or is charged its whole budget. Ratio: cost of \OurMethod{} over cost of "
             r"Adam where both arrive (their number in round brackets), with a bootstrap interval at 95\,\% over the problems.")
POOL = r" $^\ddagger$ Seconds measured while other runs shared the machine: indicative."


def tab_groups(J, rs):
    gs = [g for g in S.GROUPS if any(r["groups"][g]["n"] for r in rs)]
    L = [r"\begin{table}[htbp]", r"\caption{" + J.what + r"The primary comparison by declared group. Won--lost--tied problems, and the geometric mean of the ratios where both arrive. "
         r"Bold: decided in favour of \OurMethod{}, italic: against it (sign test corrected for the number of groups and of tests).}\label{tab:rec-groups}",
         r"\centering\scriptsize\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}l" + "lr" * len(rs) + r"@{}}", r"\toprule",
         " & " + " & ".join(r"\multicolumn{2}{c}{" + f"{GAP[r['target']]}, {UNIT[r['unit']]}" + "}" for r in rs) + r"\\",
         "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(rs))), "group" + " & count & ratio" * len(rs) + r"\\", r"\midrule"]
    for g in gs:
        c = [tex(g).replace("D ", "$D$ ", 1) if g.startswith("D ") else g]
        for r in rs:
            v = r["groups"][g]
            t = f"{v['win']}--{v['loss']}--{v['tie']}"
            c += [{"better": rf"\textbf{{{t}}}", "worse": rf"\emph{{{t}}}"}.get(v.get("state"), t), fig(v["mean"][0])]
        L.append(" & ".join(c) + r"\\")
        if g in ("more than 78 batches", "D above 1024"):
            L.append(r"\addlinespace[2pt]")
    J.table("tab_rec_groups.tex", L + [r"\bottomrule", r"\end{tabular}", r"\end{table}"])


def tab_problems(J, rs):
    by = {(r["target"], r["unit"]): {x["problem"]: x for x in r["rows"]} for r in rs}
    head = [" & & & & " + " & ".join(r"\multicolumn{2}{c}{" + f"{GAP[r['target']]}, {UNIT[r['unit']]}" + "}" for r in rs) + r"\\",
            r"problem & $n$ & $d$ & $K$" + r" & ours & Adam" * len(rs) + r"\\", r"\midrule"]
    L = [r"{\scriptsize\setlength{\tabcolsep}{3.5pt}", r"\begin{longtable}{@{}lrrr" + "rr" * len(rs) + r"@{}}",
         r"\caption{" + J.what + r"Every problem of the primary test: median cost over ten seeds. Bold: the smaller one. In brackets: seeds that arrive, when fewer than "
         r"ten do; fewer than six is a failure.}\label{tab:rec-problems}\\", r"\toprule", *head, r"\endfirsthead", r"\toprule", *head, r"\endhead", r"\bottomrule", r"\endlastfoot"]
    for p in sorted(J.P, key=lambda p: S.title(p).lower()):
        n, d, K = S.size(J.D, p)
        c = [tex(S.title(p)), str(n or "--"), str(d or "--"), str(K or "--")]
        for r in rs:
            x = by[(r["target"], r["unit"])].get(p)
            if x is None:
                c += ["--", "--"]
                continue
            v = S.log_ratio(x["a"], x["b"])
            for val, (k, m), best in ((x["a"], x["ka"], v < 0), (x["b"], x["kb"], v > 0)):
                t = fig(val) + (f" ({k})" if m == 10 and k < 10 and val < INF else "")
                c.append(rf"\textbf{{{t}}}" if best else t)
        L.append(" & ".join(c) + r"\\")
    J.table("tab_rec_problems.tex", L + [r"\end{longtable}}"])


def tab_methods(J):
    ms = [J.ours, J.adam] + J.others
    rows = []
    for m in ms:
        c = [r"\OurMethod{} (default)" if m == J.ours and m.endswith(":default") else r"\OurMethod{}" if m == J.ours else J.adam_name if m == J.adam else short(m)]
        key = []
        for t, u in S.PRIMARY:
            r = S.compare(J.D, J.ours, m, t, u, J.P, J.lam)
            c += [f"{r['b_arrives']}/{r['n']}"] if u == "passes" else []
            c += ["", ""] if m == J.ours else [f"{r['win']}--{r['loss']}--{r['tie']}", fig(r["mean"][0])]
            key.append(-r["b_arrives"])
        rows.append((0 if m == J.ours else 1 if m == J.adam else 2, key[2], key[0], c))
    rows.sort(key=lambda x: x[:3])
    L = [r"\begin{table}[htbp]", r"\caption{" + J.what + r"\OurMethod{} against each method on the " + str(len(J.P)) + r" problems of the primary test: problems solved within the budget over problems run; "
         r"problems won--lost--tied by \OurMethod{}; geometric mean of the ratio of the costs (\OurMethod{} over the method) where both arrive.}\label{tab:rec-methods}",
         r"\centering\scriptsize\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}l" + "rlrlr" * 2 + r"@{}}", r"\toprule",
         r" & \multicolumn{5}{c}{gap $10^{-3}$} & \multicolumn{5}{c}{gap $10^{-6}$}\\", r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}",
         r" & & \multicolumn{2}{c}{passes} & \multicolumn{2}{c}{seconds}" * 2 + r"\\", r"method" + r" & solved & count & ratio & count & ratio" * 2 + r"\\", r"\midrule"]
    J.table("tab_rec_methods.tex", L + [" & ".join(c) + r"\\" for *_, c in rows] + [r"\bottomrule", r"\end{tabular}", r"\end{table}"])


def numbers(J, rs, text):
    L = []

    def macro(k, v):
        L.append(rf"\providecommand{{\{k}}}{{}}\renewcommand{{\{k}}}{{{v}}}")
    for r in rs:
        s = WORD[r["target"]] + r["unit"].capitalize()
        for k, v in (("RecAll", r["n"]), ("RecWon", r["win"]), ("RecLost", r["loss"]), ("RecTied", r["tie"]), ("RecNeed", r["need"] or "--"),
                     ("RecBothFail", r["both_fail"]), ("RecOursSolves", r["a_arrives"]), ("RecAdamSolves", r["b_arrives"]), ("RecSignP", prob(r["sign_p"])),
                     ("RecSignHolm", prob(r["sign_holm"])), ("RecRatio", fig(r["mean"][0])), ("RecRatioLow", fig(r["mean"][1])),
                     ("RecRatioHigh", fig(r["mean"][2])), ("RecRatioCount", r["both_arrive"]), ("RecFamilies", r["families"]), ("RecFamiliesWon", r["family_win"])):
            macro(k + s, v)
    macro("RecVerdict", re.sub(r"\b(0\.001|1e-06)\b", lambda m: {"0.001": "$10^{-3}$", "1e-06": "$10^{-6}$"}[m[0]], tex(" ".join(text))))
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
        x = sorted(S.log_ratio(q["a"], q["b"]) for q in r["rows"])
        ok = [v for v in x if abs(v) < INF]
        top = max([abs(v) for v in ok] + [math.log(4)]) * 1.15
        for i, v in enumerate(x):
            col = BLUE if v < 0 else ORANGE if v > 0 else MUTED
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
        frame(ax, l, f"gap {GAP[r['target']]}, {UNIT[r['unit']]}")
        ax.text(0.03, 0.97, f"of {r['n']} problems: {J.name} lower on {r['win']}, Adam on {r['loss']}", transform=ax.transAxes, va="top", fontsize=7.5)
    for ax in axes[1]:
        ax.set_xlabel("problems, sorted by ratio")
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


def fig_solved(J):
    f, axes = plt.subplots(2, 2, figsize=(6.5, 4.0), constrained_layout=True, sharey=True)
    for ax, (t, u), l in zip(axes.flat, S.PRIMARY, "abcd"):
        T = S.costs(J.D, [J.ours, J.adam], t, u, J.P, J.lam)
        T = np.where(np.isnan(T), INF, T)
        lo, hi = limits(T.ravel())
        for j, (k, name) in enumerate((("ours", J.name), ("adam", "tuned Adam"))):
            step_line(ax, T[:, j], hi, lo, color=STYLE[k][0], ls=STYLE[k][1], lw=1.4, label=name)
        log_axis(ax, lo, hi)
        ax.set_ylim(0, 1.03)
        frame(ax, l, f"gap {GAP[t]}")
        ax.set_xlabel({"passes": "passes over the data", "seconds": "seconds"}[u])
    for ax in axes[:, 0]:
        ax.set_ylabel("share of problems solved")
    axes[0, 0].legend(frameon=False, loc="lower right", handlelength=2.6)
    J.save(f, "fig_rec_solved.pdf")


def fig_profiles(J):
    ms = [J.ours, J.adam] + J.others
    f, axes = plt.subplots(2, 2, figsize=(6.5, 4.0), constrained_layout=True, sharey=True)
    for ax, (t, u), l in zip(axes.flat, S.PRIMARY, "abcd"):
        T = S.performance(S.costs(J.D, ms, t, u, J.P, J.lam))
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
        frame(ax, l, f"gap {GAP[t]}, {UNIT[u]}")
    for ax in axes[1]:
        ax.set_xlabel("cost / smallest cost on the problem")
    for ax in axes[:, 0]:
        ax.set_ylabel("share of problems")
    h, n = axes[0, 0].get_legend_handles_labels()
    f.legend(h[::-1], n[::-1], loc="upper center", ncol=len(n), frameon=False, bbox_to_anchor=(0.5, 1.06), handlelength=2.6)
    f.savefig(J.figs / "fig_rec_profiles.pdf", metadata={"CreationDate": None}, bbox_inches="tight")
    plt.close(f)
    print("wrote figs/fig_rec_profiles.pdf")


def fig_heldout(J):
    """Where the accuracy on the held-out rows is within half a point of its final value for good: against passes, and against the gap."""
    names = [J.ours] + J.adam.split(",") + ["adam"]
    got = [S.settled(S.held_runs(J.D, p, J.lam, names)) for p in J.P]
    pairs = [(g[J.ours], min(a)) for g in got if J.ours in g and (a := [g[m] for m in names[1:] if m in g])]
    if not pairs:
        print("no held-out figures for both methods: fig_rec_heldout.pdf not made")
        return
    f, axes = plt.subplots(1, 2, figsize=(6.5, 2.2), constrained_layout=True, sharey=True)
    for i, (ax, label) in enumerate(zip(axes, ("passes over the data", "relative gap reached"))):
        v = [[p[j][i] if i == 0 else -math.log10(max(p[j][i], 1e-12)) if p[j][0] < INF else INF for p in pairs] for j in (0, 1)]
        lo, hi = limits(v[0] + v[1]) if i == 0 else (0, max([x for x in v[0] + v[1] if x < INF] + [3]) + 0.5)
        for j, (k, name) in enumerate((("ours", J.name), ("adam", "Adam"))):
            step_line(ax, v[j], hi, lo, color=STYLE[k][0], ls=STYLE[k][1], lw=1.4, label=name)
        if i == 0:
            log_axis(ax, lo, hi)
        else:
            ax.set_xlim(lo, hi)
            ax.set_xticks(range(0, int(hi) + 1, 2 if hi < 9 else 3))
            ax.set_xticklabels([f"$10^{{{-int(x)}}}$" for x in ax.get_xticks()])
            ax.axvline(3, color=MUTED, lw=0.8, ls=(0, (6, 4)))
        ax.set_ylim(0, 1.03)
        ax.set_xlabel(label)
        frame(ax, "ab"[i], f"{len(pairs)} problems")
    axes[0].set_ylabel("share with final accuracy")
    axes[0].legend(frameon=False, loc="lower right", handlelength=2.6)
    J.save(f, "fig_rec_heldout.pdf")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    S.arguments(ap)
    ap.add_argument("--out", default=""); ap.add_argument("--methods", default=""); ap.add_argument("--name", default="CT-Adam")
    a = ap.parse_args()
    if a.bench and not a.out:
        ap.error("development data are not written in the folder of the report: give --out")
    a.out = a.out or str(REPORT)
    J = Job(a)
    rs = S.primary(J.D, J.ours, J.adam, J.P, J.lam)
    ok, remarks = S.sentences(rs, len(J.P) if J.bench else S.PRIMARY_N)
    pool = "" if all(r["alone"] for r in rs) else POOL
    need = sorted({f"{r['need']} of {r['n']}" for r in rs if r["need"]})
    numbers(J, rs, ok)
    tab_pair(J, rs, "tab_rec_primary.tex", J.what + r"The four primary tests: \OurMethod{} with its default rule against " + J.adam_name + "." + PAIR_TEXT
             + r" The probabilities are corrected by the rule of Holm for the four tests; \emph{better} needs " + (" or ".join(need) or "more")
             + r" problems won, and both Wilcoxon tests below 5\,\%." + pool, "tab:rec-primary", True)
    tab_groups(J, rs)
    tab_problems(J, rs)
    tab_methods(J)
    if not J.bench:                                    # the other suites and ridges: descriptive
        for suite, lam in sorted({(S.suite_of(p), l) for p, l, _ in J.D.cells}):
            if (suite, lam) != (J.suite, J.lam):
                P = J.D.problems(suite, lam)
                r = [S.compare(J.D, J.ours, J.adam, t, u, P, lam) for t, u in S.PRIMARY]
                if any(x["n"] for x in r):
                    tab_pair(J, r, f"tab_rec_{suite}_{lam}.tex", rf"\OurMethod{{}} against tuned Adam, problems {tex(suite)}, ridge {tex(lam)} (no decision is taken on this table)."
                             + PAIR_TEXT + (POOL if not all(x["alone"] for x in r) else ""), f"tab:rec-{suite}-{lam}", False)
    fig_ratios(J, rs)
    fig_solved(J)
    fig_profiles(J)
    fig_heldout(J)
    print("\nWhat Section 6 of the design allows:", *["  " + s for s in ok], *["  remark: " + s for s in remarks], sep="\n")


if __name__ == "__main__":
    main()
