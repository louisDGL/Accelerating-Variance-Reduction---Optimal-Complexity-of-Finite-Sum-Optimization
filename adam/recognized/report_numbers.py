"""Numbers of the test that the text of the report quotes and that figures.py does not write.

They describe the test, they decide nothing: the verdict is that of stats.py and figures.py, which were frozen or recorded before the test. This file was written during the test
(26 December 2026), when the text was prepared; it calls the functions of stats.py and has no rule of its own.

  python3 adam/recognized/report_numbers.py [--results DIR] --out DIR       writes DIR/numbers_rec_more.tex and four tables: DIR/tab_rec_short.tex (the eight tests in six lines, for the body
                                                                            of the report; the full table is tab_rec_primary.tex of figures.py), DIR/tab_rec_tuning.tex (what the tuning of
                                                                            Adam chose, and the tests against the bound that favours it: design page, Section 4), DIR/tab_rec_suites.tex (the
                                                                            other suites, one line each) and DIR/tab_rec_older.tex (the count registered in Amendment 8 on eight sets of LIBSVM)

Macros. S is ThreeReads, ThreeSeconds, SixReads or SixSeconds (gap 1e-3 or 1e-6; reads of the data or seconds of the compiled programs).
  RecGroup<class><N|Won|Lost|Tied|Median|State><S>   Ramp against tuned Adam in the groups declared in Section 7 of the design page. Classes: Easy, Middle, Hard (difficulty: up to 20, 21 to 60,
                                                     more than 60 iterations of L-BFGS to 1e-6), Few, Some, Many (rows per unknown: below 10, 10 to 100, above 100). State: better, worse, open.
  RecLosses<S>List, RecLosses<S>Count                the tasks where Adam was the better one, by name, with the ratio of the costs, the largest first
  RecStd<class><Won|Lost|Tied><Three|Six>            Ramp against the fastest standard solver of each task, in seconds, by difficulty; class All: every task
  RecStdLosses<Three|Six>List                        the tasks where the fastest standard solver was faster than Ramp, with its name and the ratio
  RecLosses<S>Tiny                                   among the tasks lost in seconds, those where both methods need less than half a millisecond
  RecRow<name><N|Won|Lost|Median><S>                 Ramp against a published row method, tuned for each task, gap and cost: PointSaga, BsPointSaga, Spdhg, Saga, Sdca, Laplace; Best: the best of all the
                                                     published row methods on each task, chosen after the fact; BestAny: the same with the versions in the metric of RampSAGA; BestTable:
                                                     the best of those that keep a few numbers per row, that is without Laplace propagation, which keeps a matrix for each row
  RecArm<One|Default|Metric><N|Won|WonAlone><S>      Ramp against Adam with one setting for every task, Adam with its default step, and tuned Adam on the scaled columns
  Rec<Eased<Ten|Twenty>|Bound|Scaled><Won|Lost|Tied|Median|State><S>   the tests again: every cost of Adam lowered by 10 or 20 %; Adam at the bound of its tuning that favours it (the best, on the
                                                     reporting seeds, of its five best settings); Adam on the scaled columns, on the tasks where it was run. State: by the four conditions of the test
  RecStrict<Won|Lost|Median|State><Three|Six>        the tests in reads, with one more read for each row whose products of columns enter a matrix
  RecHeldLate, RecHeldLateOf                         tasks on which the accuracy of Ramp on the held-out rows had not settled when its gap reached 1e-3; tasks that have this figure
  RecTask<Cnae|Ads|Jungle><Reads|Seconds|Arithmetic>  the cost of Ramp to 1e-3 divided by that of tuned Adam on three tasks that the text names; ...AdamReads: the reads of Adam
  RecFormLinear, RecFormQuadratic                    number of tasks of each form
  RecSuite<name><Fresh|Opened><N|Absent|Won|Lost|Tied|Median|Fails|OursFails|OwnWon|OwnLost|OwnMedian><S>   Ramp against tuned Adam on another suite; Absent: problems of the suite without the runs;
                                                     Fails, OursFails: problems where Adam, where Ramp does not arrive; Own...: against the fastest standard solver (seconds). Names: SUITES below
  RecSource<name><Fresh|Opened><N|Won|Lost|Tied|Median|Arrives|AdamArrives|OwnN|OwnWon|...><Abs|OptFour|OptSix|OptTen><Reads|Seconds>   the same at the targets of the sources of the suite
  RecBopt<Adam|Own><N|Won|Lost|Tied|Ours|Theirs><OptFour|OptSix|OptTen><Reads|Seconds>   suite F, all its cases (problem, ridge, raw or scaled columns) together; Own: the fastest standard
                                                     solver of each case; Ours, Theirs: cases where Ramp, where the other side arrives
  RecDadAccuracy<Of|Lower|Higher|Worst...>           suite G as its sources judge: on how many problems the final training accuracy of Ramp, with its ridge, is lower (higher) than that of Adam without a ridge
  RecOlder<Ramp|Matrix><Count|List>, RecOlderOf      Amendment 8, A8.2: on how many of the eight sets the method needs fewer reads to 1e-6, at the ridge 1/n, than the best published method
  RecForm<Linear|Quadratic|Alone|Gain><Won|Lost|Tied|Median><S>   the tasks of each form against tuned Adam; Alone: RampSAGA alone on the tasks of RampNewton, against tuned Adam; Gain: Ramp as
                                                     registered against RampSAGA alone on the same tasks
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figures as F                                                                  # noqa: E402
import stats as S                                                                    # noqa: E402

CLASS = {("difficulty", "up to 20"): "Easy", ("difficulty", "21 to 60"): "Middle", ("difficulty", "more than 60"): "Hard",
         ("rows per unknown", "below 10"): "Few", ("rows per unknown", "10 to 100"): "Some", ("rows per unknown", "above 100"): "Many"}
ROWS = {"PointSaga": "pub_point_saga", "BsPointSaga": "pub_bs_point_saga", "Spdhg": "pub_spdhg", "Saga": "pub_saga", "Sdca": "pub_sdca", "Laplace": S.LAPLACE}


SHORT = {"jungle_chess_2pcs_raw_endgame_complete": "jungle_chess", "climate-model-simulation-crashes": "climate-model", "first-order-theorem-proving": "first-order-theorem",
         "blood-transfusion-service-center": "blood-transfusion", "GesturePhaseSegmentationProcessed": "GesturePhase"}
ARMS = {"One": "adam_one", "Default": "adam_default", "Metric": S.METRIC}
TINY = 5e-4                                                                            # seconds
SUITES = [("lib", "main", "Lib", r"LIBSVM, nine sets, $1/n$"), ("lib", "ill", "LibWeak", r"LIBSVM, nine sets, $10^{-2}/n$"), ("imdb", "main", "Imdb", r"IMDB word counts, $1/n$"),
          ("senteval", "main", "Senteval", r"SentEval, $10^{-5}$"), ("dad", "main", "Dad", r"D-Adaptation, $1/n$"),
          ("bopts", "l01", "BoptsLow", r"Benchopt, scaled, $0.2/n$"), ("bopts", "main", "Bopts", r"Benchopt, scaled, $2/n$"), ("bopts", "l10", "BoptsHigh", r"Benchopt, scaled, $20/n$"),
          ("bopt", "l01", "BoptLow", r"Benchopt, raw, $0.2/n$"), ("bopt", "main", "Bopt", r"Benchopt, raw, $2/n$"), ("bopt", "l10", "BoptHigh", r"Benchopt, raw, $20/n$"),
          ("promise", "main", "Promise", r"PROMISE, $10^{-2}/n$"), ("promise", "r1", "PromiseHigh", r"PROMISE, $10^{-1}/n$"),
          ("cc18", "ill", "Weak", r"the 64 tasks, $10^{-2}/n$"), ("cc18rms", "main", "Rms", r"the 64 tasks, second scaling, $1/n$")]
SOURCE = {"abs": "Abs", "opt:0.0001": "OptFour", "opt:1e-06": "OptSix", "opt:1e-10": "OptTen"}
OLDER = ("skin_nonskin", "svmguide1", "madelon", "poker", "dna", "segment", "webspam", "smallnorb")      # the eight sets that A8.2 counts; gisette is printed apart


def title(p):
    return F.tex(SHORT.get(S.title(p), S.title(p)))


def named(r, method=False):
    """"name (1.5), name (1.3)": the tasks of a comparison where the other side is the better one, the largest ratio first."""
    margin = S.TIE_SECONDS if r["unit"].startswith("seconds") else 0.0
    worst = sorted((x for x in r["rows"] if x["x"] > margin), key=lambda x: -x["x"])
    solver = lambda x: re.sub(r" \((compiled )?by us\)", "", F.label(x["best"])) + ", " if method and x["best"] else ""      # noqa: E731
    return worst, ", ".join(f"{title(x['problem'])} ({solver(x)}${F.ratio(S.exp(x['x']))}$)" for x in worst)


def short_table(D, P, methods, adam, lam):
    """The eight tests, one line for a gap and a cost, the two methods side by side; the gap 1e-2, which no test uses, below."""
    word = {"better": r"\textbf{better}", "worse": "Adam is better", "open": "no difference shown"}
    cells = {}
    for m in methods:
        for r in S.primary(D, m, adam, P, lam) + [S.compare(D, m, adam, 1e-2, u, P, lam) for u in ("reads", "seconds")]:
            q = r["quartiles"]
            cells[m, r["target"], r["unit"]] = [f"${r['win']}$--${r['tie']}$--${r['loss']}$", f"${r['family_win']}$", F.ratio(q[1]) if q else "--", word[r["state"]] if "state" in r else "(no test)"]
    lines = []
    for t, u in (*S.PRIMARY, (1e-2, "reads"), (1e-2, "seconds")):
        lines += [r"\midrule"] if (t, u) == (1e-2, "reads") else []
        lines.append(" & ".join([F.gap(t), u] + sum((cells[m, t, u] for m in methods), [])) + r"\\")
    k, f = S.threshold(len(P)), S.threshold(len({S.family(p) for p in P}))
    head = " & ".join(rf"\multicolumn{{4}}{{c}}{{{F.tex(S.name_of(m))}}}" for m in methods)
    return [r"\begin{table}[ht]\centering\small\setlength{\tabcolsep}{4.5pt}", r"\begin{tabular}{@{}ll" + "cccl" * len(methods) + r"@{}}\toprule", r" & & " + head + r"\\"
            + "".join(rf"\cmidrule(lr){{{3 + 4 * i}-{6 + 4 * i}}}" for i in range(len(methods))), "gap & cost" + " & tasks & families & ratio & result" * len(methods) + r"\\\midrule", *lines, r"\bottomrule",
            r"\end{tabular}", rf"\caption{{The eight tests: the two registered methods against Adam tuned for each task. Tasks: won--tied--lost, of {len(P)}. Families: families of tasks won, of "
            rf"{len({S.family(p) for p in P})}. Ratio: cost of our method divided by that of Adam, median over the tasks. Better: at least {k} tasks and {f} families won, a signed-rank probability below ${S.LEVEL:g}$ "
            rf"and a ratio of at most ${S.RATIO:.2f}$. Seconds: compiled code, one core; less than $10\,\%$ apart is a tie. The gap {F.gap(1e-2)} was declared outside the tests. Probabilities, failures and other counts: "
            r"Table~\ref{tab:rec-primary}.}\label{tab:rec-short}", r"\end{table}"]


EDGES = (("batch 1", "one row"), ("shortest average", "shortest"), ("longest average", "longest"), ("largest beta1", r"$\beta_1$"), ("largest beta2", r"$\beta_2$"), ("largest eps", r"$\varepsilon$"))


def tuning_table(D, P, ours, adam, lam, bound):
    """What the tuning of Adam chose on the tasks (Nesterov form, ends of the menu), and the tests when Adam gets the bound of 4.3."""
    chosen, bound, lines = S.choices(D, P, lam, adam), {(r["target"], r["unit"]): r for r in bound}, []
    for t in (1e-2, 1e-3, 1e-6):
        for u in ("reads", "seconds"):
            key = next((k for k in chosen if abs(k[0] / t - 1) < 1e-9 and k[1] == ("passes" if u == "reads" else u)), None)
            n, nest, edge = chosen[key] if key else (0, 0, {})
            r = bound.get((t, u))
            lines.append(" & ".join([F.gap(t), u, str(nest)] + [str(edge.get(e, 0)) for e, _ in EDGES]
                                    + ([f"${r['win']}$--${r['tie']}$--${r['loss']}$", F.ratio(r["quartiles"][1])] if r else ["", ""])) + r"\\")
    return [r"\begin{table}[htbp]\centering\small\setlength{\tabcolsep}{5pt}", r"\begin{tabular}{@{}llr" + "r" * len(EDGES) + r"cr@{}}\toprule",
            r" & & Nesterov & batch: & \multicolumn{2}{c}{average} & \multicolumn{3}{c}{largest} & \multicolumn{2}{c}{against the bound}\\\cmidrule(lr){5-6}\cmidrule(lr){7-9}\cmidrule(l){10-11}",
            "gap & chosen for & form & " + " & ".join(w for _, w in EDGES) + r" & w--t--l & ratio\\\midrule", *lines, r"\bottomrule", r"\end{tabular}",
            rf"\caption{{What the tuning of Adam chose on the {len(P)} tasks: number of tasks where the Nesterov form is chosen, and where the choice is at an end of the menu, for each quantity that has one. "
            r"The step has no end. Last columns: tasks won, tied and lost by \Ramp{}, and the median ratio, when Adam gets the best result, on the reporting seeds themselves, of the five best settings of "
            r"its tuning. This bound favours Adam.}\label{tab:rec-tuning}", r"\end{table}"]


def suites(D, ours, adam):
    """[(key, words, status, problems, {(gap, cost): comparison with tuned Adam}, {gap: comparison with the fastest standard solver})] for every suite but the test, in the order of SUITES."""
    out = []
    for s, l, key, words in SUITES:
        every = D.problems(s, l)
        for st in ("fresh", "opened"):
            Q = [p for p in every if ((S.tasks().get(p) or {}).get("status") or "opened") == st]
            if Q:
                std = S.kinds(D, l, adam)["standard"]
                out.append((key, words, st, Q, {(t, u): S.compare(D, ours, adam, t, u, Q, l) for t, u in S.PRIMARY}, {t: S.best_of(D, ours, std, t, "seconds", Q, l) for t in (1e-3, 1e-6)}))
    return out


def suites_table(rows, name, partial=False):
    """One line for a suite: won-tied-lost and the median ratio for the two gaps and the two costs, the problems never opened first. A cell is printed when all the problems of the line have their
    runs; partial: also before (private looks only)."""
    def cell(r):
        return f"${r['win']}$--${r['tie']}$--${r['loss']}$ & {F.ratio(r['quartiles'][1])}" if r["n"] and (partial or not r["missing"]) else "-- & "
    lines = []
    for st, words in (("fresh", "Problems never opened before the freeze"), ("opened", "Problems opened during the development")):
        part = [x for x in rows if x[2] == st]
        if part:
            lines += [r"\midrule" if lines else "", rf"\multicolumn{{10}}{{@{{}}l}}{{\emph{{{words}}}}}\\"]
            for _, label, _, Q, R, _ in part:
                short = max(len(r["missing"]) for r in R.values()) if partial else 0
                lines.append(f"{label} & {len(Q)}" + (f" ({short})" if short else "") + " & " + " & ".join(cell(R[t, u]) for t, u in ((1e-3, "reads"), (1e-6, "reads"), (1e-3, "seconds"), (1e-6, "seconds"))) + r"\\")
    g3, g6 = F.gap(1e-3), F.gap(1e-6)
    return [r"\begin{table}[ht]\centering\footnotesize\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}lr" + "cr" * 4 + r"@{}}\toprule",
            rf" & & \multicolumn{{2}}{{c}}{{reads, {g3}}} & \multicolumn{{2}}{{c}}{{reads, {g6}}} & \multicolumn{{2}}{{c}}{{seconds, {g3}}} & \multicolumn{{2}}{{c}}{{seconds, {g6}}}\\",
            r"suite, ridge & problems" + " & w--t--l & ratio" * 4 + r"\\\midrule", *[x for x in lines if x], r"\bottomrule", r"\end{tabular}",
            rf"\caption{{The other suites: \Ramp{{}} against Adam tuned for each problem. W--t--l: problems won, tied, lost. Ratio: median of the cost of \Ramp{{}} divided by that of Adam; \emph{{alone}}: on the "
            r"median problem only \Ramp{} arrives. " + (r"In brackets: problems without all the runs, at least for one column. " if partial else r"A dash: not finished when this version was printed, or not planned. ") +
            r"Nothing is decided on this table.}\label{tab:rec-suites}", r"\end{table}"]


def older(D, methods, adam, lam="main"):
    """{method: [(set, reads of the method, best published method, its reads)]} at the gap 1e-6 on the sets of A8.1. Published: tuned Adam, the row methods as published, the methods in numpy."""
    k = S.kinds(D, lam, adam)
    others, out = [m for m in [adam] + k["rows"] + k["numpy"]], {}
    for m in methods:
        out[m] = []
        for name in (*OLDER, "gisette"):
            p = next((p for p in D.problems("lib", lam) if p.partition("_")[2] == name or S.title(p) == name), None)
            f = p and D.value(p, lam, m, 1e-6, "reads")
            v = [(g["v"], x) for x in others if p and (g := D.value(p, lam, x, 1e-6, "reads"))]
            out[m].append((name, f["v"] if f else None, *(min(v)[::-1] if v else (None, None)), len(v)))
    return out


def older_table(C):
    fig = lambda v: "--" if v is None else "does not arrive" if v == S.INF else F.fig(v)      # noqa: E731
    ms = list(C)
    lines = []
    for i, (name, *_ ) in enumerate(C[ms[0]]):
        _, _, best, v, k = C[ms[0]][i]
        lines += [r"\midrule"] if name == "gisette" else []
        lines.append(" & ".join([F.tex(name)] + [(r"\textbf{%s}" if C[m][i][1] is not None and v is not None and C[m][i][1] < v else "%s") % fig(C[m][i][1]) for m in ms]
                                + [fig(v), F.tex(re.sub(r" \(2003\), one row per factor", "", F.label(best))) if best and v < S.INF else "none arrives" if best else "--", str(k)]) + r"\\")
    return [r"\begin{table}[ht]\centering\small", r"\begin{tabular}{@{}l" + "r" * len(ms) + r"rlr@{}}\toprule",
            "set & " + " & ".join(F.tex(S.name_of(m)) for m in ms) + r" & best published & its name & methods\\\midrule", *lines, r"\bottomrule", r"\end{tabular}",
            r"\caption{The count registered on 24 December 2026 (Amendment 8), before the benchmarks of Section~\ref{sec:method} were chosen: reads of the data to the gap $10^{-6}$, in passes, ridge $1/n$. Bold: fewer "
            r"than the best published method, chosen for each set after the fact among tuned Adam, the published row methods and the published methods written in numpy (last column: their number). Gisette is built from "
            r"the images of MNIST, which the study had opened, and is not counted.}\label{tab:rec-older}", r"\end{table}"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    S.arguments(ap)
    ap.add_argument("--out", required=True)
    ap.add_argument("--partial", action="store_true", help="table of the other suites: print the unfinished lines too (private looks, never in the report)")
    a = ap.parse_args()
    D, P, methods, adam, _, _ = S.source(a)
    ours, lam, L = methods[0], a.lam, []

    def macro(k, v):
        L.append(rf"\providecommand{{\{k}}}{{}}\renewcommand{{\{k}}}{{{v}}}")
    word = {(t, u): F.WORD[t] + u.capitalize() for t, u in S.PRIMARY}
    for r in S.primary(D, ours, adam, P, lam):
        s = word[r["target"], r["unit"]]
        for key, c in CLASS.items():
            g = r["groups"][key]
            for k, v in (("N", g["n"]), ("Won", g["win"]), ("Lost", g["loss"]), ("Tied", g["tie"]), ("Median", F.ratio(g["quartiles"][1]) if g["quartiles"] else "--"), ("State", g.get("state", "open"))):
                macro(f"RecGroup{c}{k}{s}", v)
        worst, text = named(r)
        macro(f"RecLosses{s}Count", len(worst))
        macro(f"RecLosses{s}List", text or "none")
        if r["unit"] == "seconds":
            macro(f"RecLosses{s}Tiny", sum(max(x["a"], x["b"]) < TINY for x in worst))
    kinds = S.kinds(D, lam, adam)
    for t in (1e-3, 1e-6):
        r = S.best_of(D, ours, kinds["standard"], t, "seconds", P, lam)
        for c, g in [("All", r)] + [(CLASS["difficulty", c], r["groups"]["difficulty", c]) for c in S.DECIDED["difficulty"]]:
            for k, v in (("N", g["n"]), ("Won", g["win"]), ("Lost", g["loss"]), ("Tied", g["tie"]), ("Median", F.ratio(g["quartiles"][1]) if g["quartiles"] else "--")):
                macro(f"RecStd{c}{k}{F.WORD[t]}", v)
        macro(f"RecStdLosses{F.WORD[t]}List", named(r, method=True)[1] or "none")
    for t, u in S.PRIMARY:
        for name, m in ROWS.items():
            r = S.compare(D, ours, m, t, u, P, lam)
            if r["n"]:
                for k, v in (("N", r["n"]), ("Won", r["win"]), ("Lost", r["loss"]), ("Tied", r["tie"]), ("Median", F.ratio(r["quartiles"][1])), ("Arrives", r["b_arrives"])):
                    macro(f"RecRow{name}{k}{word[t, u]}", v)
        for name, m in ARMS.items():
            m = next((x for x in D.methods(lam) if S.stem(x) == m), None)
            r = m and S.compare(D, ours, m, t, u, P, lam)
            if r and r["n"]:
                for k, v in (("N", r["n"]), ("Won", r["win"]), ("WonAlone", r["win_alone"]), ("Lost", r["loss"]), ("Tied", r["tie"])):
                    macro(f"RecArm{name}{k}{word[t, u]}", v)
        for name, ms in (("Best", kinds["rows"]), ("BestAny", kinds["rows"] + kinds["metric"]), ("BestTable", [m for m in kinds["rows"] if m != S.LAPLACE])):
            r = S.best_of(D, ours, ms, t, u, P, lam)
            if r["n"]:
                for k, v in (("N", r["n"]), ("Won", r["win"]), ("Lost", r["loss"]), ("Tied", r["tie"]), ("Median", F.ratio(r["quartiles"][1]))):
                    macro(f"RecRow{name}{k}{word[t, u]}", v)
    for name, short in (("Cnae", "cnae-9"), ("Ads", "Internet-Advertisements"), ("Jungle", "jungle_chess_2pcs_raw_endgame_complete")):
        p = next((p for p in P if S.title(p) == short), None)
        for u in ("reads", "seconds", "arithmetic") if p else ():
            x, y = D.two(p, lam, ours, adam, 1e-3, u)
            if x and y and max(x["v"], y["v"]) < S.INF:
                macro(f"RecTask{name}{u.capitalize()}", F.fig(x["v"] / y["v"]))
                if u == "reads":
                    macro(f"RecTask{name}AdamReads", F.fig(y["v"]))
    bound = S.primary(S.favoured(D, adam), ours, adam, P, lam)
    metric = next((x for x in D.methods(lam) if S.stem(x) == S.METRIC), None)
    again = [("EasedTen", S.primary(S.eased(D, 0.9, adam), ours, adam, P, lam)), ("EasedTwenty", S.primary(S.eased(D, 0.8, adam), ours, adam, P, lam)), ("Bound", bound)]
    again += [("Scaled", S.primary(D, ours, metric, [p for p in P if (p, lam, metric) in D.cells], lam))] if metric else []
    for name, rs in again:
        for r in rs:
            for k, v in (("Won", r["win"]), ("Lost", r["loss"]), ("Tied", r["tie"]), ("Median", F.ratio(r["quartiles"][1]) if r["quartiles"] else "--"), ("State", r["state"])):
                macro(f"Rec{name}{k}{word[r['target'], r['unit']]}", v)
    strict = S.judge([S.compare(D, ours, adam, t, "strict", P, lam) for t in (1e-3, 1e-6)])
    for r in strict:
        for k, v in (("Won", r["win"]), ("Lost", r["loss"]), ("Median", F.ratio(r["quartiles"][1])), ("State", r["state"])):
            macro(f"RecStrict{k}{F.WORD[r['target']]}", v)
    held = [x for x in S.usefulness(D, P, lam, methods, adam)[ours] if x]
    macro("RecHeldLate", sum(x[2] < 1e-3 for x in held))
    macro("RecHeldLateOf", len(held))
    forms = [S.engine_of(D, p) for p in P]
    macro("RecFormLinear", forms.count("ramp"))
    macro("RecFormQuadratic", forms.count("quad"))
    engines = S.by_engine(D, ours, adam, P, lam)
    for name, start in (("Linear", f"{S.ROW} on the {forms.count('ramp')}"), ("Quadratic", f"{S.ROW} on the {forms.count('quad')}"), ("Alone", S.LINEAR), ("Gain", f"{S.ROW} as registered")):
        rs = next((rs for w, rs in engines if w.startswith(start)), [])
        for r in rs:
            if r["n"]:
                for k, v in (("N", r["n"]), ("Won", r["win"]), ("Lost", r["loss"]), ("Tied", r["tie"]), ("Median", F.ratio(r["quartiles"][1]))):
                    macro(f"RecForm{name}{k}{word[r['target'], r['unit']]}", v)
    rows = suites(D, ours, adam)
    for key, _, st, Q, R, B in rows:
        c = f"RecSuite{key}{st.capitalize()}"
        macro(f"{c}N", len(Q))
        for (t, u), r in R.items():
            s = word[t, u]
            for k, v in (("Absent", len(r["missing"])), ("Won", r["win"]), ("Lost", r["loss"]), ("Tied", r["tie"]), ("Median", F.ratio(r["quartiles"][1]) if r["quartiles"] else "--"), ("Fails", r["fails"][1]), ("OursFails", r["fails"][0])):
                macro(f"{c}{k}{s}", v)
        for t, r in B.items():
            for k, v in (("OwnN", r["n"]), ("OwnWon", r["win"]), ("OwnLost", r["loss"]), ("OwnMedian", F.ratio(r["quartiles"][1]) if r["quartiles"] else "--")):
                macro(f"{c}{k}{word[t, 'seconds']}", v)
    total = {}                                          # Benchopt: its problems, ridges and scalings together, at the targets of Benchopt
    for s, l, key, _ in SUITES:                        # the targets of the sources themselves (stats.SUITE_TARGETS): a share of the optimal value, or an absolute gap
        for st in ("fresh", "opened"):
            Q = [p for p in D.problems(s, l) if ((S.tasks().get(p) or {}).get("status") or "opened") == st]
            for t in S.SUITE_TARGETS.get(s, ()) if Q else ():
                for u in ("reads", "seconds"):
                    c = f"RecSource{key}{st.capitalize()}"
                    r, b = S.compare(D, ours, adam, t, u, Q, l), S.best_of(D, ours, S.kinds(D, l, adam)["standard"], t, u, Q, l) if u == "seconds" else None
                    w = SOURCE[t] + u.capitalize()
                    for k, v in (("N", r["n"]), ("Won", r["win"]), ("Lost", r["loss"]), ("Tied", r["tie"]), ("Median", F.ratio(r["quartiles"][1]) if r["quartiles"] else "--"), ("Arrives", r["a_arrives"]), ("AdamArrives", r["b_arrives"])):
                        macro(f"{c}{k}{w}", v)
                    for k, v in (("OwnN", b["n"]), ("OwnWon", b["win"]), ("OwnLost", b["loss"]), ("OwnTied", b["tie"]), ("OwnMedian", F.ratio(b["quartiles"][1]) if b["quartiles"] else "--"), ("OwnArrives", b["b_arrives"])) if b else ():
                        macro(f"{c}{k}{w}", v)
                    if s.startswith("bopt"):
                        for name, x in (("Adam", r), ("Own", b)):
                            for k, v in (("N", x["n"]), ("Won", x["win"]), ("Lost", x["loss"]), ("Tied", x["tie"]), ("Ours", x["a_arrives"]), ("Theirs", x["b_arrives"])) if x else ():
                                total[f"RecBopt{name}{k}{w}"] = total.get(f"RecBopt{name}{k}{w}", 0) + v
    for k, v in total.items():
        macro(k, v)
    A = [(max(v[k][0] for k in ("cuts", "linear") if k in v), v[S.stem(ours)][0], p) for p, v in D.accuracy.items() if S.stem(ours) in v and ("cuts" in v or "linear" in v)]
    macro("RecDadAccuracyOf", len(A))
    macro("RecDadAccuracyLower", sum(y < x for x, y, _ in A))
    macro("RecDadAccuracyHigher", sum(y > x for x, y, _ in A))
    if A:
        x, y, p = max(A, key=lambda z: z[0] - z[1])
        macro("RecDadAccuracyWorst", title(p)); macro("RecDadAccuracyWorstAdam", f"{x:.3f}"); macro("RecDadAccuracyWorstRamp", f"{y:.3f}")
    C = older(D, methods, adam)
    macro("RecOlderOf", len(OLDER))
    for m, name in zip(methods, ("Ramp", "Matrix")):
        yes = [x for x in C[m] if x[0] in OLDER and x[1] is not None and x[3] is not None and x[1] < x[3]]
        macro(f"RecOlder{name}Count", len(yes))
        macro(f"RecOlder{name}Known", sum(x[0] in OLDER and x[1] is not None and x[3] is not None for x in C[m]))
        macro(f"RecOlder{name}List", ", ".join(F.tex(x[0]) for x in yes) or "none")
    for name, body in (("numbers_rec_more.tex", L), ("tab_rec_short.tex", short_table(D, P, methods, adam, lam)), ("tab_rec_tuning.tex", tuning_table(D, P, ours, adam, lam, bound)), ("tab_rec_suites.tex", suites_table(rows, S.name_of(ours), a.partial)), ("tab_rec_older.tex", older_table(C))):
        (Path(a.out) / name).write_text("% Generated by adam/recognized/report_numbers.py: do not edit.\n" + "\n".join(body) + "\n")
        print("wrote", name, len(body), "lines")


if __name__ == "__main__":
    main()
