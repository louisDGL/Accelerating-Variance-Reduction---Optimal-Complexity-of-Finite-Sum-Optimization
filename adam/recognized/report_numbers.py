"""Numbers of the test that the text of the report quotes and that figures.py does not write.

They describe the test, they decide nothing: the verdict is that of stats.py and figures.py, which were frozen or recorded before the test. This file was written during the test
(26 December 2026), when the text was prepared; it calls the functions of stats.py and has no rule of its own.

  python3 adam/recognized/report_numbers.py [--results DIR] --out DIR       writes DIR/numbers_rec_more.tex and DIR/tab_rec_short.tex (the eight tests in six lines, for the body of the report;
                                                                            the full table is tab_rec_primary.tex of figures.py)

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
  RecHeldLate, RecHeldLateOf                         tasks on which the accuracy of Ramp on the held-out rows had not settled when its gap reached 1e-3; tasks that have this figure
  RecTask<Cnae|Ads|Jungle><Reads|Seconds|Arithmetic>  the cost of Ramp to 1e-3 divided by that of tuned Adam on three tasks that the text names; ...AdamReads: the reads of Adam
  RecFormLinear, RecFormQuadratic                    number of tasks of each form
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    S.arguments(ap)
    ap.add_argument("--out", required=True)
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
    for name, body in (("numbers_rec_more.tex", L), ("tab_rec_short.tex", short_table(D, P, methods, adam, lam))):
        (Path(a.out) / name).write_text("% Generated by adam/recognized/report_numbers.py: do not edit.\n" + "\n".join(body) + "\n")
        print("wrote", name, len(body), "lines")


if __name__ == "__main__":
    main()
