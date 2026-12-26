#!/usr/bin/env python3
"""Tests of stats.py and figures.py. Every result here is invented, and the answer is known: from exact fractions, by brute force, or by construction.

  python3 adam/recognized/test_stats.py formulas        exact tails with fractions, Wilcoxon, Holm, intervals, price of tuning (three seconds)
  python3 adam/recognized/test_stats.py cells           from a result line to a figure: seeds, limits, ties, clocks, groups, held-out rows (five seconds)
  python3 adam/recognized/test_stats.py verdicts        the four conditions one by one, the 81 patterns of Section 6, two methods that do not share their fate, missing arms, settings
  python3 adam/recognized/test_stats.py chain [--out DIR]      64 invented tasks in the formats of suite.py, adam_star.py, rivals.py and timing.py, read by stats.py and figures.py as after the
                                                        real runs; the counts of the tables against a recount by plain loops. --out keeps tables and figures (they mean nothing)
  python3 adam/recognized/test_stats.py                 all of these (about three minutes on one core)
  python3 adam/recognized/test_stats.py bench           the development cells of the study against adam/tools/count.py and adam/dev2/recognized/audit_own_test.md
  python3 adam/recognized/test_stats.py recount DIR [--problems a,b]     REAL result files counted a second time, by plain loops that share nothing with stats.py; to run after the test
"""
import argparse, contextlib, gzip, io, itertools, json, math, re, sys, tempfile
from fractions import Fraction
from pathlib import Path
from unittest import mock

import numpy as np
import scipy.stats as ss

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stats as S  # noqa: E402

INF = math.inf
GRIT, MAT, ADAM = "grit:default", "ct_adam12:default", "adam_star"
ROW, MATRIX = S.ROW, S.MATRIX                          # their printed names


def check(name, got, want, tol=1e-9):
    ok = got == want if not isinstance(want, float) else (got == want or abs(got - want) <= tol * max(1, abs(want)))
    print("PASS" if ok else "FAIL", name, "" if ok else f"got {got}, expected {want}")
    check.bad += not ok


check.bad = 0


# ------------------------------------------------------------------ formulas
def tail(n, w):
    """Exact two-sided probability of at least w wins out of n for a fair coin (w > n / 2), from the row n of Pascal's triangle made by additions."""
    row = [1]
    for _ in range(n):
        row = [a + b for a, b in zip([0] + row, row + [0])]
    return Fraction(2 * sum(row[w:]), 2 ** n)


def formulas():
    level = Fraction(5, 100) / 8
    least = lambda n: next((w for w in range(n // 2 + 1, n + 1) if tail(n, w) < level), None)  # noqa: E731
    check("level: 5 % for eight tests", (S.LEVEL, len(S.REGISTERED), len(S.PRIMARY)), (float(level), 2, 4))
    check("wins needed, by fractions: 44 of 64 tasks, 37 of 53 families", [least(64), least(53)], [44, 37])
    check("the program finds the same, and for every number up to 70", [S.threshold(n) for n in range(1, 71)], [least(n) for n in range(1, 71)])
    check("the probabilities written in the design: 0.0037, 0.0081, 0.0055", [round(float(tail(*x)), 4) for x in ((64, 44), (64, 43), (53, 37))], [0.0037, 0.0081, 0.0055])
    check("36 families of 53 are not enough", tail(53, 36) > level, True)
    check("sign test against fractions, all counts up to 40", max(abs(S.sign_p(w, n - w) - float(tail(n, w))) for n in range(1, 41) for w in range(n // 2 + 1, n + 1)) < 1e-15, True)
    check("sign test, equal counts, none, both sides", [S.sign_p(7, 7), S.sign_p(0, 0), S.sign_p(2, 5) == S.sign_p(5, 2)], [1.0, 1.0, True])
    rng = np.random.default_rng(0)
    for n in (6, 13, 40):
        x = rng.normal(0.4, 1, n)
        check(f"Wilcoxon against scipy, {n} values", S.signed_ranks(x)[0], float(ss.wilcoxon(x, mode="exact").pvalue), 1e-8)
    x, law = rng.normal(-0.35, 1, 53), {0: 1}          # 53 families: number of subsets of {1, ..., 53} with a given sum, in integers
    for r in range(1, 54):
        law = {s: law.get(s, 0) + law.get(s - r, 0) for s in {*law, *(s + r for s in law)}}
    w = int(sum(r for r, v in zip(ss.rankdata(np.abs(x)), x) if v > 0))
    p = 2 * min(Fraction(sum(k for s, k in law.items() if s <= w), 2 ** 53), Fraction(sum(k for s, k in law.items() if s >= w), 2 ** 53))
    check("Wilcoxon, 53 values, in integers", (abs(S.signed_ranks(x)[0] - float(p)) < 1e-13, S.signed_ranks(x)[1]), (True, -1))
    x = [1.0, -1.0, 2.0, INF, INF, -INF, 0.0]          # ties, infinite values and a zero, against the 2^6 signs
    r = ss.rankdata(np.abs(x[:-1]))
    law = [sum(q for q, s in zip(r, sg) if s) for sg in itertools.product((0, 1), repeat=6)]
    w = sum(q for q, v in zip(r, x) if v > 0)
    check("Wilcoxon with ties, failures and a zero, against all the signs", S.signed_ranks(x)[0], float(min(1, 2 * min(np.mean([v <= w for v in law]), np.mean([v >= w for v in law])))))
    check("a failure has the largest rank: two small wins against one failure", S.signed_ranks([-0.1, -0.2, INF]), (1.0, 0))
    ps = [float(v) for v in rng.uniform(0, 0.02, 24)]  # Holm over 24 combinations: rejected at the level alpha by the step-down procedure if and only if the adjusted probability is at most alpha

    def rejected(alpha):
        out = set()
        for j, i in enumerate(sorted(range(24), key=lambda i: ps[i])):
            if ps[i] > alpha / (24 - j):
                break
            out.add(i)
        return out
    adj = S.holm(ps)
    check("Holm over 24: the step-down procedure at 200 levels", all(rejected(a) == {i for i in range(24) if adj[i] <= a} for a in np.linspace(0.001, 0.999, 200)), True)
    check("Holm, by hand", [round(p, 6) for p in S.holm([0.01, 0.04, 0.03, 0.005])], [0.03, 0.06, 0.06, 0.02])
    check("median of a win over a failure and a loss by failure", S.between([-INF, INF], 0.5), 0.0)
    check("quartiles with failures", [S.between([-INF, -1.0, 0.0, 1.0, INF], q) for q in (0.25, 0.5, 0.75, 0.1)], [-1.0, 0.0, 1.0, -INF])
    m = S.interval([[math.log(0.5)], [math.log(2.0)]])
    check("geometric mean", m[0], 1.0)
    check("its interval", [round(v, 6) for v in m[1:]], [0.5, 2.0])
    T = S.performance(np.array([[1.0, 2.0], [3.0, INF], [INF, INF]]))
    check("performance profile", [S.share(T[:, j], [1, 2]) for j in (0, 1)], [[2 / 3, 2 / 3], [0.0, 1 / 3]])
    check("break-even: 1 ms more, 2 passes of 1000 rows less", S.break_even({"v": 0.003, "rows": 1.0}, {"v": 0.002, "rows": 3.0}, 1000), 0.5)
    trials = [(2.0, 2.0), (8.0, 8.0), (INF, 100.0), (5.0, 5.0), (INF, 60.0), (3.0, 3.0)]       # price of tuning: every subset of k trials; one that fails costs the largest budget spent
    paid = [Fraction(c if c < INF else 100.0) for c, _ in trials]
    best = [sum(min(v) for v in itertools.combinations(paid, k)) / math.comb(6, k) for k in range(1, 7)]
    at = (40, 10, 5, 3, 2.4, 2.0, 1.9)
    check("price of tuning against all the subsets", [S.price(trials, x)[0] for x in at], [next((k for k, b in enumerate(best, 1) if b <= Fraction(x)), None) for x in at])
    check("its cost: k times the mean cost of a trial", S.price(trials, 2.0), (6, 178.0))


# ------------------------------------------------------------------ from a line to a figure
COL = ["passes", "loop_seconds", "relative_gap", "matrix_passes", "updates", "other_reads", "arithmetic"]


def line(problem, method, at, slow=1e-3, seeds_=range(10, 20), end=100.0, **more):
    """A result line. at: passes at which all the gaps are reached (None: never), or {gap: passes}; `slow` seconds per pass; `end`: passes of a run that misses a gap."""
    if not isinstance(at, dict):
        at = {1e-10: at}
    pts = [[0, 0, 1.0, 0, 0]] + [[p, p * slow, g, 0, i + 1] for i, (g, p) in enumerate(sorted(at.items(), reverse=True)) if p is not None]
    if None in at.values():
        pts.append([end, end * slow, 0.5 if len(pts) == 1 else pts[-1][2], 0, 99])
    m, _, track = method.partition(":")
    return dict(dict(problem=problem, lam_name="main", method=m, track=track or "tuned", n=1000, d=10, K=2, runs=[{"seed": s, "status": "complete", "points": [list(q) for q in pts]} for s in seeds_]), **more)


def data(lines, **more):
    """The lines, without files."""
    D = S.Data("invented", **more)
    for x in lines:
        S.add_line(D, x["problem"], x, bool(x.get("timed")))
    return D


def cells():
    import core, sizes, suite  # noqa: E401
    check("registered methods, references: the same names as in suite.py", (S.REGISTERED, S.REFERENCE), (tuple(m + ":default" for m in suite.REGISTERED), {a + ":default": b + ":default" for a, b in suite.REFERENCE.items()}))
    here = {f: (Path(__file__).resolve().parent / f).read_text() for f in ("stats.py", "figures.py", "suite.py", "sizes.py")}
    check("the printed names: typed once, in stats.py", {f: [t.count(w) for w in (f'"{S.ROW}"', S.LINEAR, S.QUADRATIC, S.MATRIX)] for f, t in here.items()}, {f: [1] * 4 if f == "stats.py" else [0] * 4 for f in here})
    check("the first form alone, and Laplace propagation once grit.py has it: the same names as in suite.py", [m + ":default" for m in suite.VARIANT], [S.VARIANT, S.LAPLACE][:1 + ("laplace" in sizes.grit_forms())])
    p, L = "invented_0", S.LAPLACE
    D = data([line(p, GRIT, 2.0), line(p, L, 3.0), line(p, "bp_nim", 4.0), line(p, "grit_compiled:default", 2.0, timed=True), line(p, "laplace_compiled", 6.0, timed=True), line(p, "pub_saga_compiled", 9.0, timed=True)])
    check("Laplace propagation is a published row method in every list, NIM one in numpy", [S.kinds(D)[k] for k in ("rows", "numpy")], [[L, "pub_saga"], ["bp_nim"]])
    check("... it enters the oracle and the best published method, and has no numpy seconds", ([L in S.everyone(D, GRIT, u) for u in ("reads", "seconds")], [(c["method"], c["v"]) for x in S.main_table(D, 1e-3, [p])[1] for c, h in zip(x["cells"], S.main_table(D, 1e-3, [p])[0]) if h[1] == "published"],
                                                                                                  D.value(p, "main", L, 1e-3, "seconds_numpy")), ([True, True], [(L, 0.006)], None))
    check("lines from one version of a program; from two: said", [S.mixed(data([line("invented_0", GRIT, 2.0, files={"grit.py": "a"}), line("invented_1", GRIT, 2.0, files={"grit.py": v})]), (GRIT, ADAM), ["invented_0", "invented_1"])
                                                                  for v in "ab"], [[], [f"{ROW}: 2 versions of its program in these lines (on 1, 1 tasks); a frozen program has one"]])
    check("rule of the reference value, reporting seeds: those of the harness", (S.CERT_FACTOR, S.SEEDS), (float(core.CERT_FACTOR), tuple(suite.harness.SEEDS)))
    two, own = ["invented_0", "invented_1"], ["own_newton:default", "own_lbfgs:default"]
    D = data([*(line(p, GRIT, 2.0) for p in two), *(line(p, m, 2.0, timed=True) for p in two for m in ("grit_compiled:default", "own_lbfgs_compiled:default")), line("invented_0", "pub_saga", 3.0),
              line("invented_1", "pub_saga", 3.0, runs=[], error="not applicable: too large"), line("invented_0", "own_newton_compiled:default", 1.0, timed=True), line("invented_0", "bp_nim", 5.0), line("invented_0", "bp_nim:default", 6.0)])
    check("holes: a method that has figures on one task and none on the other, with the reason of its line; its two tracks apart", S.holes(D, two),
          [("bp_nim", "runs", "", ["invented_1"]), ("bp_nim:default", "runs", "", ["invented_1"]), ("own_newton:default", "seconds", "", ["invented_1"]), ("pub_saga", "runs", "not applicable: too large", ["invented_1"])])
    q = S.best_of(D, GRIT, own, 1e-3, "seconds", two)
    check("the best standard solver where one of them is missing on a task: counted, and the hole is said", (q["win"], q["loss"], q["tie"], q["holes"], S.best_of(D, GRIT, own[1:], 1e-3, "seconds", two)["holes"]),
          (0, 1, 1, {"own_newton:default": 1}, {}))
    names, none = S.expected(), S.Data("")
    e = [S.tasks()[p]["expected"] for p in names]
    check("suite A: 64 tasks, 53 families, 11 tasks with D > 1024", (len(names), len({S.family(p) for p in names}), sum((x["K"] - 1) * x["d"] > 1024 for x in e)), (S.PRIMARY_N, S.PRIMARY_FAMILIES, 11))
    r = [Fraction(x["n"], (x["K"] - 1) * x["d"]) for x in e]
    check("rows per unknown, in fractions: 24, 29 and 11 tasks", [sum(v < 10 for v in r), sum(10 <= v <= 100 for v in r), sum(v > 100 for v in r)], [24, 29, 11])
    for who, c in (("stats.py", [S.groups(none, p)["rows per unknown"] for p in names]), ("sizes.py", [sizes.rows_per_unknown(x["n"], x["d"], x["K"])[1] for x in e])):
        check(f"{who} finds the same", [c.count(k) for k in S.DECIDED["rows per unknown"]], [24, 29, 11])
    check("Adam in the metric is not planned on the three largest tasks by n d K", sorted(p for p in names if not sizes.planned("adam_metric", p)), sorted(sorted(names, key=lambda p: -math.prod(S.tasks()[p]["expected"][k] for k in "ndK"))[:3]))
    check("24 combinations for Holm", len(S.PRIMARY) * sum(map(len, S.DECIDED.values())), 24)
    check("the tasks that the matrix method may forfeit: its two largest sets of matrices", sorted(p for p, x in zip(names, e) if sizes.alone(x["d"], x["K"])), sorted("cc18_" + t for t in S.FORFEIT["ct_adam12"]))
    check("tasks with the long limit of time, without numpy seconds: isolet, Fashion-MNIST, Devnagari-Script, CIFAR_10, Internet-Advertisements", [p[5:] for p in names if S.slow(none, p)],
          ["146825", "167121", "167124", "167125", "3481"])

    def refused(f, *a):
        try:
            f(*a)
        except PermissionError:
            return True
        return False
    with tempfile.TemporaryDirectory() as t:
        d = Path(t) / "x"
        d.mkdir()

        def load(lines):
            (d / "x.jsonl").write_text("\n".join(json.dumps(x) for x in lines))
            return S.read_results(t)
        for p in (names[0], "promise_sonar", "somewhere_else"):      # fresh, fresh, unknown
            check(f"{p}: refused while the method is not frozen", refused(load, [line(p, GRIT, 2.0)]), S.locked() is not None)
        check("an opened task and an invented one are read", refused(load, [line("cc18_28", GRIT, 2.0), line("invented_0", GRIT, 2.0)]), False)
        half = [line("invented_8", GRIT, 2.0, seeds_=v, seeds=list(v)) for v in (range(10, 15), range(15, 20))]
        (d / "_job-1.jsonl.gz").write_bytes(gzip.compress((json.dumps(half[0]) + "\n").encode()))
        D = load([half[1], dict(half[1], runs=[], error="x")])
        (d / "_job-1.jsonl.gz").unlink()
        check("seeds of two jobs, one of them compressed; an error hides nothing", D.value("invented_8", "main", GRIT, 1e-3, "reads")["n"], 10)
        # the clock of a problem: the row method takes 2 s in the main line and 4 s in another one, where a published method takes 6 s: 3 s on the main clock
        timed = lambda m, at, slow, k: line("invented_6", m, at, slow, timed=True, line=k, kind=f"published{k}" if k else "main")  # noqa: E731
        D = load([timed("grit_compiled:default", 2.0, 1.0, 0), timed("grit_compiled:default", 2.0, 2.0, 1), timed("pub_saga_compiled", 3.0, 2.0, 1), timed("pub_sag_compiled", 3.0, 2.0, 2)])
        check("two timed lines, one clock; a line without the row method is left out", ([D.value("invented_6", "main", m, 1e-3, "seconds")["v"] for m in (GRIT, "pub_saga")],
                                                                              D.value("invented_6", "main", "pub_sag", 1e-3, "seconds"), D.no_clock), ([2.0, 3.0], None, ["invented_6 main line 2"]))
        bare = lambda m, k: {a: b for a, b in dict(timed(m, 1.0, 1.0, k), error="not applicable: no point").items() if a != "runs"}  # noqa: E731
        some = [timed("grit_compiled:default", 2.0, 1.0, 0), bare("pub_saga_compiled", 0), timed("own_newton_compiled:default", 5.0, 1.0, 0), timed("grit_compiled:default", 2.0, 2.0, 1), timed("pub_saga_compiled", 3.0, 2.0, 1),
                bare("own_newton_compiled:default", 1), bare("pub_sag_compiled", 0), *(dict(timed(m, 4.0, 1.0, 0), problem="invented_7") for m in ("grit_compiled:default", "own_newton_compiled:default", "pub_sag_compiled", "pub_saga_compiled"))]
        for text, L in (("", some), (", in the other order", some[::-1])):
            D = load(L)
            check("timed lines without runs, only with a reason: they hide no figure and the reason is said" + text, ([D.value("invented_6", "main", m, 1e-3, "seconds")["v"] for m in (GRIT, "pub_saga", "own_newton:default")],
                  D.value("invented_6", "main", "pub_sag", 1e-3, "seconds"), D.no_clock, S.holes(D, ["invented_6", "invented_7"])), ([2.0, 3.0, 5.0], None, [], [("pub_sag", "seconds", "not applicable: no point", ["invented_6"])]))

    # seeds, limits, choices
    fig = lambda D, p, m, t, u="reads": (f := D.value(p, "main", m, t, u)) and f["v"]  # noqa: E731
    D = data([line("invented_0", ADAM, 7.0, choice={"target": 1e-3, "unit": "passes"}), line("invented_0", ADAM, 5.0, choice={"target": 1e-6, "unit": "passes"})])
    check("one configuration per gap; a gap of a source takes that of the next smaller gap, a gap of the test never", [fig(D, "invented_0", ADAM, t) for t in (1e-3, 1e-6, 2e-3, 1e-2)], [7.0, 5.0, 7.0, None])
    x, y = line("invented_1", ADAM, 3.0), line("invented_1", MAT, 3.0)
    x["runs"][5:], y["runs"][6:] = line("invented_1", ADAM, None)["runs"][5:], line("invented_1", MAT, None)["runs"][6:]
    D = data([x, y])
    check("five seeds of ten: a failure; six are enough", [fig(D, "invented_1", m, 1e-3) for m in (ADAM, MAT)], [INF, 3.0])
    cut = line("invented_2", ADAM, 3.0)
    for q in cut["runs"]:
        q["status"], q["points"] = "stopped: reached 0.001", [[3.0, 1, 9e-4, 0, 1]]
    D = data([cut])
    check("a run stopped at 1e-3 says nothing at 1e-6", [fig(D, "invented_2", ADAM, t) for t in (1e-3, 1e-6)], [3.0, None])
    check("arithmetic from the cost of a pass", fig(data([line("invented_5", ADAM, 4.0, arithmetic_per_pass=1e6)]), "invented_5", ADAM, 1e-3, "arithmetic"), 4e6)
    far = line("invented_9", MAT, 60.0, point_columns=COL, f0=1.0, fref=0.5, abs_target=1e-3, cert=1e-9)
    for r in far["runs"]:
        r["points"] = [[0, 0, 1.0, 0, 0, 0, 0], [60.0, 1, 1e-3, 30.0, 1, 2.0, 5.0], [80.0, 2, 1e-7, 50.0, 1, 2.0, 9.0]]
    D = data([far])
    check("reads = rows + matrix passes + other looks; the limit of 100 is in reads for reads and arithmetic", [fig(D, "invented_9", MAT, *x) for x in ((1e-3, "reads"), (1e-6, "reads"), (1e-6, "rows"), (1e-3, "arithmetic"), (1e-6, "arithmetic"))], [92.0, INF, 80.0, 5.0, INF])
    lone = [line("invented_9", ADAM, {t: 2.0}, choice={"target": t, "unit": "passes"}) for t in (1e-6,)]
    check("the line of Adam for a gap of the test is missing: a hole, never the choice of a smaller gap", [fig(data(lone), "invented_9", ADAM, t) for t in (1e-3, 1e-2, 2e-4, 1e-6)], [None, None, 2.0, 2.0])
    r = S.compare(data(lone + [line("invented_9", GRIT, 3.0)]), GRIT, ADAM, 1e-3, "reads", ["invented_9"])
    check("... and the comparison names the task as missing", (r["n"], r["missing"]), (0, ["invented_9"]))
    both = [line("invented_9", GRIT, 2.0, point_columns=COL + ["formed"]), line("invented_9", ADAM, 3.0)]
    for r in both[0]["runs"]:
        r["points"] = [[0, 0, 1.0, 0, 0, 0, 0, 0], [2.0, 1, 1e-3, 0.1, 1, 0.0, 5.0, 1.5], [4.0, 2, 1e-7, 0.1, 1, 0.0, 9.0, 2.5]]
    E = data(both)
    check("strict: the rows of the matrix counted once more, for ours only", [fig(E, "invented_9", m, t, u) for m, t, u in ((GRIT, 1e-3, "reads"), (GRIT, 1e-3, "strict"), (GRIT, 1e-6, "strict"), (ADAM, 1e-3, "strict"))], [2.1, 3.6, 6.6, 3.0])
    check("... won in reads, lost in the strict count", [(x["win"], x["loss"]) for x in (S.compare(E, GRIT, ADAM, 1e-3, u, ["invented_9"]) for u in ("reads", "strict"))], [(1, 0), (0, 1)])
    check("Adam's costs times 0.9, times 0.6: won, lost; ours is not touched", [[(x["win"], x["loss"]) for x in [S.compare(S.eased(E, f), GRIT, ADAM, 1e-3, "reads", ["invented_9"])]][0] for f in (0.9, 0.6)] + [S.eased(E, 0.6).value("invented_9", "main", GRIT, 1e-3, "reads")["v"]], [(1, 0), (0, 1), 2.1])
    check("targets of the sources", [D.gap("invented_9", "main", t) for t in ("abs", "opt:1e-06")], [0.002, 1e-6])
    check("a reference value is good for the gaps 100 times above its certificate", [D.valid("invented_9", "main", t) for t in (1e-6, 1e-7, 2.1e-7)], [True, False, True])

    # seconds: where they come from
    P = ["invented_3", "invented_4"]
    D = data([line(p, m + c, v, 1.0, timed=bool(c)) for c in ("", "_compiled") for p, m, v in ((P[0], "grit", 1.0), (P[0], ADAM, 1.09), (P[1], "grit", 1.0), (P[1], ADAM, 1.11))])
    check("a tie within 10 % in seconds only", [(x["win"], x["tie"]) for x in (S.compare(D, "grit", ADAM, 1e-3, u, P) for u in ("reads", "seconds"))], [(2, 0), (1, 1)])
    D = data([line("invented_7", m, v, 1.0, timed=True) for m, v in (("ct_adam12_compiled:default", 1.0), ("ct_adam12r:default", 2.0), (ADAM, 3.0))])
    check("compiled code does not meet numpy code: then numpy on both sides, the matrix method by its numpy program", [(v["v"], v["how"]) for v in D.two("invented_7", "main", MAT, ADAM, 1e-3, "seconds")], [(2.0, "numpy"), (3.0, "numpy")])
    D = data([line("invented_7", m, 1.0, 1.0) for m in (GRIT, MAT, ADAM, "pub_saga")] + [line("invented_7", "own_lbfgs_compiled:default", 1.0, 1.0, timed=True)])
    check("the loop seconds of the runs are not seconds", [fig(D, "invented_7", m, 1e-3, "seconds") for m in (GRIT, MAT, ADAM, "pub_saga")], [None] * 4)
    check("unless they are asked for (development data)", data([line("invented_7", "saga", 1.0, 1.0)], pool=True).value("invented_7", "main", "saga", 1e-3, "seconds")["how"], "pool")
    check("a method that exists in the timings only", (fig(D, "invented_7", "own_lbfgs:default", 1e-3, "seconds"), fig(D, "invented_7", "own_lbfgs:default", 1e-3), "own_lbfgs:default" in D.methods()), (1.0, None, True))

    # failures in seconds, for each method apart
    def seconds(ours, end, m=GRIT, adam="complete", mine="complete", tick=False):
        """Adam does not arrive; its runs lasted `end` seconds; tick: the flag "undecided" of adam_star.py; adam, mine: how the runs ended."""
        A = line("invented_0", ADAM + "_compiled", None, 1.0, end=end, timed=True, choice={"target": 1e-3, "unit": "seconds"}, **({"undecided": True} if tick else {}))
        B = line("invented_0", S.compiled_of(m), ours, 1.0, timed=True)
        for x, how in ((A, adam), (B, mine)):
            for r in x["runs"]:
                r["status"] = how
        r = S.compare(data([A, B]), m, ADAM, 1e-3, "seconds", ["invented_0"])
        return "won" if r["win"] else "lost" if r["loss"] else "undecided" if r["undecided"] else "tied"
    slow, fast, half = {1e-3: 1.0, 1e-6: 2.0}, {1e-3: 0.5, 1e-6: 1.0}, {1e-3: 1.0, 1e-6: None}      # ours needs 1 s and 2 s: Adam must have lasted 10 s
    check("Adam fails after 12 s at its limit of passes, ours needs 1 s and 2 s", seconds(slow, 12.0, tick=True), "won")
    check("after 9 s, at its limit of passes, at a limit of time, by itself", [seconds(slow, 9.0, tick=True), seconds(slow, 9.0, adam="stopped: time limit"), seconds(slow, 9.0)], ["undecided"] * 3)
    check("it stopped before 1.1 times our seconds, at twice, or diverged at once", [seconds(slow, 1.05), seconds(slow, 2.0), seconds(slow, 0.5, adam="diverged")], ["undecided", "undecided", "won"])
    check("ours misses 1e-6: five times our seconds to 1e-3", [seconds(half, 6.0, tick=True), seconds(half, 4.0, tick=True)], ["won", "undecided"])
    check("the same runs of Adam: enough against the faster method, undecided against the slower one", [seconds(fast, 9.0, tick=True), seconds(slow, 9.0, MAT, tick=True)], ["won", "undecided"])
    check("both fail: a tie; ours cut by a limit of time: lost, even if Adam fails too", [seconds(None, 9.0), seconds(None, 9.0, mine="stopped: time limit")], ["tied", "lost"])

    # what no sentence may rest on: seeds, reference value; and timed runs that are not the counted ones
    def note(*lines):
        """The notes of a comparison on one problem that refuse, by the first words, and the one on the timings."""
        r = S.compare(data(lines), GRIT, ADAM, 1e-3, "seconds" if any(x.get("timed") for x in lines) else "reads", ["invented_0"])
        return [k.split()[0] for k in (*S.REFUSE, "the timed runs do not arrive after the reads of the counted runs") if k in r["notes"]], S.unfinished([r], 1) != []
    A, one = line("invented_0", ADAM, 5.0), lambda v, **k: line("invented_0", GRIT, 2.0, seeds_=v, **k)  # noqa: E731
    check("the ten reporting seeds; eight of them; ten others", [note(one(v), A) for v in (range(10, 20), range(10, 18), range(10))], [([], False), (["not"], True), (["not"], True)])
    clock = lambda v, at=2.0: [line("invented_0", "grit_compiled:default", at, seeds_=v, timed=True), line("invented_0", ADAM + "_compiled", 5.0, timed=True)]  # noqa: E731
    check("timed on three of the seeds, all ten counted; nine counted; timed on another seed", [note(one(c), A, *clock(t)) for c, t in ((range(10, 20), (10, 11, 12)), (range(10, 19), (10, 11, 12)), (range(10, 20), range(9, 19)))],
          [([], False), (["not"], True), (["not"], True)])
    check("the timed runs arrive after 3 reads, the counted ones after 2: said, not refused", note(one(range(10, 20)), A, *clock(range(10, 20), 3.0)), (["the"], False))
    check("the same, seed by seed", S.same_runs(data([one(range(10, 20)), *clock((10, 11), 3.0)]), GRIT, ["invented_0"])[1], ("invented_0", 1e-3, 11, 1.5))
    low = lambda g: dict(one(range(10, 20)), runs=[dict(x, points=x["points"] + [[9.0, 9e-3, g, 0, 9]]) for x in one(range(10, 20))["runs"]])  # noqa: E731
    ref = lambda f: line("invented_0", ADAM, 5.0, f0=1.0, fref=f)  # noqa: E731
    check("a run below the reference value: by 1e-12 of the scale, by 1e-9", [note(low(-g), A) for g in (1e-12, 1e-9)], [([], False), (["reference"], True)])
    check("lines made with two reference values: apart by 1e-14, by 1e-9", [note(one(range(10, 20), f0=1.0, fref=0.5), ref(0.5 + e)) for e in (1e-14, 1e-9)], [([], False), (["reference"], True)])

    # the best of several, oracle, main table, memory, reference program, bound of the tuning
    P = ["invented_10", "invented_11", "invented_12"]
    v = {GRIT: (2.0, 5.0, None), "pub_saga": (4.0, 4.0, 3.0), "pub_sdca": (3.0, None, 6.0), "pub_sagP": (1.0, 9.0, 9.0), ADAM: (8.0, 10.0, 10.0), "lbfgs:default": (9.0, 9.0, 9.0)}
    D = data([line(p, m, x) for m, xs in v.items() for p, x in zip(P, xs)][:-1])                    # lbfgs was not run on the third one
    o = S.oracle(D, GRIT, ["pub_saga", "pub_sdca", ADAM, "lbfgs:default"], 1e-3, "reads", P)
    check("oracle: the best others need 3, 4 and 3, ours 2, 5 and never: first on 1 of 3, median ratio 5/4, one absence", (o["first"], o["n"], round(o["median"], 12), o["absent"]), (1, 3, 1.25, {"lbfgs:default": 1}))
    check("the kinds of methods", S.kinds(D), {"adam": [], "standard": [], "rows": ["pub_saga", "pub_sdca"], "metric": ["pub_sagP"], "numpy": ["lbfgs:default"]})
    check("the others of the oracle: reads, seconds, seconds in numpy", [len(S.everyone(D, GRIT, u)) for u in ("reads", "seconds", "seconds_numpy")], [5, 4, 4])
    L = [line("invented_0", GRIT, {1e-3: 2.0, 1e-6: 4.0}, point_columns=COL), line("invented_0", "grit_ref:default", {1e-3: 2.0, 1e-6: 5.0}, seeds_=(10, 11, 12)),
         line("invented_0", ADAM, 9.0, choice={"target": 1e-3, "unit": "passes"}, best_of_five=6.0, cfg={"avg": "ema1", "nest": 1}, edge=["largest beta2"], summary={"passes": 9.0, "seconds": 1.0}),
         line("invented_0", ADAM + "_compiled", 9.0, 2e-3, timed=True, choice={"target": 1e-3, "unit": "seconds"}), line("invented_0", "grit_compiled:default", {1e-3: 2.0, 1e-6: 4.0}, 3e-3, timed=True),
         line("invented_0", "sklearn_lbfgs:default", 5.0, 1e-3, timed=True), line("invented_0", "own_newton_compiled:default", 4.0, 1e-3, timed=True), line("invented_0", "pub_sdca", 3.0)]
    for r in L[0]["runs"]:
        r["memory_floats"] = 500
        r["points"] = [q + [0.5, 3e6 * q[0]] for q in r["points"]]
    D = data(L)
    c, t = S.main_table(D, 1e-3, ["invented_0"])
    check("main table: columns", [x[1] for x in c], [ROW, MATRIX, "Adam", "Point-SAGA", "SPDHG", "dual asc.", "SAGA", ROW, MATRIX, "Adam", "standard", "published", ROW, "Adam"])
    check("main table: figures (reads with the other looks, seconds, multiplications)", [f and round(f["v"], 9) for f in t[0]["cells"]], [2.5, None, 9.0, None, None, 3.0, None, 0.006, None, 0.018, 0.004, None, 6e6, None])
    check("main table: the best standard solver has a name; memory in bytes, Adam with its average", (t[0]["cells"][10]["method"], t[0]["memory"]), ("own_newton:default", (4000.0, 8.0 * 3 * 10)))
    star = "* " * (sizes.grit_engine(1000, 10, 2) != "ramp")                                       # a task where grit runs its second form carries a star
    check("main table as text", S.show_table(D, 1e-3, ["invented_0"]).splitlines()[-1].split(), f"invented_0 {star}1000 10 2 2.5 . 9 . . 3 . 6 . 18 4 . 6 . 4 0.24 0".split())
    E = data([line("invented_0", "grit_compiled:default", 2.0, 3.0, timed=True), line("invented_0", ADAM + "_compiled", 6.0, 0.5, timed=True)])      # 6 s against 3 s, 2,000 rows against 6,000
    check("break-even cost of a row, for every task: 3 s for 4,000 rows", round(S.main_table(E, 1e-3, ["invented_0"])[1][0]["break_even"], 9), 750.0)
    v = S.implementation(D, GRIT, ["invented_0"])
    check("reads of the program over reads of its reference: three seeds, three gaps", (len(v), [round(x[3], 12) for x in v[::3]]), (9, [1.25, 1.25, 0.9]))
    check("the bound that favours Adam: 6 reads for 9", [fig(x, "invented_0", ADAM, 1e-3) for x in (D, S.favoured(D))], [9.0, 6.0])
    check("what the tuning chose", S.choices(D, ["invented_0"]), {(1e-3, "passes"): (1, 1, {"largest beta2": 1})})
    H = line("invented_0", GRIT, {1e-2: 1.0, 1e-3: 2.0, 1e-6: 4.0}, seeds_=(10,))                    # final error 0.1; within half a point from the second value on
    H["runs"][0]["held"] = [[1.0, 0.5, 0.2], [2.0, 0.5, 0.104], [4.0, 0.5, 0.1]]
    check("held-out accuracy settled after 2 reads, at the gap 1e-3", S.settled(S.held_runs(data([H]), "invented_0", "main", [GRIT])), {GRIT: (2.0, 2.0, 1e-3)})
    v = S.usefulness(data([H, line("invented_0", "grit_compiled:default", 4.0, 3e-3, timed=True)]), ["invented_0", "invented_1"])
    check("the same in reads, seconds and gap; nothing for the methods and the problems without these figures", (v[GRIT], v[MAT], v["adam_star"]), ([(2.0, 6e-3, 1e-3)], [None], [None]))


# ------------------------------------------------------------------ verdicts
def family_of(i):
    return f"f{i // 2 if i < 22 else i}"               # 64 tasks, 53 families: eleven of two tasks


WIN = [0.5] * 50 + [1.5] * 14                          # 50 tasks, 39 families: every condition is true
LOSE = [1 / v for v in WIN]
OPEN = [0.5] * 32 + [1.5] * 32
SETTINGS = {"main": ("cc18", "main"), "ill": ("cc18", "ill"), "rms": ("cc18rms", "main")}


def world(change=None, drop=None, numpy=None):
    """Invented results of the whole test on 64 tasks, with one seed. change: {(method, setting, gap, unit): 64 ratios ours / Adam} (INF: ours does not arrive; None: Adam does not arrive,
    for both methods), WIN everywhere else; settings: those of SETTINGS, and "metric" (the row method against Adam in its metric). numpy: the ratios of the matrix method in numpy seconds, by
    default those of the compiled code. drop(line): True for the lines that are left out."""
    change, L, G, both = change or {}, [], ((1e-3, 4.0), (1e-6, 40.0)), ("grit", "ct_adam12")
    for i in range(64):
        for s, (suite, lam) in SETTINGS.items():
            p, cost = f"{suite}_inv{i}", {}
            for g, a in G:
                for u in ("reads", "seconds"):
                    r = {m: change.get((m, s, g, u), WIN)[i] for m in both}
                    cost[ADAM, g, u] = None if None in r.values() else a
                    cost.update({(m, g, u): None if x == INF else a * (0.5 if x is None else x) for m, x in r.items()})
                    metric = change.get(("grit", "metric", g, u))
                    cost["adam_metric", g, u] = cost[ADAM, g, u] if metric is None else cost["grit", g, u] / metric[i]
            for u, c, slow in (("reads", "", 1.0), ("seconds", "_compiled", 1e-3)):
                more = dict(lam_name=lam, seeds_=(10,), timed=u == "seconds")
                L += [line(p, f"{m}{c}:default", {g: cost[m, g, u] for g, _ in G}, slow, arithmetic_per_pass=1.5e6, **more) for m in both]
                L += [line(p, A + c, {g: cost[A, g, u]}, slow, end=1e6 if c else 100.0, choice={"target": g, "unit": "seconds" if c else "passes"}, arithmetic_per_pass=1e6, **more)
                      for g, _ in G for A in ((ADAM, "adam_metric") if s == "main" else (ADAM,))]
            if s == "main":
                more = dict(seeds_=(10,), timed=True)
                L.append(line(p, "ct_adam12r:default", {g: a * numpy[i] if numpy else cost["ct_adam12", g, "seconds"] for g, a in G}, 1e-2, **more))
                L += [line(p, ADAM, {g: cost[ADAM, g, "seconds"]}, 1e-2, choice={"target": g, "unit": "seconds"}, end=1e6, **more) for g, _ in G]
                L.append(line(p, "lbfgs:default", 9.0, seeds_=(10,)))                              # the declared difficulty: easy
                L.append(line(p, "own_lbfgs_compiled:default", {1e-3: 1.0 if i < 40 else 30.0, 1e-6: 10.0 if i < 7 else 300.0}, 1e-3, **more))      # against the row method: 2 ms (50 tasks), 6 ms; 20 ms, 60 ms
    return data([x for x in L if not (drop and drop(x))])


def verdicts():
    keep = S.BOOT, S._TASKS, S.FORFEIT, S.SEEDS
    S.BOOT, S.SEEDS = 100, (10,)                       # the intervals decide nothing: fewer draws; one seed in the invented world
    S.draws.cache_clear()
    P = [f"cc18_inv{i}" for i in range(64)]
    S._TASKS = {f"{s}_inv{i}": {"suite": s, "status": "opened", "family": family_of(i), "title": f"task {i}"} for i in range(64) for s in ("cc18", "cc18rms")}

    # 1. the conditions one by one: tasks, families, Wilcoxon, median ratio; x = log ratios
    def state(x, fam=family_of):
        rows = [dict(problem=str(i), family=fam(i), a=INF if q == INF else math.exp(max(q, -1e3) if q > -INF else 0), b=INF if q == -INF else 1.0, a_end=9, b_end=9, x=q, groups={}) for i, q in enumerate(x)]
        z = S.summary(rows)
        z.update(groups={(g, c): S.summary([]) for g in S.DECIDED for c in S.DECIDED[g]}, unit="reads", target=1e-3)
        return S.judge([z])[0]
    g, b, each = math.log(0.6), math.log(1.3), str
    q = state([g] * 44 + [b] * 20)
    check("44 wins of 64 tasks but 33 of 53 families: the second condition alone is false", (q["conditions"], q["state"], q["family_win"]), ((True, False, True, True), "open", 33))
    q = state([g, g] * 3 + [g, b] * 3 + [b, b] * 5 + [g] * 34 + [b] * 8)
    check("43 wins of 64 tasks and 40 families: the first condition alone is false", (q["conditions"], q["state"], q["win"], q["family_win"]), ((False, True, True, True), "open", 43, 40))
    q = state([-0.25] * 50 + [3.0] * 14)               # 39 families won by a ratio of 0.78, 14 lost by a ratio of 20: the 14 largest ranks are against us
    check("50 wins by little, 14 losses by much: Wilcoxon alone is false", (q["conditions"], q["state"], q["wilcoxon"]["extreme"][0] > 0.05), ((True, True, False, True), "open", True))
    q = state([math.log(0.82)] * 50 + [0.1] * 14)
    check("a median ratio of 0.82: the last condition alone is false", (q["conditions"], q["state"]), ((True, True, True, False), "open"))
    q = state([g] * 44 + [b] * 20, each)
    check("44 wins of 64 families: better", (q["conditions"], q["state"], q["need"], q["family_need"]), ((True,) * 4, "better", 44, 44))
    check("43 wins of 64; 43 wins and 21 ties", [state([g] * 43 + [v] * 21, each)["state"] for v in (b, 0.0)], ["open", "open"])
    check("44 wins and 20 ties", state([g] * 44 + [0.0] * 20, each)["state"], "better")
    check("the median ratio may be 0.80 exactly", state([math.log(0.80)] * 50 + [0.1] * 14)["state"], "better")
    check("the roles exchanged: worse only if the four conditions hold for Adam", [state([-v for v in x])["state"] for x in ([g] * 50 + [b] * 14, [g] * 44 + [b] * 20, [math.log(0.82)] * 50 + [0.1] * 14)], ["worse", "open", "open"])
    q = state([-INF] * 50 + [INF] * 14)
    check("failures only: counted, never a ratio", (q["state"], q["mean"], S.fr(q["quartiles"][1])), ("better", (None, None, None), "[only ours arrives]"))

    # 2. the sentences, for the 81 patterns of the four states: every test is said once and only once
    D0 = world()
    say = lambda D, m, **k: S.everything(D, m, ADAM, P, "main", **k)  # noqa: E731
    V, W = say(D0, GRIT), say(D0, MAT)
    check("the invented world: both methods win the four tests, 50 tasks and 39 families", [[(r["win"], r["loss"], r["family_win"], r["families"], r["state"]) for r in v["rs"]] for v in (V, W)], [[(50, 14, 39, 53, "better")] * 4] * 2)
    end = "is more efficient than tuned Adam on this suite, in reads of the data and in seconds, to a gap of 1e-3 and 1e-6 [softmax regression, linear in its parameters; ridge 1/n, centred columns]."
    check("the row method, the four tests", (V["sentences"], V["missing"]), ([f"In compiled code, {ROW} " + end], []))
    check("the matrix method, the four tests, and numpy agrees", (W["sentences"], W["missing"]), ([f"In compiled code, {MATRIX} " + end], []))
    wrong, names = [], ("1e-3", "1e-6")
    for st in itertools.product(("better", "open", "worse"), repeat=4):                              # order of S.PRIMARY: 1e-3 reads, 1e-3 seconds, 1e-6 reads, 1e-6 seconds
        text = S.sentences([dict(a, state=s, groups={}) for a, s in zip(V["rs"], st)], ROW, None, V["arithmetic"], V["standard"], None)[0]
        t, every = " | ".join(text), st == ("better",) * 4
        at = lambda u, s: [n for n, x in zip(names, st[u::2]) if x == s]  # noqa: E731
        (rb, ro, rw), (sb, so, sw) = ([" and ".join(at(u, s)) for s in ("better", "open", "worse")] for u in (0, 1))
        want = {f"{ROW} is more efficient than tuned Adam on this suite": every, f"{ROW} reads the data fewer times than tuned Adam to a gap of {rb}, with less arithmetic on 50 of 64 tasks": rb and not every,
                "and is not faster": rb and not sb, f"n compiled code, {ROW} is faster than tuned Adam to a gap of {sb}; at": sb and not every, f"a standard solver (L-BFGS, Newton, SAGA) is faster than {ROW} on": sb and not every,
                f"uned Adam is better than {ROW} in reads of the data to a gap of {rw}": rw, f"n compiled code, tuned Adam is better than {ROW} in seconds to a gap of {sw}": sw,
                f"o difference shown between {ROW} and tuned Adam in reads of the data at a gap of {ro}": ro, f"n compiled code, no difference shown between {ROW} and tuned Adam in seconds at a gap of {so}": so}
        wrong += [(st, k) for k, v in want.items() if (k in t) != bool(v)]
        wrong += [(st, len(text))] if len(text) != (1 if every else sum(map(bool, (rb, ro, rw, sb, so, sw)))) else []
    check("the 81 patterns of Section 6", wrong, [])
    v = S.sentences([dict(a, state=s, groups={}) for a, s in zip(V["rs"], ("open", "better", "open", "open"))], ROW, None, V["arithmetic"], V["standard"], None)
    check("seconds at one gap: the count against the standard solvers is in the same sentence", f"faster than tuned Adam to a gap of 1e-3; at this gap a standard solver (L-BFGS, Newton, SAGA) is faster than {ROW} on 40 of 64 tasks [" in v[0][0], True)
    check("and next to the tests at 1e-6 in every case", V["facts"][-1], f"gap 1e-6: the best standard solver is faster than {ROW} on 7 of 64 tasks, slower on 57, within 10 % on 0")
    v = S.sentences([dict(a, state="open", groups={("difficulty", "up to 20"): {"n": 30, "win": 28, "loss": 2, "state": "better"}}) for a in V["rs"]], ROW, None, V["arithmetic"], V["standard"], None)
    check("a declared group where the method is better", sum(f'{ROW} is better in the declared group "difficulty: up to 20"' in x and f"(28 won, 2 lost of 30 by {ROW})" in x for x in v[0]), 4)

    # 3. two methods that do not share their fate
    brief = lambda V: [s.split(" [")[0] for s in V["sentences"]]  # noqa: E731
    none = ["No difference shown between {} and tuned Adam in reads of the data at a gap of 1e-3 and 1e-6", "In compiled code, no difference shown between {} and tuned Adam in seconds at a gap of 1e-3 and 1e-6"]
    good = [f"In compiled code, {ROW} " + end.split(" [")[0]], [f"In compiled code, {MATRIX} " + end.split(" [")[0]]
    D = world({("ct_adam12", "main", *k): OPEN for k in S.PRIMARY})
    check("the row method passes, the matrix method does not", [brief(say(D, m)) for m in (GRIT, MAT)], [good[0], [x.format(MATRIX) for x in none]])
    D = world({("grit", "main", *k): OPEN for k in S.PRIMARY})
    check("the converse", [brief(say(D, m)) for m in (GRIT, MAT)], [[x.format(ROW) for x in none], good[1]])
    D = world({("grit", "main", *k): LOSE for k in S.PRIMARY})
    check("the row method loses everything: it is said, and the matrix method keeps its result", [brief(say(D, m)) for m in (GRIT, MAT)],
          [[f"Tuned Adam is better than {ROW} in reads of the data to a gap of 1e-3 and 1e-6", f"In compiled code, tuned Adam is better than {ROW} in seconds to a gap of 1e-3 and 1e-6"], good[1]])
    D = world(numpy=LOSE)
    check("numpy disagrees: the matrix method says it, with the counts; the row method is not concerned", [brief(say(D, m)) for m in (GRIT, MAT)],
          [good[0], ["In compiled code (in numpy: 14 won and 50 lost of 64 at 1e-3, 14 won and 50 lost of 64 at 1e-6), " + MATRIX + " " + end.split(" [")[0]]])

    # 4. methods that do not arrive
    r = say(world({("grit", "main", 1e-6, "reads"): [INF] * 20 + [0.5] * 44}), GRIT)
    check("the row method misses 1e-6 on 20 tasks: lost, never a ratio", (r["rs"][2]["win"], r["rs"][2]["loss"], r["rs"][2]["state"], S.fr(r["rs"][2]["quartiles"][2]), f"gap 1e-6, reads: {ROW} does not arrive on 20 tasks where tuned Adam does" in r["facts"]),
          (44, 20, "open", "[only the other arrives]", True))
    r = say(world({(m, "main", 1e-6, u): [None] * 30 + [0.5] * 20 + [1.5] * 14 for m in ("grit", "ct_adam12") for u in ("reads", "seconds")}), GRIT)
    check("Adam misses 1e-6 on 30 tasks: won, and said apart with the cost of ours", (r["rs"][2]["win"], r["rs"][2]["win_alone"], r["facts"][0]), (50, 30, f"gap 1e-6, reads: tuned Adam does not arrive on 30 tasks; {ROW} needs 20 reads there (median; from 20 to 20)"))
    r = say(world({("grit", "main", 1e-6, "reads"): [INF] * 30 + WIN[30:], ("ct_adam12", "main", 1e-6, "reads"): [None] * 30 + WIN[30:]}), GRIT)["rs"][2]
    check("both fail on 30 tasks: ties, not wins", (r["win"], r["tie"], r["both_fail"], r["state"]), (20, 30, 30, "open"))

    # 5. what is missing: which of the two methods may still be said something about
    ok = lambda D, **k: tuple("No sentence" not in say(D, m, **k)["sentences"][0] for m in (GRIT, MAT))  # noqa: E731
    lack = lambda **k: lambda x: all(x.get(a) == b for a, b in k.items())  # noqa: E731
    five = dict(problem="cc18_inv5", lam_name="main")
    for name, drop, want in (("a run of Adam", lack(**five, method=ADAM), (False, False)), ("a run of the row method", lack(**five, method="grit"), (False, True)), ("a run of the matrix method", lack(**five, method="ct_adam12"), (True, False)),
                             ("a timing of the row method", lack(**five, method="grit_compiled"), (False, True)), ("the standard solvers", lack(method="own_lbfgs_compiled"), (True, True)),
                             ("a timing in numpy", lack(**five, method="ct_adam12r"), (True, False)), ("the other ridge", lack(lam_name="ill"), (False, False)),
                             ("Adam in the metric on a task", lack(problem="cc18_inv9", method="adam_metric"), (False, False)), ("the run of L-BFGS that gives the difficulty of a task", lack(**five, method="lbfgs"), (False, False)),
                             ("the row method in the second scaling", lambda x: x["problem"].startswith("cc18rms") and x["method"].startswith("grit"), (False, True))):
        check(f"without {name}: sentences on the row method, on the matrix method", ok(world(drop=drop)), want)
    slower = {(m, "main", g, "reads"): OPEN for m in ("grit", "ct_adam12") for g in (1e-3, 1e-6)}
    check("faster only: the count against the standard solvers is compulsory", [ok(world(slower, drop=x)) for x in (None, lack(method="own_lbfgs_compiled"))], [(True, True), (False, False)])
    D = world(drop=lack(problem="cc18_inv5", method="adam_metric"))
    check("--provisional: the setting that is not complete is named", ["PROVISIONAL: against Adam on the columns as given, the other setting is not complete" in say(D, m, provisional=True)["sentences"][0] for m in (GRIT, MAT)], [True, True])
    D = world(drop=lack(**five, method="grit"))
    check("--provisional does not replace a run of the test itself", ok(D, provisional=True), (False, True))
    import sizes
    with mock.patch.dict(sizes.UNPLANNED, adam_metric=("inv5", "inv6", "inv7")):
        gone = lambda *q: world(drop=lambda x: x["method"].startswith("adam_metric") and x["problem"] in [f"cc18_inv{i}" for i in q])  # noqa: E731
        check("Adam in the metric, not planned on three tasks: counted on the 61 others, with the number of wins that 61 tasks need, whether it was run there or not",
              [(ok(D), [(n, q[0]["n"], q[0]["need"]) for *_, q, n in say(D, GRIT)["settings"]]) for D in (gone(5, 6, 7), world())], [((True, True), [(64, 64, 44)] * 2 + [(61, 61, 42)])] * 2)
        check("... and a fourth task without it: refused", (ok(gone(5, 6, 7, 8)), [x for x in say(gone(5, 6, 7, 8), GRIT)["missing"] if "60 problems of 61" in x] != []), ((False, False), True))
    D = world()
    D.cells["cc18_inv5", "main", GRIT].runs[0]["seed"] = 3
    check("another seed than the reporting ones: the method is refused", ok(D, provisional=True), (False, True))
    for lam, want in (("main", [(False, False)] * 2), ("ill", [(False, False), (True, True)])):
        D = world()
        D.fref["cc18_inv5", lam] = {(1.0, 0.5), (1.0, 0.5 - 1e-9)}
        check(f"two reference values on a task, ridge {lam}: refused; in another setting, --provisional names it", [ok(D, provisional=x) for x in (False, True)], want)
    S.FORFEIT = {"ct_adam12": ("inv0",)}
    D = world(drop=lambda x: x["problem"] == "cc18_inv0" and x["lam_name"] == "main" and x["method"].startswith(("ct_adam12", "grit")))
    check("the matrix method was not run on a task that it may forfeit: lost; the row method has no such list", ([(x["win"], x["loss"], x["n"]) for x in say(D, MAT)["rs"]], ok(D)), ([(49, 15, 64)] * 4, (False, True)))
    D = world(drop=lambda x: x["problem"] == "cc18_inv0" and x["lam_name"] == "main" and x["method"].startswith(("ct_adam12", ADAM)))
    check("neither it nor tuned Adam was run there: refused, a missing run of Adam is not a failure of Adam", ([(x["win"], x["loss"], x["n"]) for x in say(D, MAT)["rs"]], ok(D)), ([(49, 15, 64)] * 4, (False, False)))
    S.FORFEIT = keep[2]

    # 6. a verdict that changes in another setting
    for s, w in (("ill", "with ridge 1/n"), ("rms", "with centred columns"), ("metric", "against Adam on the columns as given")):
        D = world({("grit", s, 1e-6, "seconds"): OPEN})  # Adam in the metric is one arm for both methods: its figures change the verdict of the matrix method too
        check(f"one verdict of the row method changes in the setting {s}", [f"({w}: a verdict changes in the other setting)" in say(D, m)["sentences"][0] for m in (GRIT, MAT)], [True, s == "metric"])
    v = say(world({("grit", s, 1e-3, "reads"): LOSE for s in ("ill", "rms")}), GRIT)
    check("two settings", ("(with ridge 1/n, with centred columns: a verdict changes in the other setting)" in v["sentences"][0], [x for x in v["remarks"] if x.startswith("setting")]),
          (True, [f"setting \"{x}\": the test (gap 1e-3, reads) goes from better to worse" for x in ("ridge 1e-2/n", "second scaling (no centring)")]))

    # 7. a reference value that is not good enough; the two methods against each other
    D = world()
    D.meta["cc18_inv0"][("f", "main")] = (1.0, 0.0, None, 1e-7)
    check("no valid reference value at 1e-6 on a task: a tie there", [(r["win"], r["tie"], r["invalid"]) for r in say(D, GRIT)["rs"]], [(50, 0, 0)] * 2 + [(49, 1, 1)] * 2)
    check("the two methods against each other: equal everywhere", [S.compare(D0, GRIT, MAT, t, u, P)["tie"] for t, u in S.PRIMARY], [64] * 4)
    S.BOOT, S._TASKS, S.FORFEIT, S.SEEDS = keep
    S.draws.cache_clear()


# ------------------------------------------------------------------ the whole chain, from files
LATE, LOST = (5, 21), (7, 50)                          # invented tasks where Adam is undecided in seconds at 1e-6, where the row method misses 1e-6


def few(n, d, K, nnz=None):
    """Invented switch: the second form for at most 60 unknowns. The real one is `engine` of grit.py."""
    return "quad" if nnz is None and (1 if K == 2 else K) * d <= 60 else "ramp"


def invent(folder, seed=1):
    """The files of a finished test on 64 invented tasks, cc18_inv0, ..., with the public sizes of suite A (and eight of another suite): suite.py, adam_star.py, rivals.py, timing.py.
    Returns ({(problem, ridge, method, gap, unit): the ten costs that were drawn}, the tasks)."""
    import sizes
    rng, truth, files, tasks, G = np.random.default_rng(seed), {}, {}, {}, S.GAPS
    names = S.expected()
    slow = [S.slow(S.Data(""), p) for p in names]
    real = [dict(S.tasks()[p]["expected"]) for p in names]
    todo = [(f"{s}_inv{i}", i, lam) for i in range(64) for s, lam in SETTINGS.values()] + [(f"promise_inv{i}", i, "main") for i in range(8)]
    for p, i, _ in todo:
        tasks[p] = {"suite": S.suite_of(p), "status": "opened", "family": family_of(i), "title": "invented " + chr(97 + i % 26) * (3 + i % 11) + f"_{i}", "expected": real[i]}
    # reads to the gaps 1e-2, 1e-3, 1e-6, 1e-9 on a median task; seconds and multiplications of a read over those of Adam
    speed = {"grit": ((1.2, 2.2, 5.0, 9.0), 0.8, 2.6), "ct_adam12": ((1.5, 2.6, 4.6, 6.0), 6.0, 9.0), "adam_star": ((1.6, 3.8, 70.0, 900.0), 1.0, 1.0), "adam_metric": ((1.3, 3.2, 60.0, 900.0), 1.0, 1.0),
             "adam_one": ((3.0, 14.0, 200.0, 900.0), 1.0, 1.0), "adam_default": ((14.0, 60.0, 500.0, 900.0), 1.0, 1.0), "lbfgs": ((9.0, 16.0, 38.0, 60.0), 0.5, 0.8), "saga": ((5.0, 11.0, 40.0, 90.0), 1.0, 1.0),
             "zp_soap": ((3.0, 9.0, 90.0, 900.0), 3.0, 3.0), "pub_point_saga": ((2.2, 3.6, 9.0, 15.0), 0.8, 2.2), "pub_spdhg": ((2.3, 3.7, 8.0, 14.0), 0.9, 2.2), "pub_sdca": ((2.6, 4.4, 12.0, 20.0), 1.2, 2.0), "pub_saga": ((3.0, 5.5, 18.0, 33.0), 0.8, 2.0),
             "pub_point_sagaP": ((1.8, 3.0, 7.0, 12.0), 0.8, 2.2), "own_newton": ((3.0, 4.0, 5.0, 6.0), 4.0, 9.0), "own_lbfgs": ((9.0, 16.0, 38.0, 60.0), 0.4, 0.8), "sklearn_lbfgs": ((9.0, 16.0, 38.0, 60.0), 1.5, 1.0),
             "sklearn_saga": ((12.0, 20.0, 70.0, 200.0), 2.0, 1.0)}
    default, only_timed, numpy_only, one = ("grit", "ct_adam12", "lbfgs"), ("own_", "sklearn_"), ("lbfgs", "saga", "zp_soap"), ("grit", "ct_adam12", "lbfgs", "saga", "zp_soap", "adam_default")
    cfg = {"lr": 0.1, "sched": "const", "a": 0, "b": 128, "avg": "none", "lazy": 0, "warm": 0.0, "beta1": 0.9, "beta2": 0.999, "eps": 1e-8, "tau": 1.0, "grow": 0.0, "nest": 0, "metric": 0}

    def put(where, x):
        files.setdefault(where, []).append(json.dumps(x))

    def stretched(R, reads, seconds):
        return [dict(r, points=[[q[0] * reads, q[1] * seconds, *q[2:]] for q in r["points"]]) for r in R]
    hard = np.exp(rng.normal(0, 0.5, 64))
    for p, i, lam in todo:
        e, s, main = real[i], S.suite_of(p), p.startswith("cc18_") and lam == "main"
        n, d, K = e["n"], e["d"], e["K"]
        second = sizes.ops_adam(n, d, K) / 1.5e9 + 1e-7 * n
        head = dict(problem=p, lam_name=lam, n=n, d=d, K=K)
        full = dict(head, f0=1.0, fref=0.5, cert=1e-13 if i else 1e-10, abs_target=1e-3 if s == "promise" else None)       # the first task: no valid reference value at 1e-9
        ours = {}
        for m, (at, pace, mult) in speed.items():
            if not main and m not in ("grit", "ct_adam12", "adam_star") + ("adam_default", "lbfgs", "own_lbfgs", "sklearn_lbfgs") * (s == "promise"):
                continue
            k = np.array(at) * hard[i] ** (1.5 if m.startswith("adam") else 0.8) * np.exp(rng.normal(0, 0.35)) * (1.6 if lam == "ill" else 1.0)
            k = np.maximum.accumulate(k * np.exp(rng.normal(0, 0.1, 4)))
            if m == "grit" and i in LOST:
                k[2:] = 400.0
            pace, plain = second * pace * float(np.exp(rng.normal(0, 0.2))), m in default or m.startswith(only_timed)
            key = m + (":default" if plain else "")
            if not sizes.planned(m, p):                # its draws are made, its lines are not written
                continue

            def runs(gaps, unit, budget, seeds_=range(10, 20)):
                out = []
                for sd in seeds_:
                    z = float(np.exp(np.random.default_rng([i, sd, len(m), unit == "seconds"]).normal(0, 0.08)))
                    v = [(round(float(k[G.index(g)]) * z, 6), g) for g in gaps]
                    pts = [[c, c * pace, g * 0.9, 0.0, 9, 0.1, c * mult * 1e6] for c, g in v if c + 0.1 <= budget]
                    if len(pts) < len(gaps):
                        c = budget - 0.2
                        pts.append([c, c * pace, 0.8 * (gaps[len(pts) - 1] if pts else 1.0), 0.0, 99, 0.1, c * mult * 1e6])
                    out.append({"seed": sd, "status": "complete", "memory_floats": 12 * d * K + n, "points": [[0, 0, 1.0, 0, 0, 0, 0]] + pts})
                return out

            def drawn(gaps, unit, R):
                for g in gaps:
                    for u, j in (("reads", 0), ("arithmetic", 6)) if unit == "reads" else ((unit, 1),):
                        truth[(p, lam, key, g, u)] = [next((q[j] + 0.1 * (u == "reads") for q in r["points"] if q[2] <= g), INF) for r in R]
            if not m.startswith(only_timed):           # the result lines
                for g in [list(G)] if m in one else [[t] for t in G]:
                    R = runs(g, "reads", 100.0 if s != "promise" else 200.0)
                    drawn(g, "reads", R)
                    x = dict(full, method=m, track="default" if plain else "tuned", runs=R, point_columns=COL, **({"family": family_of(i)} if m in default + numpy_only else {}))       # suite.py writes it
                    if len(g) == 1:
                        v = S.middle(q["points"][-1][0] if q["points"][-1][2] <= g[0] else INF for q in R)
                        v = v if v < INF else None
                        x.update(choice={"target": g[0], "unit": "passes"}, cfg=dict(cfg, avg="ema1" if i % 2 else "none", nest=int(i % 3 == 0)), edge=["shortest average"] if i % 9 == 0 else [],
                                 best_of_five=v and 0.95 * v, summary={"passes": v, "seconds": v and v * second}, seconds_per_pass=second)
                    for r in R[:3] if main and (m in default + ("adam_default",) or m == "adam_star" and g[0] in (1e-3, 1e-6)) else ():
                        r["held"] = [[q[0], 0.3, 0.1 + 0.3 * q[2] ** 0.8] for q in r["points"][1:]]
                    put(f"{s}/{m}", x)
                    if m == "grit" and main:           # the first form alone (suite.py, VARIANT), 1.4 times the reads and 1.2 times the seconds, or not applicable; timing.py calls its configuration tuned
                        put(f"{s}/grit_ramp", dict(x, method="grit_ramp", cfg={"engine": "ramp"}, runs=stretched(R, 1.4, 1.2)) if few(n, d, K) != "ramp" else
                            dict(head, method="grit_ramp", track="default", error="not applicable: grit runs this form itself on these sizes"))
                        no = sizes.laplace_refused(d, K)
                        put(f"{s}/laplace", dict(head, method="laplace", track="default", error=no) if no else dict(x, method="laplace", cfg={"engine": "laplace"}, runs=stretched(R, 1.25, 3.0)))
                        put(f"{s}/bp_nim", dict(x, method="bp_nim", track="tuned", cfg={}, runs=stretched(R, 2.5, 1.0)))
                if m in ("grit", "ct_adam12") and main:                                          # the reference programs, three seeds
                    put(f"{s}/{m}_ref", dict(full, method={"grit": "grit_ref", "ct_adam12": "ct_adam12r"}[m], track="default", seeds=[10, 11, 12], runs=runs(list(G), "reads", 100.0, (10, 11, 12)), point_columns=COL))
            for g in () if m in numpy_only else [list(G)] if plain or m in one else [[t] for t in G[:3]]:    # the timed lines
                R = runs(g, "seconds", 100.0 if m in one else 3000.0)
                late = main and m == "adam_star" and g == [1e-6] and i in LATE
                if late:                               # its limit of passes met at twice the seconds of the row method
                    R = [dict(r, points=[r["points"][0], [3000.0, 2 * ours[1e-6], 5e-6, 0.0, 99, 0.1, 0.0]]) for r in R]
                drawn(g, "seconds", R)
                if m == "grit":
                    ours = {t: S.middle(truth[(p, lam, key, t, "seconds")]) for t in G}
                line_, clock = (1000 + i, 1.7) if m.startswith("pub_") else (i, 1.0)              # the published methods stand in a line of a machine 1.7 times slower; the row method too, as the clock
                x = dict(head, timed=True, method=m + ("" if m.startswith("sklearn_") else "_compiled"), track="default" if plain else "tuned", **({"choice": {"target": g[0], "unit": "seconds"}} if len(g) == 1 else {}),
                         **({"undecided": True} if late else {}))
                scaled = lambda R, f: [dict(r, points=[[q[0], q[1] * f, q[2]] for q in r["points"]]) for r in R]  # noqa: E731
                put("timing/timing", dict(x, line=line_, kind="published1" if clock > 1 else "main", runs=scaled(R, clock)))
                if m == "grit" and main:
                    put("timing/timing", dict(x, line=1000 + i, kind="published1", runs=scaled(R, 1.7)))
                    if few(n, d, K) != "ramp":
                        put("timing/timing", dict(x, line=i, kind="main", method="grit_ramp_compiled", track="tuned", cfg={"engine": "ramp"}, runs=stretched(R, 1.4, 1.2)))
                    put("timing/timing", dict(x, line=i, kind="main", method="laplace_compiled", **({"error": no} if (no := sizes.laplace_refused(d, K)) else {"runs": stretched(R, 1.25, 3.0)})))      # without runs: only the reason
                if m in ("ct_adam12", "adam_star") and main and not slow[i]:
                    put("timing/timing", dict(x, line=i, kind="main", method={"ct_adam12": "ct_adam12r"}.get(m, m), runs=scaled(R, 3.0 if m == "ct_adam12" else 20.0)))
        if main and i % 8 == 0:                                                                  # the random draws of the tuning, on eight tasks
            h = np.array([1.6, 3.8, 70.0, 900.0]) * hard[i] ** 1.5 * np.exp(rng.exponential(1.0, (75, 1)))
            put("random", dict(problem=p, lam_name="main", arm="random", targets=list(G), cfgs=[cfg] * 75, runs=[[j, [[[float(v) if v <= 100 else None for v in h[j]]] * 2] * 2, []] for j in range(75)],
                               spp={f"{b}:0": {"float64": [second, 1e-6], "float32": [second * 0.7, 1e-4]} for b in (32, 128, 512)}))
    for f, L in files.items():
        out = Path(folder) / ("cc18/adam_star_random.tuning.gz" if f == "random" else f + ".jsonl")
        out.parent.mkdir(exist_ok=True)
        out.write_bytes(gzip.compress("\n".join(L).encode()) if f == "random" else ("\n".join(L) + "\n").encode())
    return truth, tasks


def chain(out):
    """stats.py and figures.py on the files of `invent`, exactly as after the real runs; the counts against a recount from the costs that were drawn."""
    import figures, sizes  # noqa: E401
    keep, switch, plan = (S._TASKS, S.expected, sys.argv), sizes.grit_engine, dict(sizes.UNPLANNED)
    sizes.UNPLANNED["adam_metric"] = far3 = tuple(f"inv{i}" for i, p in enumerate(S.expected()) if not sizes.planned("adam_metric", p))      # the same three tasks under their invented names
    P, text = [f"cc18_inv{i}" for i in range(64)], io.StringIO()
    with tempfile.TemporaryDirectory() as t:
        truth, tasks = invent(t)
        S._TASKS, S.expected, sizes.grit_engine = tasks, lambda: sorted(P), few
        try:
            sys.argv = ["stats.py", "report", "--results", t]
            with contextlib.redirect_stdout(text):
                S.main()
            sys.argv = ["figures.py", "--results", t, "--out", out]
            figures.main()
            D = S.read_results(t)
            check("the files counted again by plain loops: nothing different", recount(t), [])
            right, S.middle = S.middle, lambda v: max(v, default=INF)
            broken = recount(t, say=lambda *a: None)
            S.middle = right
            check("the same with a median spoilt on purpose in stats.py: seen", len(broken) > 100, True)
            quad = [p for p in P if S.engine_of(D, p) == "quad"]
            E = [r for _, r in S.by_engine(D, GRIT, ADAM, P)]
            total = S.primary(D, GRIT, ADAM, P)
            check(f"two forms ({len(quad)} tasks of 64 with the second): four comparisons; the two parts add up to the four tests",
                  (len(E), [[sum(e[i][k] for e in E[:2]) for k in ("n", "win", "loss", "tie", "win_alone")] for i in range(4)]), (4, [[r[k] for k in ("n", "win", "loss", "tie", "win_alone")] for r in total]))
            check("the method against its first form alone, 1.4 and 1.2 times as costly: won wherever ours arrives", [(r["n"], r["win"], r["loss"], 1 / 1.4 <= r["quartiles"][1] < 0.8 if u == "reads" else round(1.2 * r["quartiles"][1], 6)) for r, (_, u) in zip(E[3], S.PRIMARY)],
                  [(len(quad), sum(D.value(p, "main", GRIT, t, u)["v"] < INF for p in quad), 0, 1) for t, u in S.PRIMARY])
            check("the first form alone is not a rival: not in the oracle, not in the lists", [m for u in ("reads", "seconds") for m in S.everyone(D, GRIT, u, "main", ADAM, True) if "grit" in m] + [m for v in S.kinds(D).values() for m in v if "grit" in m], [])
            far = [p for p in P if (tasks[p]["expected"]["K"] - 1) * tasks[p]["expected"]["d"] > 300]
            check(f"Laplace propagation: no figure on the {len(far)} tasks of more than 300 unknowns, for a reason that is printed; it enters the oracle elsewhere",
                  ([(u, ps) for m, u, why, ps in S.holes(D, P) if m == S.LAPLACE and why.startswith("not applicable: arithmetic")], S.LAPLACE in S.everyone(D, GRIT, "seconds"), [p for p in P if D.value(p, "main", S.LAPLACE, 1e-2, "seconds") is None]),
                  ([("runs", far), ("seconds", far)], True, far))
            check("Adam in the metric: no figure on three tasks, for a reason that is printed", [(u, why, ps) for m, u, why, ps in S.holes(D, P) if m == S.METRIC], [(u, sizes.UNPLANNED_WHY, [p for p in P if p[5:] in far3]) for u in ("runs", "seconds")])
            sizes.grit_engine = lambda *a: "ramp"
            check("one form: nothing by engine", S.by_engine(D, GRIT, ADAM, P), [])
        finally:
            S._TASKS, S.expected, sys.argv = keep
            sizes.grit_engine = switch
            sizes.UNPLANNED.update(plan)
    (Path(out) / "report.txt").write_text(text.getvalue())
    printed = text.getvalue() + "".join(f.read_text() for f in sorted(Path(out).glob("*.tex")))
    right = rf"{S.LINEAR} alone|metric of {S.LINEAR}|{re.escape(S.ENGINES['ramp'])}"
    check(f"{S.LINEAR} is printed only where the first form is meant, {S.QUADRATIC} only as the second", (len(re.findall(right, printed)) > 20, re.sub(right, "", printed).count(S.LINEAR), printed.replace(S.ENGINES["quad"], "").count(S.QUADRATIC)), (True, 0, 0))
    check("the report says which form runs on how many tasks", f"{S.ENGINES['ramp']} on {64 - len(quad)} tasks, {S.ENGINES['quad']} on {len(quad)} tasks" in printed, True)
    macros = dict(re.findall(r"\\renewcommand\{\\(\w+)\}\{(.*)\}$", (Path(out) / "numbers_rec.tex").read_text(), re.M))

    def median(v):
        """Section 6, by hand: at least six of the ten arrive, the middle of the ten costs in order."""
        v = sorted(v)
        return (v[4] + v[5]) / 2 if v[5] < INF else INF
    wrong, n = [], 0
    for m, name in ((GRIT, "Grit"), (MAT, "Mat")):
        for g, w in ((1e-2, "Two"), (1e-3, "Three"), (1e-6, "Six")):
            for u, factor in (("reads", 1.0), ("seconds", 1.1), ("arithmetic", 1.0)):
                if (g, u) == (1e-2, "arithmetic"):
                    continue
                won, lost, alone, fam = 0, 0, 0, {}
                for i, p in enumerate(P):
                    a, b = (median(truth[(p, "main", x, g, u)]) for x in (m, ADAM))
                    x = 0.0 if a == b or (g, u) == (1e-6, "seconds") and i in LATE else -INF if b == INF else INF if a == INF else math.log(a / b)
                    x = 0.0 if abs(x) <= 1e-3 else x
                    won, lost, alone = won + (x < -math.log(factor)), lost + (x > math.log(factor)), alone + (x == -INF)
                    fam.setdefault(family_of(i), []).append(x)
                mid = [v[0] if len(v) == 1 else 0.0 if set(v) == {INF, -INF} else sum(v) / 2 for v in fam.values()]
                got = [int(macros[f"Rec{name}{k}{w}{u.capitalize()}"]) for k in ("Won", "Lost", "Tied", "WonAlone", "FamiliesWon", "All")]
                want = [won, lost, 64 - won - lost, alone, sum(v < -math.log(factor) for v in mid), 64]
                for who, x in (("Ours", m), ("Adam", ADAM))[:1 if (g, u) == (1e-6, "seconds") else 2]:      # tasks and seeds that do not arrive (in the last case some runs of Adam are cut before their end)
                    v = [truth[(p, "main", x, g, u)] for p in P]
                    want += [sum(median(z) == INF for z in v), sum(c == INF for z in v for c in z)]
                    got += [int(macros[f"Rec{name}{who}{k}{w}{u.capitalize()}"]) for k in ("Fails", "SeedsFail")]
                n += len(want)
                wrong += [(name, g, u, got, want)] if got != want else []
                print(f"     {name:4s} {g:.0e} {u:10s} won {won}, lost {lost}, alone {alone}, families {want[4]}")
    check(f"{n} counts of the tables against a recount by plain loops from the costs that were drawn", wrong, [])
    check("the numbers needed", [macros[k] for k in ("RecNeed", "RecFamiliesNeed", "RecLevel", "RecTasks", "RecFamilies")], ["44", "37", "0.00625", "64", "53"])
    check("undecided in seconds at 1e-6, for each method", [macros[f"Rec{m}UndecidedSixSeconds"] for m in ("Grit", "Mat")], ["2", "2"])
    check("the published methods, timed on a machine 1.7 times slower, are on the clock of the main line", max(abs(D.value(p, "main", "pub_saga", 1e-3, "seconds")["v"] / median(truth[(p, "main", "pub_saga", 1e-3, "seconds")]) - 1) for p in P) < 1e-3, True)
    rows = [x for x in (Path(out) / "tab_rec_main_three.tex").read_text().splitlines() if x.startswith("invented ")]
    check("main table: 64 lines of 20 columns", (len(rows), {x.count("&") for x in rows}), (64, {19}))
    text = (Path(out) / "tab_rec_promise_main.tex").read_text()
    check("another suite: each method against tuned Adam, Adam with its default step and the fastest standard solver", [text.count(f"{{{x} against ") for x in (ROW, MATRIX)], [3, 3])
    check("both verdicts are sentences", ["No sentence" in macros[f"Rec{m}Verdict"] for m in ("Grit", "Mat")], [False, False])
    J = argparse.Namespace(D=data([line("invented_0", GRIT, 2.0), line("invented_0", ADAM, 4.0)]), P=["invented_0"], methods=[GRIT, MAT], adam=ADAM, lam="main", save=lambda f, name: figures.plt.close(f))
    K = argparse.Namespace(**dict(vars(J), D=data([line("invented_0", m, None) for m in (GRIT, ADAM)])))
    check("profiles before the timings: two panels of four have curves; no figure when nothing arrives", [figures.fig_profiles(x) for x in (J, K)], [2, 0])
    tables = ("primary", "settings", "sizes", "engines", "groups_grit", "groups_ct_adam12", "main_three", "main_six", "rivals_grit", "rivals_ct_adam12", "others_grit", "others_ct_adam12", "promise_main")
    check("every table and every figure is there", sorted(f.name for f in Path(out).rglob("*rec*.*") if f.suffix in (".tex", ".pdf")),
          sorted(["fig_rec.tex", "numbers_rec.tex", *(f"tab_rec_{x}.tex" for x in tables), *(f"fig_rec_{x}.pdf" for x in ("ratios", "ratios_six", "solved", "profiles", "heldout", "promise_main"))]))


# ------------------------------------------------------------------ real results, counted twice
def recount(folder, only=(), say=print):
    """Every median of the reads and of the seconds, then the tasks and the families won at 1e-3 and 1e-6 against tuned Adam, from the lines of the files, by plain loops written from the design (Sections 4
    to 6). Of stats.py it uses the lock on fresh problems only. Returns the numbers that stats.py finds different. Ridge main, suite by suite. Left to stats.py alone, and counted in the text: the timed lines
    of kind "published" (another clock), timings on fewer than six seeds, runs stopped by design at a larger gap, and in seconds the tasks where a side does not arrive (rules of 4.4)."""
    D, G, wrong = S.read_results(folder), (1e-2, 1e-3, 1e-6), []
    runs, timed, certificate, kin, left = {}, {}, {}, {}, set()
    for f in sorted(Path(folder).glob("*/*.jsonl")):
        for t in f.read_text().splitlines() if f.parent.name not in ("ref", "plan") else ():
            try:
                r = json.loads(t)
            except json.JSONDecodeError:               # a line cut by the end of a job
                continue
            clock, c = f.parent.name == "timing", r.get("choice")
            if not r.get("runs") or r["lam_name"] != "main" or only and r["problem"] not in only or c and c["unit"] != ("seconds" if clock else "passes"):
                continue
            if clock and (r.get("kind", "main") != "main" or not r["method"].endswith("_compiled") and not r["method"].startswith("sklearn_")):
                continue
            p, m = r["problem"], r["method"].replace("_compiled", "")
            m += ":default" if r.get("track") == "default" or m == "grit_ramp" else ""
            columns = r.get("point_columns") or ["passes", "loop_seconds", "relative_gap", "matrix_passes", "updates"]
            for g in G if c is None else [g for g in G if math.isclose(g, c["target"])]:
                (timed if clock else runs).setdefault((p, m, g), {}).update({x["seed"]: (x, columns) for x in r["runs"]})
            if r.get("cert") is not None:
                certificate[p] = r["cert"] / (r["f0"] - r["fref"])
            kin[p] = r.get("family") or kin.get(p) or p

    def arrival(run, columns, gap, unit, most):
        """Reads: rows / n + matrix passes + other looks, within the limit. The first recorded point at or below the gap."""
        for q in run["points"]:
            q = dict(zip(columns, q))
            reads = q["passes"] + q.get("matrix_passes", 0.0) + q.get("other_reads", 0.0)
            if unit == "reads" and reads > most + 1e-9:
                return INF
            if q["relative_gap"] is not None and q["relative_gap"] <= gap:
                return reads if unit == "reads" else q["loop_seconds"]
        return INF

    def median(v):
        """Six arrivals of ten, else infinite; the middle of the costs in order, a seed that does not arrive last."""
        v = sorted(v)
        return (v[(len(v) - 1) // 2] + v[len(v) // 2]) / 2 if v[-(-6 * len(v) // 10) - 1] < INF else INF
    mine = {}
    for unit, table in (("reads", runs), ("seconds", timed)):
        for (p, m, g), x in table.items():
            costs = [arrival(run, columns, g, unit, 200 if p.startswith("promise_") else 100) for run, columns in x.values()]
            short = any(c == INF and str(run.get("status", "")).startswith("stopped: reached") and (unit == "seconds" or run["points"][-1][0] < 100) for c, (run, _) in zip(costs, x.values()))
            if short or unit == "seconds" and len(costs) < 6:
                left.add((p, m, g, unit))
                continue
            mine[(p, m, g, unit)] = median(costs)
            f = D.one(p, "main", m, g, unit)
            if f is None or not (f["v"] == mine[(p, m, g, unit)] or abs(f["v"] / mine[(p, m, g, unit)] - 1) < 1e-9):
                wrong.append((p, m, g, unit, mine[(p, m, g, unit)], f and f["v"]))
    n = [sum(k[3] == u for k in mine) for u in ("reads", "seconds")]
    say(f"     {n[0]} medians of the reads and {n[1]} of the seconds counted again, {len(wrong)} different; {len(left)} left to stats.py")
    for suite in sorted({k[0].split("_")[0] for k in mine}):
        P = sorted({k[0] for k in mine if k[0].split("_")[0] == suite})
        for m, g, u in itertools.product((GRIT, MAT), (1e-3, 1e-6), ("reads", "seconds")):
            theirs, x = {r["problem"]: r for r in S.compare(D, m, ADAM, g, u, P)["rows"]}, {}
            for p in P:
                a, b = (mine.get((p, k, g, u)) for k in (m, ADAM))
                if a is None or b is None or u == "seconds" and INF in (a, b):
                    continue
                valid = p not in certificate or certificate[p] <= g / 100
                cut = a == INF and any(str(run.get("status", "")).startswith("stopped: time") for run, _ in runs[(p, m, g)].values())      # ours, cut by a limit of time: lost whatever Adam does
                x[p] = 0.0 if not valid else INF if cut else 0.0 if a == b else -INF if b == INF else INF if a == INF else math.log(a / b)
            edge = math.log(1.1) if u == "seconds" else 0.0
            side = {p: (v < -edge) - (v > edge) for p, v in x.items()}
            wrong += [(p, m, g, u, side[p], theirs.get(p) and theirs[p]["x"]) for p in x if p not in theirs or side[p] != (theirs[p]["x"] < -edge) - (theirs[p]["x"] > edge)]
            groups = {}
            for p in x:
                groups.setdefault(kin[p], []).append(x[p])
            middles = [(lambda a, b: 0.0 if a == -b else (a + b) / 2)(*(sorted(v)[i] for i in ((len(v) - 1) // 2, len(v) // 2))) for v in groups.values()]
            won = sum(v < -edge for v in middles)
            if len(x) == len(P) and len(theirs) == len(P) and won != (w := S.compare(D, m, ADAM, g, u, P)["family_win"]):
                wrong.append((suite, m, g, u, "families", won, w))
            say(f"     {suite} {S.name_of(m)} {g:.0e} {u:7s}: {sum(v > 0 for v in side.values())} won, {sum(v < 0 for v in side.values())} lost, {sum(v == 0 for v in side.values())} tied of {len(x)} tasks counted again "
                f"({len(P)} in the files); families won {won} of {len(groups)}")
    return wrong


def bench():
    """The development cells. count.py is run by the reader of this file; its rule: the matrix passes of the first list are not added."""
    import count as C, dev_score  # noqa: E401
    keep = S._TASKS                                    # read_bench forgets the recognized suites
    ev = Path("~/adam-study-v2/evaluator").expanduser()
    D = S.read_bench(f"{ev},{ev.parent / 'adam_fair'}", "A")
    P = A = D.problems()
    first = {m for (p, l, m), c in D.cells.items() if c.info["role"] == "published" and (S.ROOT / "adam/results/bench/scaled/main" / p / f"{m}.json").exists()}
    added = json.loads((dev_score.eval_base() / "extra_targets.json").read_text())["baselines_main"]
    rows = C.table(["ct_adam10"], P, "main", added, S.ROOT, ev)
    for t, tk, mk, name in ((1e-6, "t6", "m6", "1e-6"), (1e-9, "t9", "m9", "1e-9")):
        same = wins = 0
        for p in P:
            a = D.value(p, "main", "ct_adam10", t, "reads")["v"]
            b = min([v["v"] for m in first if (v := D.value(p, "main", m, t, "rows"))] + [v["v"] for m in added if (v := D.value(p, "main", m, t, "reads"))])
            v, _ = C.best(rows[p], name, tk, mk)
            u, _, w = C.verdict(rows[p], "ct_adam10", name, tk, mk)
            same += (abs(a - u) < 1e-9) + (b == v or abs(b - v) < 1e-3)
            wins += a < b
        check(f"count.py at {name}: 26 figures equal, wins", (same, wins), (26, 13))
        r = [S.log_ratio(D.value(p, "main", "ct_adam10", t, "rows")["v"], min(v["v"] for m in first | set(added) if (v := D.value(p, "main", m, t, "rows")))) for p in P]
        print(f"     rows alone at {name} against the best of all: {sum(x < 0 for x in r)} wins, {sum(x == 0 for x in r)} ties, {sum(x > 0 for x in r)} losses (audit: 9 (+1) and 7 (+2))")
    C2 = S.read_bench(ev, "C")
    D.cells.update(C2.cells); D.meta.update(C2.meta); D.known.clear()
    P = D.problems(lam="main")
    r = S.compare(D, "ct_adam10", "adam", 1e-3, "reads", P)
    check("audit, Adam at 1e-3, 20 datasets: wins, both arrive", (r["win"], r["n"], r["both_arrive"]), (20, 20, 14))
    check("audit: geometric mean gain 9.1, range 2.0 to 24.8", [round(1 / x, 1) for x in (r["mean"][0], r["range"][1], r["range"][0])], [9.1, 2.0, 24.8])
    s = S.compare(D, "ct_adam10", "adam", 1e-3, "seconds", P)
    check("audit: seconds 1.7 (0.11 to 14.5)", [round(x, k) for x, k in ((s["mean"][0], 1), (s["range"][0], 2), (s["range"][1], 1))], [1.7, 0.11, 14.5])
    every = ",".join(m for m in D.methods("main") if m.split("_")[0] == "adam" and ":" not in m and m not in ("adam_curv_psi", "adam_visit"))
    r = [S.compare(D, "ct_adam10", every, 1e-3, u, A) for u in ("reads", "seconds")]
    check(f"adam_fair.md, every variant ({every}) at 1e-3: gain 4.7, smallest 1.3", [round(1 / x, 1) for x in (r[0]["mean"][0], r[0]["range"][1])], [4.7, 1.3])
    B = S.read_bench(ev, "B")
    r = S.compare(B, "ct_adam10", "adam", 1e-3, "reads", [p for p in B.problems(lam="ill") if (p, "ill", "ct_adam10") in B.cells], "ill")
    check("audit, 1e-2/n: 11 of 12, 9 where both arrive, 4.9", (r["win"], r["n"], r["both_arrive"], round(1 / r["mean"][0], 1)), (11, 12, 9, 4.9))
    S._TASKS = keep


if __name__ == "__main__":
    PARTS = ("formulas", "cells", "verdicts", "chain")
    if "recount" in sys.argv:
        differ = recount(sys.argv[sys.argv.index("recount") + 1], sys.argv[sys.argv.index("--problems") + 1].split(",") if "--problems" in sys.argv else ())
        print(*differ, f"{len(differ)} differences between stats.py and the second count", sep="\n")
        sys.exit(bool(differ))
    for part in [a for a in sys.argv[1:] if a in PARTS + ("bench",)] or PARTS:
        print(f"--- {part}", flush=True)
        if part == "chain":
            with tempfile.TemporaryDirectory() as folder:
                where = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else folder
                Path(where).mkdir(parents=True, exist_ok=True)
                chain(where)
        else:
            globals()[part]()
    print("failures:", check.bad)
    sys.exit(check.bad > 0)
