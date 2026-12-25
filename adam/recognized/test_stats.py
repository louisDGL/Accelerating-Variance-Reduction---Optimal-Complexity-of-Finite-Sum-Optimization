#!/usr/bin/env python3
"""Tests of stats.py: the tests against scipy or brute force, the rules on constructed results, the lock, and the counts of the study
(development cells) against adam/tools/count.py and adam/dev2/recognized/audit_own_test.md. Run: python3 adam/recognized/test_stats.py [--out DIR]   or   --bench
--out keeps the tables and figures made from invented results."""
import itertools, json, math, sys, tempfile
from pathlib import Path

import numpy as np
import scipy.stats as ss

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stats as S  # noqa: E402

INF = math.inf


def check(name, got, want, tol=1e-9):
    ok = got == want if not isinstance(want, float) else (got == want or abs(got - want) <= tol * max(1, abs(want)))
    print("PASS" if ok else "FAIL", name, "" if ok else f"got {got}, expected {want}")
    check.bad += not ok


check.bad = 0


def formulas():
    check("thresholds of the design: 43 of 64, 37 of 53", (S.threshold(64), S.threshold(53)), (43, 37))
    check("their probabilities 0.0081 and 0.0055", (round(S.sign_p(43, 21), 4), round(S.sign_p(37, 16), 4)), (0.0081, 0.0055))
    check("no threshold for 5", S.threshold(5), None)
    for w, l in ((42, 20), (9, 1), (0, 0), (7, 7)):
        check(f"sign {w}-{l}", S.sign_p(w, l), float(ss.binomtest(w, w + l).pvalue) if w + l else 1.0)
    rng = np.random.default_rng(0)
    for n in (6, 13, 40):
        x = rng.normal(0.4, 1, n)
        check(f"Wilcoxon, {n} values", S.signed_ranks(x)[0], float(ss.wilcoxon(x, mode="exact").pvalue), 1e-8)
    x = [1.0, -1.0, 2.0, INF, INF, -INF, 0.0]          # ties, infinite values and a zero, against the 2^6 signs
    r = ss.rankdata(np.abs(x[:-1]))
    law = [sum(q for q, s in zip(r, sg) if s) for sg in itertools.product((0, 1), repeat=6)]
    w = sum(q for q, v in zip(r, x) if v > 0)
    check("Wilcoxon with ties", S.signed_ranks(x)[0], float(min(1, 2 * min(np.mean([v <= w for v in law]), np.mean([v >= w for v in law])))))
    check("Holm", [round(p, 6) for p in S.holm([0.01, 0.04, 0.03, 0.005])], [0.03, 0.06, 0.06, 0.02])
    check("median of a win over a failure and a loss by failure", S.between([-INF, INF], 0.5), 0.0)
    check("quartiles with failures", [S.between([-INF, -1.0, 0.0, 1.0, INF], q) for q in (0.25, 0.5, 0.75, 0.1)], [-1.0, 0.0, 1.0, -INF])
    m = S.interval([[math.log(0.5)], [math.log(2.0)]])
    check("geometric mean", m[0], 1.0)
    check("its interval", [round(v, 6) for v in m[1:]], [0.5, 2.0])
    T = S.performance(np.array([[1.0, 2.0], [3.0, INF], [INF, INF]]))
    check("performance profile", [S.share(T[:, j], [1, 2]) for j in (0, 1)], [[2 / 3, 2 / 3], [0.0, 1 / 3]])


def line(problem, method, costs, slow=1e-3, **more):
    """A result line: the gap falls below every target at `costs` passes (None: never), ten seeds, `slow` seconds per pass."""
    pts = [[0, 0, 1.0, 0, 0]] + ([[costs, costs * slow, 1e-10, 0, 1]] if costs else [[100, 100 * slow, 0.5, 0, 1]])
    return dict(dict(problem=problem, lam_name="main", method=method, track="tuned", n=1000, d=10, K=2,
                     runs=[{"seed": s, "status": "complete", "points": pts} for s in range(10, 20)]), **more)


def constructed():
    names = S.expected()
    check("suite A: tasks, families, tasks with D > 1024", (len(names), len({S.family(p) for p in names}), sum(S.size(S.Data(""), p)[1] * (S.size(S.Data(""), p)[2] - 1) > 1024 for p in names)),
          (S.PRIMARY_N, S.PRIMARY_FAMILIES, 11))
    nD = [S.groups(S.Data(""), p)["n/D"] for p in names]
    check("n/D: the 24, 29 and 11 tasks of the design", [nD.count(c) for c in S.DESCRIBED["n/D"]], [24, 29, 11])
    with tempfile.TemporaryDirectory() as t:
        d = Path(t) / "x"
        d.mkdir()

        def load(lines):
            (d / "x.jsonl").write_text("\n".join(json.dumps(x) for x in lines))
            return S.read_results(t)
        for p in ("cc18_3", "promise_sonar", "somewhere_else"):      # fresh, fresh, unknown
            try:
                load([line(p, "ours", 2.0)])
                refused = False
            except PermissionError:
                refused = True
            check(f"{p}: refused while the method is not frozen", refused, S.locked() is not None)
        P = [f"invented_{i}" for i in range(64)]       # invented tasks: 47 wins (5 alone), 10 losses, 7 ties (4 both failing)
        mine, adam = [2.0] * 57 + [None] * 4 + [2.0] * 3, [4.0] * 42 + [None] * 5 + [1.0] * 10 + [None] * 4 + [2.0] * 3
        both = (("ours", mine), ("adam", adam))
        L = [line(p, m, c) for m, v in both for p, c in zip(P, v)]
        fast = [line(p, m + "_compiled", c, timed=True) for m, v in both for p, c in zip(P, v)]
        slow = [line(p, m + "_compiled", c, 9e-3 if m == "ours" else 1e-3, timed=True) for m, v in both for p, c in zip(P, v)]
        five = [dict(x, point_columns=["passes", "loop_seconds", "relative_gap", "matrix_passes", "updates", "other_reads", "arithmetic"],
                     runs=[dict(r, points=[q + [0.0, q[0] * (300 if x["method"] == "ours" else 100)] for q in r["points"]]) for r in x["runs"]]) for x in L]

        def verdict(lines, ours="ours", other="adam"):
            return S.everything(load(lines), ours, other, P, "main", 64, 64, False)
        v = verdict(L + fast)
        r = v["rs"][0]
        check("constructed counts", (r["win"], r["win_alone"], r["loss"], r["tie"], r["both_fail"], r["lost25"]), (47, 5, 10, 7, 4, 10))
        check("all four tests", v["sentences"][0].split(" [")[0], "More efficient than tuned Adam on this suite")
        check("seconds that are not those of the compiled code are refused", v["missing"] == [] and "pool" in " ".join(verdict(L)["missing"]), True)
        check("a missing cell is refused", "63 problems of 64" in " ".join(verdict((L + fast)[1:])["missing"]), True)
        check("the converse", verdict(L + fast, "adam", "ours")["sentences"][0].split(" [")[0], "Tuned Adam is better in reads of the data to a gap of 0.001 and 1e-06")
        check("the sentence on reads needs the arithmetic", "arithmetic" in " ".join(verdict(L + slow)["missing"]), True)
        s = verdict(five + slow)["sentences"][0]       # 600 multiplications against 400 (42 tasks), 100 (10) and 200 (3)
        check("less data, not faster", ("reads the data fewer times" in s.lower(), "more arithmetic on 55 of 64" in s, "is not faster" in s), (True, True, True))
        S.FORFEIT, keep = ("invented_0",), S.FORFEIT
        r = verdict([x for x in L + fast if x["problem"] != "invented_0"] + [line("invented_0", "adam", None)])["rs"]
        check("a task where ours was not run is lost, even if Adam fails", (r[0]["win"], r[0]["loss"], r[0]["n"]), (46, 11, 64))
        S.FORFEIT = keep

        # the four conditions one by one
        def state(x, fam=None):
            rows = [dict(problem=str(i), family=str(fam[i] if fam else i), a=math.exp(q), b=1.0, a_end=9, b_end=9, x=q, groups={}) for i, q in enumerate(x)]
            z = S.summary(rows)
            z.update(groups={(g, c): S.summary([]) for g in S.DECIDED for c in S.DECIDED[g]}, unit="reads", target=1e-3)
            return S.judge([z])[0]
        q = state([-0.5] * 43 + [0.4] * 21)
        check("43 wins of 64: better", (q["conditions"], q["state"]), ((True,) * 4, "better"))
        check("42 wins of 64", state([-0.5] * 42 + [0.4] * 22)["conditions"][0], False)
        check("a median ratio of 0.82", state([-0.2] * 50 + [0.1] * 14)["conditions"], (True, True, True, False))
        check("50 wins in few families", state([-0.5] * 50 + [0.4] * 14, [0] * 45 + list(range(1, 20)))["conditions"][1], False)
        check("the roles exchanged", state([0.5] * 43 + [-0.4] * 21)["state"], "worse")

        def said(*states, group="open", **k):          # states in the order of S.PRIMARY: 1e-3 reads, seconds, 1e-6 reads, seconds
            g = {("difficulty", "up to 20"): {"n": 30, "win": 28, "loss": 2, "state": group}}
            ok = {t: {"n": 64, "win": 10, "loss": 50} for t in (1e-3, 1e-6)}
            return " ".join(S.sentences([dict(a, state=b, groups=g) for a, b in zip(v["rs"], states)], None, ok, ok, count=64, families=64, **k)[0])
        b, o = "better", "open"
        x = said(b, o, b, b)
        check("seconds at one gap", ("faster than tuned Adam to a gap of 1e-06; at 1e-06 a standard solver" in x.lower().replace("adam", "Adam"), "on 50 of 64" in x, "in seconds, no difference shown at 0.001" in x.replace("In", "in")), (True,) * 3)
        check("no difference", said(o, o, o, o).count("o difference shown"), 2)
        check("a declared group", "is better in the declared group difficulty up to 20" in said(o, o, o, o, group=b), True)
        check("never more efficient when one test fails", any("ore efficient" in said(*[o if i == j else b for i in range(4)]) for j in range(4)), False)
        check("a verdict that changes in the second setting", "(with ridge 1/n only" in said(b, b, b, b, second=[("with ridge 1/n", [dict(a, state=o) for a in v["rs"]])]), True)

        c = [line("invented_0", "adam", 7.0, choice={"target": 1e-3, "unit": "passes"}), line("invented_0", "adam", 5.0, choice={"target": 1e-6, "unit": "passes"}),
             line("invented_0", "adam", None, choice={"target": 1e-3, "unit": "seconds"}, undecided=True), line("invented_0", "ours", 3.0)]
        D = load(c)
        check("one configuration per target", [D.value("invented_0", "main", "adam", t, "reads")["v"] for t in (1e-3, 1e-6)], [7.0, 5.0])
        q = S.compare(D, "ours", "adam", 1e-3, "seconds", ["invented_0"])
        check("undecided in seconds: a tie", (q["win"], q["tie"], q["undecided"]), (0, 1, 1))
        five = line("invented_1", "adam", 3.0)
        five["runs"][5:] = line("invented_1", "adam", None)["runs"][5:]
        check("five seeds of ten: a failure", load([five]).value("invented_1", "main", "adam", 1e-3, "reads")["v"], INF)
        cut = line("invented_2", "adam", 3.0)
        for q in cut["runs"]:
            q["status"], q["points"] = "stopped: reached 0.001", [[3.0, 1, 9e-4, 0, 1]]
        D = load([cut])
        check("a run stopped at 1e-3 says nothing at 1e-6", (D.value("invented_2", "main", "adam", 1e-3, "reads")["v"], D.value("invented_2", "main", "adam", 1e-6, "reads")), (3.0, None))
        q = load([line("invented_5", "adam", 4.0, arithmetic_per_pass=1e6)]).value("invented_5", "main", "adam", 1e-3, "arithmetic")
        check("arithmetic from the cost of a pass", q["v"], 4e6)
        near = [line("invented_3", "ours", 1.0, 1.0), line("invented_3", "adam", 1.09, 1.0), line("invented_4", "ours", 1.0, 1.0), line("invented_4", "adam", 1.11, 1.0)]
        q = [S.compare(load(near), "ours", "adam", 1e-3, u, ["invented_3", "invented_4"]) for u in ("reads", "seconds")]
        check("a tie within 10 % in seconds only", [(x["win"], x["tie"]) for x in q], [(2, 0), (1, 1)])
        # the clock of a problem: our method takes 2 s in the main line and 4 s in the other one, where a published method takes 6 s; it is worth 3 s on the main clock
        keep, S.OURS = S.OURS, "ours"
        t3 = [dict(line("invented_6", "ours", 2.0, 1.0), timed=True, line=0, kind="main"), dict(line("invented_6", "ours", 2.0, 2.0), timed=True, line=1, kind="published1"),
              dict(line("invented_6", "other", 3.0, 2.0), timed=True, line=1, kind="published1"), dict(line("invented_6", "lost", 3.0, 2.0), timed=True, line=2, kind="published2")]
        D = load(t3)
        S.OURS = keep
        check("two timed lines, one clock", ([D.value("invented_6", "main", m, 1e-3, "seconds_numpy")["v"] for m in ("ours", "other")], D.value("invented_6", "main", "lost", 1e-3, "seconds"),
                                             D.no_clock), ([2.0, 3.0], None, ["invented_6 main line 2"]))
        q = load([dict(x, timed=True, method=m) for x, m in ((line("invented_7", "", 2.0, 1.0), "ours"), (line("invented_7", "", 3.0, 1.0), "adam"), (line("invented_7", "", 1.0, 1.0), "adam_compiled"))])
        check("compiled code does not meet numpy code", [v["v"] for v in q.two("invented_7", "main", "ours", "adam", 1e-3, "seconds")], [2.0, 3.0])
        half = [dict(line("invented_8", "ours", 2.0), seeds=list(v)) for v in (range(10, 15), range(15, 20))]
        for x in half:
            x["runs"] = [r for r in x["runs"] if r["seed"] in x["seeds"]]
        (d / "_job-1.jsonl.gz").write_bytes(__import__("gzip").compress((json.dumps(half[0]) + "\n").encode()))
        D = load([half[1], dict(half[1], runs=[], error="x")])
        (d / "_job-1.jsonl.gz").unlink()
        check("seeds of two jobs, one of them compressed; an error hides nothing", D.value("invented_8", "main", "ours", 1e-3, "reads")["n"], 10)
        far = line("invented_9", "ours", 60.0, point_columns=["passes", "loop_seconds", "relative_gap", "matrix_passes", "updates"], f0=1.0, fref=0.5, abs_target=1e-3)
        for r in far["runs"]:
            r["points"] = [[0, 0, 1.0, 0, 0], [60.0, 1, 1e-3, 30.0, 1], [80.0, 2, 1e-7, 50.0, 1]]
        D = load([far])
        check("the limit of 100 is in reads for the unit reads", [D.value("invented_9", "main", "ours", t, u)["v"] for t, u in ((1e-3, "reads"), (1e-6, "reads"), (1e-6, "rows"))], [90.0, INF, 80.0])
        check("targets of the sources", [D.gap("invented_9", "main", t) for t in ("abs", "opt:1e-06")], [0.002, 1e-6])
    check("break-even: 1 ms more, 2 passes of 1000 rows less", S.break_even({"v": 0.003, "rows": 1.0}, {"v": 0.002, "rows": 3.0}, 1000), 0.5)
    trials = [(2.0, 2.0), (8.0, 8.0), (INF, 100.0)]    # expected best of 1, 2, 3 draws: 110/3, (2 + 2 + 8)/3 = 4, 2
    check("price of tuning", [S.price(trials, x)[0] for x in (40, 4.0, 3.9, 1.0)], [1, 2, 3, None])


def whole(out):
    """The whole chain on invented results in the formats of suite.py, adam_star.py and timing.py: figures.py must run and allow a sentence."""
    import figures  # noqa: E402
    rng = np.random.default_rng(1)
    col = ["passes", "loop_seconds", "relative_gap", "matrix_passes", "updates", "other_reads", "arithmetic"]
    speed = {"ours": 1.0, "adam_star": 5.0, "adam_default": 9.0, "lbfgs": 6.0, "saga": 8.0, "sklearn_lbfgs": 6.0}
    with tempfile.TemporaryDirectory() as t:
        for d in ("invented", "timing"):
            (Path(t) / d).mkdir()
        files = {**{"invented/" + m: [] for m in speed}, "timing/timing": []}
        for i in range(64):
            head = dict(problem=f"invented_{i}", lam_name="main", n=int(rng.choice([800, 5000, 20000])), d=int(rng.choice([8, 60, 400])), K=int(rng.choice([2, 5])))
            for m, v in speed.items():
                v = v * rng.uniform(0.6, 1.8)

                def points(target, noise=1.0, slow=1.0):
                    n = [round(float(v * noise * k), 4) for k in range(1, 40)]
                    pts = [[0, 0, 1.0, 0, 0, 0, 0]] + [[p, p * slow * (2e-3 if m == "ours" else 1e-3), 10.0 ** -k, 0.1 * p if m == "ours" else 0, 5 * k, 0.05, p * 1e6 * (3 if m == "ours" else 1)]
                                                       for k, p in enumerate(n, 1)]
                    last = next((k for k, q in enumerate(pts) if q[2] <= target * 1.001), len(pts) - 1)
                    return [q for q in pts[:last + 1] if q[0] <= 100]
                for c in [(g, u) for g in S.GAPS for u in ("passes", "seconds")] if m == "adam_star" else [None]:
                    runs = [{"seed": s, "status": "complete", "points": points(c[0] if c else 1e-9, rng.uniform(0.9, 1.1))} for s in range(10, 20)]
                    if m != "saga" and (c is None or c == (1e-6, "passes")):
                        for r in runs[:3]:
                            r["held"] = [[q[0], 0.3, 0.1 + rng.uniform(0.01, 0.3) * q[2] ** 0.8] for q in r["points"]]
                    x = dict(head, method=m, track="default" if m in ("ours", "sklearn_lbfgs") else "tuned", runs=runs, point_columns=col, **({"choice": {"target": c[0], "unit": c[1]}} if c else {}))
                    if m != "sklearn_lbfgs":
                        files["invented/" + m].append(x)
                    if c is None or c[1] == "seconds":
                        for name, slow in ((m, 3.0), (m + "_compiled", 1.0)) if m in ("ours", "adam_star") else ((m, 3.0),):
                            files["timing/timing"].append(dict({k: z for k, z in x.items() if k not in ("lam_name", "point_columns")}, lam="main", timed=True, method=name,
                                                               runs=[{"seed": 10 + j // 3, "points": [q[:3] for q in points(c[0] if c else 1e-9, slow=slow)]} for j in range(30)]))
        for f, lines in files.items():
            (Path(t) / (f + ".jsonl")).write_text("\n".join(map(json.dumps, lines)))
        sys.argv = ["figures.py", "--results", t, "--suite", "invented", "--ours", "ours:default", "--out", out]
        figures.main()
    text = (Path(out) / "numbers_rec.tex").read_text()
    check("the whole chain allows a sentence", "{\\RecVerdict}{More efficient than tuned Adam on this suite" in text, True)


def bench():
    """The development cells. count.py is run by the reader of this file; its rule: the matrix passes of the first list are not added."""
    import count as C, dev_score  # noqa: E401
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


if __name__ == "__main__":
    formulas()
    constructed()
    if "--bench" in sys.argv:
        bench()
        print("failures:", check.bad)
        sys.exit(check.bad > 0)
    with tempfile.TemporaryDirectory() as folder:
        whole(sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else folder)
    print("failures:", check.bad)
    sys.exit(check.bad > 0)
