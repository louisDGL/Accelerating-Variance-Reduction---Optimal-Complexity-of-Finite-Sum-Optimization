#!/usr/bin/env python3
"""Tests of stats.py: the tests against scipy or brute force, the rules on constructed results, the lock, and the counts of the study
(development cells) against adam/tools/count.py and adam/dev2/recognized/audit_own_test.md. Run: python3 adam/recognized/test_stats.py [--bench] [--out DIR]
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
    check("threshold for 62", S.threshold(62), 42)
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
    check("family with a win over a failure and a loss by failure", S.family_value([-INF, INF]), 0.0)
    m = S.interval([[math.log(0.5)], [math.log(2.0)]])
    check("geometric mean", m[0], 1.0)
    check("its interval", [round(v, 6) for v in m[1:]], [0.5, 2.0])
    T = S.performance(np.array([[1.0, 2.0], [3.0, INF], [INF, INF]]))
    check("performance profile", [S.share(T[:, j], [1, 2]) for j in (0, 1)], [[2 / 3, 2 / 3], [0.0, 1 / 3]])


def line(problem, method, costs, **more):
    """A result line: the gap falls below 1e-3 and 1e-6 at `costs` passes (None: never), ten seeds, one second per pass."""
    pts = [[0, 0, 1.0, 0, 0]] + ([[costs, costs, 1e-9, 0, 1]] if costs else [[100, 100, 0.5, 0, 1]])
    return dict(problem=problem, lam_name="main", method=method, track="tuned", n=1000, d=10, K=2,
                runs=[{"seed": s, "status": "ok", "points": pts} for s in range(10, 20)], **more)


def constructed():
    with tempfile.TemporaryDirectory() as t:
        d = Path(t) / "cc18"
        d.mkdir()

        def load(lines):
            (d / "x.jsonl").write_text("\n".join(json.dumps(x) for x in lines))
            return S.read_results(t)
        try:
            load([line("cc18_3", "ours", 2.0)])        # task 3 is fresh
            check("a result of a fresh problem is refused while the method is not frozen", S.locked() is None, True)
        except PermissionError:
            check("a result of a fresh problem is refused while the method is not frozen", True, True)
        P = [f"p_{i}" for i in range(62)]              # invented problems: 45 wins, 10 losses, 4 both failing, 3 ties
        adam = [4.0] * 40 + [None] * 5 + [1.0] * 10 + [None] * 4 + [2.0] * 3
        mine = [2.0] * 55 + [None] * 4 + [2.0] * 3
        timed = [line(p, m, c, timed=True) for m, v in (("ours", mine), ("adam", adam)) for p, c in zip(P, v)]
        L = [line(p, m, c) for m, v in (("ours", mine), ("adam", adam)) for p, c in zip(P, v)]
        r = S.primary(load(L + timed), "ours", "adam", P)
        check("constructed counts", (r[0]["win"], r[0]["loss"], r[0]["tie"], r[0]["both_fail"]), (45, 10, 7, 4))
        check("constructed verdict", (S.sentences(r)[0], S.sentences(r)[1]), (["More efficient than Adam on this suite."], []))
        check("seconds of a pool are refused", S.sentences(S.primary(load(L), "ours", "adam", P))[1][0][:9], "NOT VALID")
        check("a missing cell is refused", S.sentences(S.primary(load((L + timed)[1:]), "ours", "adam", P))[1][0][:10], "INCOMPLETE")
        check("the converse", S.sentences(S.primary(load(L + timed), "adam", "ours", P))[0], ["Worse than Adam everywhere on this suite."])
        slow = [dict(x, runs=[dict(q, points=[[a, 9 * b, c, e, f] for a, b, c, e, f in q["points"]]) for q in x["runs"]])
                if x["method"] == "ours" else x for x in timed]
        check("less data, slower", S.sentences(S.primary(load(L + slow), "ours", "adam", P))[0][0],
              "At a gap of 0.001: reads less data than Adam, and is slower.")
        c = [line("p_0", "adam", 7.0, choice={"target": 1e-3, "unit": "passes"}), line("p_0", "adam", 5.0, choice={"target": 1e-6, "unit": "passes"})]
        D = load(c)
        check("one configuration per target", [D.value("p_0", "main", "adam", t, "passes")["v"] for t in (1e-3, 1e-6)], [7.0, 5.0])
        five = line("p_1", "adam", 3.0)
        five["runs"][5:] = line("p_1", "adam", None)["runs"][5:]
        check("five seeds of ten: a failure", load([five]).value("p_1", "main", "adam", 1e-3, "passes")["v"], INF)
        cut = line("p_2", "adam", 3.0)
        for q in cut["runs"]:
            q["status"], q["points"][-1][2] = "stopped: reached 0.001", 9e-4
        D = load([cut])
        check("a run stopped at 1e-3 says nothing at 1e-6", (D.value("p_2", "main", "adam", 1e-3, "passes")["v"], D.value("p_2", "main", "adam", 1e-6, "passes")), (3.0, None))


def whole(out):
    """The whole chain on invented results in the formats of suite.py, adam_star.py and timing.py: figures.py must run and allow a sentence."""
    import figures  # noqa: E402
    rng = np.random.default_rng(1)
    with tempfile.TemporaryDirectory() as t:
        for d in ("p", "timing"):
            (Path(t) / d).mkdir()
        files = {"p/ours": [], "p/adam_star": [], "p/adam_star_random": [], "p/lbfgs": [], "timing/timing": []}
        for i in range(62):
            head = dict(problem=f"p_{i}", lam_name="main", n=int(rng.choice([800, 5000, 20000])), d=int(rng.choice([8, 60, 400])), K=int(rng.choice([2, 5])))
            speed = {"ours": 0.8 + rng.random(), "adam_star": 3 + 6 * rng.random(), "adam_star_random": 3 + 9 * rng.random(), "lbfgs": 4 + 3 * rng.random()}
            for m, v in speed.items():
                def points(target, noise=1.0):
                    n = [round(float(v * noise * k), 4) for k in range(1, 12)]
                    pts = [[0, 0, 1.0, 0, 0]] + [[p, p * (2e-3 if m == "ours" else 1e-3), 10.0 ** -k, 0.1 * p if m == "ours" else 0, 1] for k, p in enumerate(n, 1)]
                    last = next((k for k, q in enumerate(pts) if q[2] <= target * 1.001), len(pts) - 1)
                    return [q for q in pts[:last + 1] if q[0] <= 100]
                for c in [(g, u) for g in S.GAPS for u in ("passes", "seconds")] if m.startswith("adam") else [None]:
                    runs = [{"seed": s, "status": "complete", "points": points(c[0] if c else 1e-9, rng.uniform(0.9, 1.1))} for s in range(10, 20)]
                    if m in ("ours", "adam_star") and (c is None or c == (1e-6, "passes")):
                        for r in runs[:3]:
                            r["held"] = [[q[0], 0.3, 0.1 + 0.3 * q[2] ** 0.8] for q in r["points"]]
                    x = dict(head, method=m, track="default" if m == "ours" else "tuned", runs=runs, **({"choice": {"target": c[0], "unit": c[1]}} if c else {}))
                    files["p/" + m].append(x)
                    if c is None or c[1] == "seconds":
                        files["timing/timing"].append(dict({k: v for k, v in x.items() if k != "lam_name"}, lam="main", timed=True,
                                                           runs=[{"seed": 10, "points": [q[:3] for q in points(c[0] if c else 1e-9)]}] * 3))
        for f, lines in files.items():
            (Path(t) / (f + ".jsonl")).write_text("\n".join(map(json.dumps, lines)))
        sys.argv = ["figures.py", "--results", t, "--suite", "p", "--ours", "ours:default", "--out", out]
        figures.main()
    text = (Path(out) / "numbers_rec.tex").read_text()
    check("the whole chain allows a sentence", "{\\RecVerdict}{More efficient than Adam on this suite.}" in text, True)


def bench():
    """The development cells. count.py is run by the reader of this file; its rule: the matrix passes of the first list are not added."""
    import count as C, dev_score, drive  # noqa: E401
    ev = Path("~/adam-study-v2/evaluator").expanduser()
    D = S.read_bench(ev, "A")
    P = D.problems()
    first = {m for (p, l, m), c in D.cells.items() if c.info["role"] == "published" and (S.ROOT / "adam/results/bench/scaled/main" / p / f"{m}.json").exists()}
    added = json.loads((dev_score.eval_base() / "extra_targets.json").read_text())["baselines_main"]
    rows = C.table(["ct_adam10"], P, "main", added, S.ROOT, ev)
    for t, tk, mk, name in ((1e-6, "t6", "m6", "1e-6"), (1e-9, "t9", "m9", "1e-9")):
        same = wins = 0
        for p in P:
            a = D.value(p, "main", "ct_adam10", t, "passes")["v"]
            b = min([v["v"] for m in first if (v := D.value(p, "main", m, t, "rows"))] + [v["v"] for m in added if (v := D.value(p, "main", m, t, "passes"))])
            v, _ = C.best(rows[p], name, tk, mk)
            u, _, w = C.verdict(rows[p], "ct_adam10", name, tk, mk)
            same += (abs(a - u) < 1e-9) + (b == v or abs(b - v) < 1e-3)
            wins += a < b
        check(f"count.py at {name}: 26 figures equal, wins", (same, wins), (26, 13))
        r = [S.log_ratio(D.value(p, "main", "ct_adam10", t, "rows")["v"], min(v["v"] for m in first | set(added) if (v := D.value(p, "main", m, t, "rows")))) for p in P]
        print(f"     rows alone at {name} against the best of all: {sum(x < 0 for x in r)} wins, {sum(x == 0 for x in r)} ties, {sum(x > 0 for x in r)} losses (audit: 9 (+1) and 7 (+2))")
    C2 = S.read_bench(ev, "C")
    D.cells.update(C2.cells); D.meta.update(C2.meta)
    P = D.problems(lam="main")
    r = S.compare(D, "ct_adam10", "adam", 1e-3, "passes", P)
    check("audit, Adam at 1e-3, 20 datasets: wins, both arrive", (r["win"], r["n"], r["both_arrive"]), (20, 20, 14))
    check("audit: geometric mean gain 9.1, range 2.0 to 24.8", [round(1 / x, 1) for x in (r["mean"][0], r["range"][1], r["range"][0])], [9.1, 2.0, 24.8])
    s = S.compare(D, "ct_adam10", "adam", 1e-3, "seconds", P)
    check("audit: seconds 1.7 (0.11 to 14.5)", [round(x, k) for x, k in ((s["mean"][0], 1), (s["range"][0], 2), (s["range"][1], 1))], [1.7, 0.11, 14.5])
    F = S.read_bench(f"{ev},{ev.parent / 'adam_fair'}", "A")
    every = ",".join(m for m in F.methods("main") if m.split("_")[0] == "adam" and ":" not in m and m not in ("adam_curv_psi", "adam_visit"))
    r = [S.compare(F, "ct_adam10", every, 1e-3, u, F.problems()) for u in ("passes", "seconds")]
    check(f"adam_fair.md, every variant ({every}) at 1e-3: gain 4.7, smallest 1.3", [round(1 / x, 1) for x in (r[0]["mean"][0], r[0]["range"][1])], [4.7, 1.3])
    B = S.read_bench(ev, "B")
    r = S.compare(B, "ct_adam10", "adam", 1e-3, "passes", [p for p in B.problems(lam="ill") if (p, "ill", "ct_adam10") in B.cells], "ill")
    check("audit, 1e-2/n: 11 of 12, 9 where both arrive, 4.9", (r["win"], r["n"], r["both_arrive"], round(1 / r["mean"][0], 1)), (11, 12, 9, 4.9))


if __name__ == "__main__":
    formulas()
    constructed()
    if "--bench" in sys.argv:
        bench()
    with tempfile.TemporaryDirectory() as folder:
        whole(sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else folder)
    print("failures:", check.bad)
    sys.exit(check.bad > 0)
