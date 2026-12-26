#!/usr/bin/env python3
"""Tests of blocks.py: the plans, and what `submit` and `run` do and do not do. No job is submitted and no problem is opened (a few seconds).
  python3 adam/recognized/test_blocks.py"""
import contextlib
import io
import json
import sys
import tempfile
from argparse import Namespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blocks as B
import problems
import rivals
import suite
import timing


def test_plans():
    """Every unit once, the same plan twice, times and memory within the limits, all the tasks of the design."""
    jobs = 0
    for b in B.BLOCKS:
        P = B.make_plan(b)
        assert P == B.make_plan(b), b
        units = [json.dumps(u) for j in P["jobs"] for u in j["units"]]
        assert len(units) == len(set(units)), b
        assert all(1 <= j["minutes"] <= B.LIMIT and 4 <= j["gb"] <= 48 and j["cores"] in (4, 5, 8, 10, 12, 20) for j in P["jobs"]), b
        assert all(j["alone"] == (j["units"][0][0] in ("timing", "pace")) and len({B.stage(u) for u in j["units"]}) == 1 for j in P["jobs"]), b
        jobs += len(P["jobs"])
        for j in P["jobs"]:                                           # a job of rivals too long for 8 cores gets more of them; the largest matrices of ct_adam12 have a machine with room for them
            assert j["units"][0][0] != "rival" or j["cores"] == B.MANY or j["expected"] * B.MARGIN <= B.LIMIT, (b, j)
            assert j["gb"] >= 20 or not any(u[1] == "cc18_167121" and u[3] == B.MATRIX for u in j["units"]), (b, j)
    main = [u for j in B.make_plan("2-main-A")["jobs"] for u in j["units"]]
    A = set(problems.names("cc18", "fresh"))
    for m in (*suite.REGISTERED, "lbfgs"):
        assert {u[1] for u in main if u[3] == m} == A, m
    checked = {m: {u[1] for u in main if u[3] == m} for m in suite.REFERENCE.values()}
    assert all(A - x <= {p for p in A if B.slow(p)} and len(x) >= 55 for x in checked.values()), {m: A - x for m, x in checked.items()}      # the reference programs: left out on slow problems only
    big = sorted((p for p in A if B.costly(p)), key=lambda p: -B.costly(p))
    assert len(big) == 3 and [u[1] for u in main if u[0] == "adam"][:3] == [u[1] for u in main if u[0] == "pace"][:3] == list(dict.fromkeys(u[1] for u in main if u[3] == B.MATRIX))[:3] == big, "the three largest tasks go first"
    assert sorted(u[1] for u in main if u[0] == "adam") == sorted(A) and all(j["cores"] in (8, B.MANY) and j["minutes"] <= 110 for j in B.make_plan("2-main-A")["jobs"] if j["units"][0][0] == "adam"), "one cell, one chain of jobs"
    assert all("adam_star" in B.arms(p, lam) for p in A for lam in ("main", "ill")) and {p for p in A if "adam_metric" not in B.arms(p, "main")} == set(big)
    for p in A:                                                       # ten reporting seeds, each once, whatever the groups
        for m in suite.REGISTERED:
            seeds = [s for u in main if u[1] == p and u[3] == m for s in (u[4] if len(u) > 4 else range(10, 20))]
            assert sorted(seeds) == list(range(10, 20)), (p, m)
    time_a, pub = ([u for j in B.make_plan(b)["jobs"] for u in j["units"]] for b in ("3-time-A", "8-published-A"))
    names = lambda units, p, kind: sorted(m for u in units if u[1] == p and u[0] == kind for m in (u[3].split(":")[-1].split(",")))
    for p in A:                                                       # every rival tuned once and timed once; the main line in two parts on the slow problems
        assert names(time_a, p, "rival") == sorted(rivals.MAIN) and names(pub, p, "rival") == names(pub, p, "timing") == sorted(rivals.OTHERS), p
        assert names(time_a, p, "timing") == (["main", "published0"] if B.slow(p) else ["main"]), p
        assert {u[3] for u in pub if u[1] == p and u[0] == "suite"} == {suite.TWO_CLASSES.get(m, m) if problems.meta(p)["expected"]["K"] == 2 else m for m in suite.PUBLISHED} - set(B.COMPILED_TOO), p
    lines = {b: {(problems.meta(u[1])["suite"], u[2]) for j in B.make_plan(b)["jobs"] for u in j["units"] if u[0] == "timing"} for b in B.BLOCKS}
    assert lines == {"1-refs-A": set(), "2-main-A": set(), "3-time-A": {("cc18", "main")}, "4-E": {("libsvm", "main")}, "5-FG": {("bopt", "main"), ("bopt", "l01"), ("bopt", "l10")}, "6-C": {("imdb", "main")},
                     "7-B": {("promise", "main")}, "8-published-A": {("cc18", "main")}, "9-D": set(), "10-second": {("cc18", "ill"), ("cc18rms", "main")}}, lines      # where seconds are measured
    assert sorted(rivals.MAIN + rivals.OTHERS) == sorted(rivals.rows.METHODS) and not any("adam_metric" in B.arms(p, "ill") for p in A)
    assert "adam_metric" not in B.arms("lib_mushrooms", "main") and not any(u[0] == "rival" for b in B.BLOCKS if b[0] not in "38" for j in B.make_plan(b)["jobs"] for u in j["units"])
    assert {u[1] for b in B.BLOCKS for j in B.make_plan(b)["jobs"] for u in j["units"]} >= set(problems.names(status="fresh"))
    return (f"{len(B.BLOCKS)} blocks, {jobs} jobs; adam_metric not planned on {', '.join(big)}; {len({u[1] for u in main if len(u) > 4 and u[3] == B.MATRIX})} tasks with the seeds of ct_adam12 in several jobs; reference programs not run on "
            + str({m: sorted(A - x) for m, x in checked.items()}))


def test_variants():
    """grit_ramp (the first form of grit alone) where grit.py chooses its second form, and there only: one cheap unit of the first stage in every block that runs grit, one entry of the main timing line. The answer of grit.py is replaced by a stand-in."""
    keep, few = B.sizes.grit_engine, lambda n, d, K, nnz=None: "quad" if (d if K == 2 else K * d) <= 60 else "ramp"
    try:
        B.sizes.grit_engine = lambda *z, **k: "ramp"
        plain = {b: [u for j in B.make_plan(b)["jobs"] for u in j["units"]] for b in B.BLOCKS}
        assert not any(u[3] == "grit_ramp" for x in plain.values() for u in x), "with one kind of loops there is nothing to add"
        B.sizes.grit_engine = few
        A = problems.names("cc18", "fresh")
        other = {p for p in A if few(*B.dims(p)[:3]) == "quad"}
        assert 5 < len(other) < len(A)
        for b, x in plain.items():
            jobs = B.make_plan(b)["jobs"]
            more = [u for j in jobs for u in j["units"] if u[3] == "grit_ramp"]
            assert sorted(json.dumps(u) for j in jobs for u in j["units"] if u[3] != "grit_ramp") == sorted(map(json.dumps, x)), (b, "the other units do not change")
            assert {(u[1], u[2]) for u in more} == {(u[1], u[2]) for u in x if u[0] == "suite" and u[3] == "grit" and few(*B.dims(u[1])[:3]) == "quad"}, b
            assert all(u[4:] == ["default"] and B.stage(u) == 1 and B.seconds_of(tuple(u))[0] < 600 and B.cells_of(tuple(u)) == [("default", None)] for u in more), b
        assert {u[1] for j in B.make_plan("2-main-A")["jobs"] for u in j["units"] if u[3] == "grit_ramp"} == other
        for p in (min(other), min(set(A) - other)):
            got = [e for e in timing.make_item(p, lines=[])[0]["entries"] if e.get("name") == "grit_ramp"]
            assert got == ([{"stack": "compiled", "label": "grit_ramp", "entry": timing.COMPILED["grit"], "cfg": {"engine": "ramp"}, "name": "grit_ramp", "track": "default"}] if p in other else []), p
    finally:
        B.sizes.grit_engine = keep
    return f"{len(other)} of {len(A)} tasks with the stand-in; with the grit.py of this folder: {sum(bool(timing.variants(p)) for p in A)}"


def test_laplace():
    """"laplace" (a stand-in entry of suite.VARIANT): nothing while it is not there; then one unit after the registered methods on every task: ten runs where (K - 1) d <= LAPLACE, elsewhere one line with the reason, without any run."""
    keep, now = (suite.VARIANT, B.RES, suite.RES), {k: v for k, v in suite.VARIANT.items() if k != "laplace"}
    units = lambda b: [u for j in B.make_plan(b)["jobs"] for u in j["units"]]
    with tempfile.TemporaryDirectory() as d:
        try:
            suite.VARIANT = now
            plain = {b: units(b) for b in ("2-main-A", "4-E")}
            assert not any(u[3] == "laplace" for x in plain.values() for u in x)
            suite.VARIANT = {**now, "laplace": ("grit", {"engine": "laplace"})}
            small, far = [], []
            for b, x in plain.items():
                more = [u for u in units(b) if u[3] == "laplace"]
                assert {(u[1], u[2]) for u in more} == {(u[1], u[2]) for u in x if u[0] == "suite" and u[3] == "grit"} and len(units(b)) == len(x) + len(more), b
                for u in map(tuple, more):
                    D, (s, cores, gb, alone) = (B.dims(u[1])[2] - 1) * B.dims(u[1])[1], B.seconds_of(u)
                    (small if D <= timing.LAPLACE else far).append(u)
                    assert ("laplace" in timing.variants(u[1])) == (D <= timing.LAPLACE) != ("laplace" in timing.refused(u[1])) and not alone and B.stage(u) == 1.5 and s < 3600 and gb < 40, (u, s, gb)
            assert len(small) > 20 and len(far) > 5
            got = [e for e in timing.make_item(small[0][1], lines=[])[0]["entries"] if e.get("name") == "laplace"]
            assert got == [{"stack": "compiled", "label": "laplace", "entry": timing.COMPILED["grit"], "cfg": {"engine": "laplace"}, "name": "laplace", "track": "default"}]
            assert not any(e.get("name") == "laplace" for e in timing.make_item(far[0][1], lines=[])[0]["entries"])
            B.RES = suite.RES = Path(d)
            assert B.state(far[0], B.Known())[0] == "missing"
            B.run_units("suite", far[:2], "x-001", B.Known(), 10, None)
            assert [B.state(u, B.Known()) for u in far[:2]] == [("done", timing.refused(far[0][1])["laplace"])] * 2
        finally:
            suite.VARIANT, B.RES, suite.RES = keep
    return f"{len(small)} tasks with runs, {len(far)} with the reason; switched on now: {'laplace' in suite.VARIANT}"


def test_end_of_job():
    """A job of timings (stand-ins for the measures): each line is told what is left of the job; one that has less time left than its estimate is not begun, except the first. The line of a slow problem has a job of its own, which asks for the longest time."""
    names, seen = ("machine", "pin", "make_item", "time_problem", "write_line"), []
    keep, dirs = [getattr(timing, k) for k in names], (B.RES, suite.RES, B.TIMES)
    units = sorted((("timing", p, "main", "main") for p in ("cc18_28", "cc18_2074", "cc18_14952")), key=lambda u: B.seconds_of(u)[0])
    with tempfile.TemporaryDirectory() as d:
        try:
            B.RES = suite.RES = Path(d)
            B.TIMES = Path(d) / "timing" / "jobs"
            for k, f in zip(names, (dict, dict, lambda p, *a, **k: ({"problem": p, "entries": []}, []), lambda item, box, seconds: seen.append((item["problem"], seconds)) or {}, lambda f, r: None)):
                setattr(timing, k, f)
            left = B.seconds_of(units[1])[0] + 20
            _, out = quiet(B.run_timing, units, "x-001", B.Known(), left / 60)
        finally:
            for k, f in zip(names, keep):
                setattr(timing, k, f)
            B.RES, suite.RES, B.TIMES = dirs
    assert [p for p, _ in seen] == [u[1] for u in units[:2]] and all(left - 20 < s <= left for _, s in seen) and f"{units[2][1]} main main: not started" in out, (seen, out)
    jobs = [j for b in ("3-time-A", "8-published-A") for j in B.make_plan(b)["jobs"] if j["units"][0][0] == "timing"]
    assert all(not B.slow(u[1]) or j["minutes"] == B.LIMIT and len(j["units"]) == 1 for j in jobs for u in j["units"])
    return "two lines of three; " + str(sum(j["minutes"] == B.LIMIT for j in jobs)) + f" jobs of {len(jobs)} ask for {B.LIMIT} minutes"


def test_costly():
    """The unit of Adam on one of the three largest tasks (stand-ins: nothing is opened): adam_star is run, adam_metric is not, its reason is printed, and the main line of the timings does not miss it."""
    import adam_star
    keep, dirs, ran = (adam_star.get_problem, adam_star.cell), (B.RES, suite.RES), []
    p = max(problems.names("cc18", "fresh"), key=B.costly)
    with tempfile.TemporaryDirectory() as d:
        try:
            B.RES = suite.RES = Path(d)
            adam_star.get_problem, adam_star.cell = lambda p, lam: None, lambda prob, lam, arm, *a: ran.append(arm)
            B.run_adam(("adam", p, "main", None), "x-001", B.Known())
            missing = timing.make_item(p, lines=[])[1]
        finally:
            (adam_star.get_problem, adam_star.cell), (B.RES, suite.RES) = keep, dirs
    assert ran == [m for m in B.ARMS if m != "adam_metric"] and "adam_star" in missing and "adam_metric" not in missing, (ran, missing)
    assert "adam_metric" in timing.make_item("cc18_28", lines=[])[1], "elsewhere it is missed"
    assert p in B.left_out(B.make_plan("2-main-A")) and not B.left_out(B.make_plan("10-second"))
    return f"{p}: {B.costly(p) / 3600:.0f} core-hours for one arm, a chain of {B.seconds_of(('adam', p, 'main', None))[0] / 60 / B.LIMIT:.1f} jobs"


def quiet(f, *a):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        r = f(*a)
    return r, out.getvalue()


def test_submit():
    """One request per job; stops at the cap and at the first refusal; what is in the queue, done or not ready is not asked for; one timing per call."""
    with tempfile.TemporaryDirectory() as d:
        keep = B.RES, suite.RES, B.TIMES, B.queued, B.subprocess.run, problems.ref_file
        B.RES = suite.RES = Path(d)
        B.TIMES, queue, asked, refuse = Path(d) / "timing" / "jobs", set(), [], []

        def fake(cmd, **k):
            asked.append(cmd[cmd.index("-n") + 1])
            return Namespace(returncode=1 if refuse else 0, stdout="refused" if refuse else "123")
        try:
            B.queued, B.subprocess.run = lambda: set(queue), fake
            here = Path(d) / "ref"
            problems.ref_file = lambda name, lam: here
            ns = lambda b, **k: Namespace(**dict(dict(block=b, at_most=40, count=0, part_ready=False, retry=None, minutes=110), **k))  # noqa: E731
            show = lambda: quiet(B.cmd_show, Namespace(block="2-main-A", again=False, long=False))[1]  # noqa: E731
            assert "provisional" in show() and not (Path(d) / "plan").exists(), "looking at a block does not write its plan"
            quiet(B.cmd_submit, ns("2-main-A"))
            assert not asked, "nothing starts without a reference value"
            assert "provisional" not in show() and (Path(d) / "plan").exists()
            here.write_text("{}")
            _, out = quiet(B.cmd_submit, ns("2-main-A"))
            P = B.plan("2-main-A")["jobs"]
            first = [B.job_name("2-main-A", j["job"]) for j in P if j["units"][0][0] == "suite"]
            assert asked == first, "Adam waits for the registered methods"
            asked.clear()
            quiet(B.cmd_submit, ns("2-main-A", at_most=3))
            assert asked == first[:3], asked
            asked.clear(); queue.update(first[:2])
            quiet(B.cmd_submit, ns("2-main-A", count=1))
            assert asked == first[2:3], asked
            asked.clear(); queue.clear(); refuse.append(1)
            r, _ = quiet(B.cmd_submit, ns("2-main-A"))
            assert r == 1 and asked == first[:1], "a refusal is final"
            refuse.clear(); asked.clear()
            for j in P:                                               # invented results of the methods of suite.py for every task
                for u in j["units"]:
                    if u[0] == "suite":
                        suite.append(Path(d) / "cc18" / "_job-x.jsonl", [dict(problem=u[1], lam_name="main", method=u[3], track=t, **({"seeds": list(s)} if s else {})) for t, s in B.cells_of(u)])
            quiet(B.cmd_submit, ns("2-main-A"))
            assert len(asked) == 1 and not set(asked) & set(first), "what is done is not asked again; one measure alone per call; Adam waits for it"
            suite.append(Path(d) / "cc18" / "pace__job-x.jsonl", [dict(problem=u[1], lam_name="main", method="pace", ours_seconds=0.1) for j in P for u in j["units"] if u[0] == "pace"])
            asked.clear()
            quiet(B.cmd_submit, ns("2-main-A"))
            assert asked and not set(asked) & set(first), "Adam can start"
            for j in P:
                for u in j["units"]:
                    if u[0] == "adam":
                        suite.append(Path(d) / "cc18" / "adam_star__job-x.jsonl", [dict(problem=u[1], lam_name="main", method=m, track="tuned", choice=None) for m in B.ARMS])
            asked.clear()
            quiet(B.cmd_submit, ns("2-main-A"))
            assert not asked
            quiet(B.cmd_submit, ns("3-time-A"))
            T = B.plan("3-time-A")["jobs"]
            alone = [j for j in T if j["alone"] and B.job_name("3-time-A", j["job"]) in asked]
            assert asked[:len(asked) - len(alone)] == [B.job_name("3-time-A", j["job"]) for j in T if j["units"][0][0] == "rival"] and len(asked) > len(alone), "the rivals first"
            assert len(alone) <= 1 and all(u[3] == "main" and B.slow(u[1]) for j in alone for u in j["units"]), "the timings wait for the rivals, except the lines without them"
            for j in T:
                for u in j["units"]:
                    if u[0] == "rival":
                        suite.append(Path(d) / "cc18" / "rivals__job-x.jsonl", [dict(problem=u[1], lam_name="main", method=m, track="tuned", choice=None) for m in u[3].split(",")])
            asked.clear()
            quiet(B.cmd_submit, ns("3-time-A"))
            assert len(asked) == 1 and next(j for j in T if B.job_name("3-time-A", j["job"]) == asked[0])["alone"], "one timing per call"
            _, out = quiet(B.cmd_run, Namespace(block="2-main-A", job=1, retry=None, minutes=110))
            assert "nothing done" in out and "job" not in out
            try:
                B.plan("2-main-A", again=True)
                raise AssertionError("a plan with results was made again")
            except SystemExit:
                pass
        finally:
            B.RES, suite.RES, B.TIMES, B.queued, B.subprocess.run, problems.ref_file = keep
    return "ten rules"


def test_ours_seconds():
    """The time given to Adam's longer runs: to 1e-6, else to 1e-3, else none; seeds of several lines are put together."""
    def known(*runs):
        K = B.Known()
        K.raw["cc18"] = [{"problem": "cc18_28", "lam_name": "main", "method": m, "runs": [r]} for m, L in zip(suite.REGISTERED, runs) for r in L]
        return K
    good, half, bad = {"points": [[1, 2.0, 1e-3], [2, 5.0, 1e-7]]}, {"points": [[1, 3.0, 1e-3]]}, {"points": [[1, 3.0, 0.5]]}
    late = {"points": [[1, 7.0, 1e-3], [2, 9.0, 1e-7]]}
    get = lambda *r: B.ours_seconds("cc18_28", "main", known(*r))
    assert [get(r, r) for r in ([good] * 6 + [half] * 4, [good] * 5 + [half] * 5, [bad] * 5 + [good] * 5, [])] == [5.0, 2.5, None, None]
    assert [get([good] * 10, [late] * 10), get([late] * 10, [good] * 10), get([good] * 10, [bad] * 10), get([good] * 10, [half] * 10)] == [9.0, 9.0, 5.0, 5.0], "the larger of the two methods"
    return "eight cases"


if __name__ == "__main__":
    tests = {k[5:]: v for k, v in list(globals().items()) if k.startswith("test_")}
    for k in sys.argv[1:] or tests:
        print(f"{k}: ok, {tests[k]()}", flush=True)
