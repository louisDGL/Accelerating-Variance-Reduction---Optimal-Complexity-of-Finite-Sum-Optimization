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
import suite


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
    main = [u for j in B.make_plan("2-main-A")["jobs"] for u in j["units"]]
    A = set(problems.names("cc18", "fresh"))
    for m in (suite.OURS, "lbfgs"):
        assert {u[1] for u in main if u[3] == m} == A
    assert {u[1] for u in main if u[0] == "adam"} == A
    for p in A:                                                       # ten reporting seeds, each once, whatever the groups
        seeds = [s for u in main if u[1] == p and u[3] == suite.OURS for s in (u[4] if len(u) > 4 else range(10, 20))]
        assert sorted(seeds) == list(range(10, 20)), p
    pub = [u for j in B.make_plan("8-published-A")["jobs"] for u in j["units"] if u[0] == "timing"]
    for p in A:
        ms = [m for u in pub if u[1] == p for m in u[3].split(":")[1].split(",")]
        assert len(ms) == len(set(ms)) == len(suite.PUBLISHED), p
    assert {u[1] for b in B.BLOCKS for j in B.make_plan(b)["jobs"] for u in j["units"]} >= set(problems.names(status="fresh"))
    return f"{len(B.BLOCKS)} blocks, {jobs} jobs; {len({u[1] for u in main if len(u) > 4 and u[3] == suite.OURS})} tasks with the seeds of our method in several jobs"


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
            quiet(B.cmd_submit, ns("2-main-A"))
            assert not asked, "nothing starts without a reference value"
            here.write_text("{}")
            _, out = quiet(B.cmd_submit, ns("2-main-A"))
            P = B.plan("2-main-A")["jobs"]
            first = [B.job_name("2-main-A", j["job"]) for j in P if j["units"][0][0] == "suite"]
            assert asked == first, "Adam waits for our method"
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
            for j in P:                                               # invented results of our method and L-BFGS for every task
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
            assert len(asked) == 1, "one timing per call"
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
        K.raw["cc18"] = [{"problem": "cc18_28", "lam_name": "main", "method": suite.OURS, "runs": [r]} for r in runs]
        return K
    good, half, bad = {"points": [[1, 2.0, 1e-3], [2, 5.0, 1e-7]]}, {"points": [[1, 3.0, 1e-3]]}, {"points": [[1, 3.0, 0.5]]}
    assert [B.ours_seconds("cc18_28", "main", known(*r)) for r in ([good] * 6 + [half] * 4, [good] * 5 + [half] * 5, [bad] * 5 + [good] * 5, [])] == [5.0, 2.5, None, None]
    return "four cases"


if __name__ == "__main__":
    tests = {k[5:]: v for k, v in list(globals().items()) if k.startswith("test_")}
    for k in sys.argv[1:] or tests:
        print(f"{k}: ok, {tests[k]()}", flush=True)
