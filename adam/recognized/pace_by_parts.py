#!/usr/bin/env python3
"""Seconds of the two registered methods on a task where the unit "pace" of blocks.py cannot end inside one job.

Written on 26 December 2026, after the freeze, for cc18_167121 (Devnagari-Script); it changes no locked file and calls
their functions. `blocks.run_paces` runs each registered method four times (seeds 10, 10, 11, 12, the first one
discarded) down to the gap 1e-6, and keeps the median time to 1e-6, or to 1e-3 when fewer than six runs in ten arrive at
1e-6 (`blocks.to_gap`). On this task the matrix method never arrives at 1e-6: each run would last its 100 passes, about
an hour, and a job of the cluster lasts at most two hours.

The runs with the same seeds are already in the result files (block 2, kind suite). This program reads there which seeds
arrive at 1e-6 and at 1e-3 within 100 passes. When the arrivals at 1e-6 cannot reach six in ten, whatever the runs that
the clock had cut would have done, the number that `to_gap` keeps depends on the times to 1e-3 only: the runs are then
stopped at 1e-3, and a seed that did not arrive there in 100 passes counts as not arrived, without being run again.
Otherwise the program stops and writes nothing.

    python3 adam/recognized/pace_by_parts.py cc18_167121 --tag 2-main-A-033        (alone on a machine)
"""
import argparse, math, statistics, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "bench")]
import blocks, problems, suite, timing                                       # noqa: E402

SEEDS = (10, 11, 12)


def arrivals(p, lam, m):
    """{seed: (passes to 1e-3 or None, passes to 1e-6 or None, last pass)} of the runs of block 2."""
    out = {}
    for r in blocks.Known().lines(problems.meta(p)["suite"]):
        if (r["problem"], r["lam_name"], r["method"]) == (p, lam, m) and not r.get("error"):
            for x in r.get("runs", ()):
                first = [next((q[0] for q in x["points"] if q[2] is not None and float(q[2]) <= t), None) for t in (1e-3, 1e-6)]
                out[x["seed"]] = (*first, x["points"][-1][0])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("problem"); ap.add_argument("--lam", default="main"); ap.add_argument("--tag", required=True); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    p, lam = a.problem, a.lam
    plan = {}
    for m in suite.REGISTERED:
        got = arrivals(p, lam, m)
        if not set(SEEDS) <= set(got):
            sys.exit(f"{m}: the seeds {SEEDS} are not all in the result files")
        possible = sum(got[s][1] is not None or got[s][2] < 99 for s in SEEDS)          # arrived at 1e-6, or cut before 100 passes
        if possible >= 0.6 * len(SEEDS):
            plan[m] = ([1e-3, 1e-6], SEEDS, ())                                         # as in blocks.run_paces
        else:
            late = [s for s in SEEDS if got[s][0] is None and got[s][2] < 99]
            if late:
                sys.exit(f"{m}: seeds {late} were cut before 100 passes and had not reached 1e-3: nothing can be said")
            plan[m] = ([1e-3], tuple(s for s in SEEDS if got[s][0] is not None), tuple(s for s in SEEDS if got[s][0] is None))
        print(f"{m}: passes to 1e-3, to 1e-6, last pass, by seed: { {s: got[s] for s in SEEDS} }\n   stop at {min(plan[m][0]):g}, seeds {plan[m][1]}, counted as not arrived: {plan[m][2]}", flush=True)
    if a.dry:
        return
    timing.pin()
    prob, sec, detail = timing.load(p, lam), {}, {}
    for m, (targets, seeds, absent) in plan.items():
        e = {"stack": "compiled", "label": m, "entry": timing.COMPILED[m], "cfg": None}
        runs = [timing.run_entry(prob, e, targets, s)[0] for s in (seeds[0], *seeds)][1:]
        never = [[[0.0, 0.0, 1.0]] for _ in absent]
        sec[m] = blocks.to_gap(runs + never)
        detail[m] = {"stopped_at": min(targets), "seeds": list(seeds), "not_arrived_in_the_result_files": list(absent),
                     "seconds_to_1e-3": [next((q[1] for q in x if q[2] <= 1e-3), None) for x in runs], "seconds_to_1e-6": [next((q[1] for q in x if q[2] <= 1e-6), None) for x in runs]}
        print(m, sec[m], detail[m], flush=True)
    one = max([x for x in sec.values() if x is not None], default=None)
    suite.append(blocks.RES / problems.meta(p)["suite"] / f"pace__job-{a.tag}.jsonl",
                 [{"problem": p, "lam_name": lam, "method": "pace", "seconds": sec, "ours_seconds": one, "node": suite.hostlabel.label(), "cpu": suite.hostlabel.cpu(),
                   "by": "pace_by_parts.py", "detail": detail}])
    print(f"{p} {lam}: seconds of the registered methods, compiled: {sec}", flush=True)


if __name__ == "__main__":
    main()
