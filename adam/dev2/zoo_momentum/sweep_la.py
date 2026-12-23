"""Lineage zoo_momentum: the look-ahead laws on adam_curv_psi at its evaluator-selected lr, seeds 0 to 3 (below 10;
design runs, not reporting seeds): base, Nesterov form, Adan weight b2a in {0.01, 0.02, 0.04, 0.08, 0.16}.
Prints passes + matrix passes to 1e-6 (budget 100 passes; the run stops at 1e-6). Also checks _zm_mf2 (options off)
against _mf_engine on mushrooms, seed 3, 600 updates. Usage: python3 work/sweep_la.py"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_zm2 as c  # noqa: E402

SEL = {"w8a": 0.04585020216023356, "sensorless": 0.25936791093020195, "mushrooms": 0.6168843301631763,
       "shuttle": 1.2337686603263527}
SETS = [("base", {}), ("nest", {"_nest": True})] + [(f"adan{a:g}", {"_adan": a}) for a in (0.01, 0.02, 0.04, 0.08, 0.16)]


def one(job):
    import _zm_curv
    ds, name, extra, seed = job
    prob = c.core.load_problem(ds)
    prob.b = 128
    ac = c.load("adam_curv_psi")
    rec = c.core.Recorder(prob, budget=100, stop_gap=1e-6)
    with np.errstate(all="ignore"):
        _zm_curv.run_curv(prob, dict({"lr": SEL[ds]}, **extra), seed, rec, ac.FIXED)
    rec.finish()
    hit = [p for p in rec.points if p[2] <= 1e-6]
    return job, (hit[0][0] + hit[0][3]) if hit else None, rec.points[-1][2]


if __name__ == "__main__":
    import _mf_engine, _zm_mf2  # noqa
    mf = c.load("mf_merge1")
    prob = c.core.load_problem("mushrooms")
    prob.b = 128
    a = c.one(prob, lambda p, cf, s, r: _mf_engine.run_mf(p, cf, s, r, mf.FIXED), {"lr": 0.6169}, 3, 600)
    b = c.one(prob, lambda p, cf, s, r: _zm_mf2.run_mf(p, cf, s, r, mf.FIXED), {"lr": 0.6169}, 3, 600)
    print(f"(5) mushrooms: _zm_mf2(options off) vs _mf_engine: max|dW| = {np.abs(a[0] - b[0]).max():.3e}; grads {a[2]} {b[2]}; "
          f"matrix {a[3]} {b[3]}; max|dgap| {max(abs(x - y) for x, y in zip(a[1], b[1])):.3e}", flush=True)
    jobs = [(ds, n, e, s) for ds in ("sensorless", "w8a", "shuttle", "mushrooms") for n, e in SETS for s in range(4)]
    with ProcessPoolExecutor(len(os.sched_getaffinity(0))) as ex:
        for job, tot, last in ex.map(one, jobs):
            print(f"LA {job[0]:<10} {job[1]:<9} seed {job[3]}: passes+matrix to 1e-6 {tot}, last gap {last:.3e}", flush=True)
