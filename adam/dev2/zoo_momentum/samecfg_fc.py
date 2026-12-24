"""Lineage zoo_momentum: adam_visit and zm_tv_fc on codrna, each at both selected configurations (the evaluator's
result files), reporting seeds 10 to 19, one run each (an analysis of the selected cells, not a selection).
Usage: python3 work/samecfg_fc.py"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_zm2 as c  # noqa: E402

CFG = {"adam_visit's": {"lr": 5.3817370576237735, "eps_rel": 1.5874010519681994},
       "zm_tv_fc's": {"lr": 2.6908685288118868, "eps_rel": 1.0}}


def one(job):
    name, which, seed = job
    prob = c.core.load_problem("codrna")
    prob.b = 128
    m = c.load(name)
    rec = c.core.Recorder(prob, budget=100, stop_gap=1e-6)
    with np.errstate(all="ignore"):
        m.run(prob, dict(CFG[which]), seed, rec)
    rec.finish()
    hit = [p for p in rec.points if p[2] <= 1e-6]
    return job, (hit[0][0] + hit[0][3]) if hit else None


if __name__ == "__main__":
    jobs = [(n, w, s) for n in ("adam_visit", "zm_tv_fc") for w in CFG for s in range(10, 20)]
    res = {}
    with ProcessPoolExecutor(len(os.sched_getaffinity(0))) as ex:
        for job, tot in ex.map(one, jobs):
            res.setdefault(job[:2], []).append(tot)
    for key, vals in res.items():
        v = [x if x is not None else np.inf for x in vals]
        print(f"SAMECFG codrna {key[0]:<10} at {key[1]:<13}: median {np.median(v):.4g} reach {sum(x is not None for x in vals)}/10 "
              f"per seed {[None if x is None else round(x, 3) for x in vals]}", flush=True)
