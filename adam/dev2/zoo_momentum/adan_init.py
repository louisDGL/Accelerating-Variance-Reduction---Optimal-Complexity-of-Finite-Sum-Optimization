"""Lineage zoo_momentum, round 2: does the initialisation of Adan matter here? zm_adan (zeros, round 1) against
zm_adan2 (the paper's m_0 = g_0, v_0 = 0, v_1 = g_1 - g_0, n_0 = g_0^2), each at the lr the evaluator selected for
zm_adan, design seeds 0 and 1, 100 passes (no early stop). Prints passes to 1e-3 and the gap at 100 passes.
Usage (cluster): python3 work/adan_init.py"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_zm2 as c  # noqa: E402

SEL = {"mushrooms": 0.024675373206527053, "phishing": 0.020749432874416156, "w8a": 0.0073360323456373696,
       "rcv1": 0.049350746413054106, "mnist": 0.04149886574883231, "protein": 0.004362030930661031,
       "shuttle": 1.5792238852177314}


def one(job):
    ds, name, seed = job
    prob = c.core.load_problem(ds)
    prob.b = 128
    m = c.load(name)
    rec = c.core.Recorder(prob, budget=100, stop_gap=0.0)
    with np.errstate(all="ignore"):
        m.run(prob, {"lr": SEL[ds]}, seed, rec)
    rec.finish()
    hit = [p for p in rec.points if p[2] <= 1e-3]
    return job, (hit[0][0] if hit else None), rec.points[-1][2], min(p[2] for p in rec.points)


if __name__ == "__main__":
    jobs = [(ds, nm, s) for ds in SEL for nm in ("zm_adan", "zm_adan2") for s in (0, 1)]
    with ProcessPoolExecutor(len(os.sched_getaffinity(0))) as ex:
        for job, p3, last, best in ex.map(one, jobs):
            print(f"ADAN {job[0]:<10} {job[1]:<9} seed {job[2]}: passes to 1e-3 {p3}, gap at 100 passes {last:.3e}, "
                  f"smallest gap {best:.3e}", flush=True)
