"""Lineage zoo_momentum: same-lr comparison of mf_merge1 and zm_mf_xg on the reporting seeds 10 to 19 (an analysis of
the selected configurations, not a selection): each method at its own selected lr and at the other's.
Prints, per (dataset, method, lr), passes + matrix passes to 1e-6 per seed (None = not reached in 100 passes) and the
median (inf counted for the seeds that do not reach). Usage: python3 work/samelr.py <datasets comma-separated> [ill]  (ill: lam = 1e-2/n, the stage B selections)"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_zm2 as c  # noqa: E402

# selected lr of the registered tuning (evaluator's result files of mf_merge1 and zm_mf_xg, lam main), (base, xg)
SEL = {"mushrooms": (0.6168843301631763, 0.8724061861322062), "shuttle": (1.2337686603263527, 1.0374716437208078),
       "sensorless": (0.25936791093020195, 0.30844216508158817), "w8a": (0.04585020216023356, 0.06484197773255049),
       "ijcnn1": (0.05452538663326289, 0.05), "phishing": (0.09170040432046712, 0.07711054127039704),
       "protein": (0.016210494433137622, 0.01927763531759926), "connect4": (0.02292510108011678, 0.03855527063519852)}


# stage B (lam = 1e-2/n): (base, xg) selected lr, from the result files (mf_merge1: private copy of merge_free; mine)
SEL_ILL = {"w8a": (0.05452538663326289, 0.04585020216023356), "shuttle": (0.12968395546510098, 0.18340080864093425),
           "mushrooms": (1.467206469127474, 4.149886574883231)}
LAM = "ill" if len(sys.argv) > 2 and sys.argv[2] == "ill" else "main"
if LAM == "ill":
    SEL = SEL_ILL


def one(job):
    ds, name, lr, seed = job
    prob = c.core.load_problem(ds, lam=LAM)
    prob.b = 128
    m = c.load(name)
    rec = c.core.Recorder(prob, budget=100, stop_gap=1e-6)
    with np.errstate(all="ignore"):
        m.run(prob, {"lr": lr}, seed, rec)
    rec.finish()
    hit = [p for p in rec.points if p[2] <= 1e-6]
    return job, (hit[0][0] + hit[0][3]) if hit else None


if __name__ == "__main__":
    dss = sys.argv[1].split(",")
    jobs = [(ds, name, lr, s) for ds in dss for name in ("mf_merge1", "zm_mf_xg") for lr in SEL[ds]
            for s in range(10, 20)]
    res = {}
    with ProcessPoolExecutor(len(os.sched_getaffinity(0))) as ex:
        for job, tot in ex.map(one, jobs):
            res.setdefault(job[:3], []).append(tot)
    for key, vals in res.items():
        v = [x if x is not None else np.inf for x in vals]
        print(f"SAME {LAM} {key[0]:<10} {key[1]:<9} lr {key[2]:.4g}: median {np.median(v):.4g} reach {sum(x is not None for x in vals)}/10 "
              f"per seed {[None if x is None else round(x, 2) for x in vals]}", flush=True)
