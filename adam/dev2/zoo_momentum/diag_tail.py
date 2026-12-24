"""Lineage zoo_momentum, round 2: what sets the tail (1e-6 -> 1e-9) of the leading method ms_adam_one_v2 (lineage
merge_strict)? Design seeds 0 to 3 only (below 10). Each run stops at a gap of 1e-9 or 100 passes. For every
(dataset, configuration) the script prints, per seed and as a median over the seeds, passes + matrix passes at the
first checkpoint with a gap <= 1e-3, 1e-6, 1e-9 (inf if not reached), and the tail length (1e-9 minus 1e-6).
Configurations: the leader at its selected lr (evaluator's cell) with one override (cfg keys "_x" override option
x, the ablation hook of the engine) or a multiple of lr.
Usage (cluster, from the root of the private copy): python3 work/diag_tail.py <datasets comma-separated> [seeds]"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_zm2 as c  # noqa: E402

# selected lr of ms_adam_one_v2 in the evaluator's cells (lam main)
SEL = {"w8a": 0.07711054127039704, "connect4": 0.02292510108011678, "mnist": 0.3668016172818685,
       "shuttle": 1.2337686603263527, "mushrooms": 0.6168843301631763, "phishing": 0.09170040432046712,
       "protein": 0.016210494433137622, "sensorless": 0.21810154653305155, "rcv1": 0.3668016172818685,
       "realsim": 0.30844216508158817, "seismic": 0.09170040432046712, "ijcnn1": 0.05452538663326289,
       "codrna": 0.04585020216023356}
MATRIX = [("base", 1.0, {}), ("beta1=0", 1.0, {"_beta1": 0.0}), ("beta2=0.8", 1.0, {"_beta2": 0.8}),
          ("beta2=0.95", 1.0, {"_beta2": 0.95}), ("rows x2", 1.0, {"_rows": 2048, "_rows_mult": 16.0}),
          ("cap 0.25", 1.0, {"_refresh_cap": 0.25}), ("lr x1.41", 2 ** 0.5, {}), ("lr x2", 2.0, {})]
DIAG = [("base", 1.0, {}), ("beta1=0", 1.0, {"_beta1": 0.0}), ("beta2d=0.999", 1.0, {"_beta2_diag": 0.999}),
        ("beta2d=0.9", 1.0, {"_beta2_diag": 0.9}), ("eps_rel 0.5", 1.0, {"_eps_rel": 0.5}),
        ("lr x1.41", 2 ** 0.5, {}), ("lr x2", 2.0, {})]
NAME = os.environ.get("ZM_METHOD", "ms_adam_one_v2")


def one(job):
    ds, label, mult, over, seed = job
    prob = c.core.load_problem(ds, lam="main")
    prob.b = 128
    m = c.load(NAME)
    rec = c.core.Recorder(prob, budget=100, stop_gap=1e-9)
    cfg = {"lr": SEL[ds] * mult}
    cfg.update(over)
    with np.errstate(all="ignore"):
        m.run(prob, cfg, seed, rec)
    rec.finish()
    out = []
    for tol in (1e-3, 1e-6, 1e-9):
        hit = [p for p in rec.points if p[2] <= tol]
        out.append(hit[0][0] + hit[0][3] if hit else np.inf)
    return job, out, rec.points[-1][2]


if __name__ == "__main__":
    dss = sys.argv[1].split(",")
    seeds = [int(s) for s in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0, 1, 2, 3]
    jobs = []
    for ds in dss:
        cfgs = DIAG if ds in ("mnist", "rcv1", "realsim") else MATRIX
        for label, mult, over in cfgs:
            for s in seeds:
                jobs.append((ds, label, mult, tuple(sorted(over.items())), s))
    res = {}
    with ProcessPoolExecutor(len(os.sched_getaffinity(0))) as ex:
        for job, out, last in ex.map(one, [(a, b_, c_, dict(d_), e) for a, b_, c_, d_, e in jobs]):
            res.setdefault(job[:2], []).append((job[4], out, last))
    for (ds, label), rows in res.items():
        A = np.array([r[1] for r in rows])
        med = np.median(A, axis=0)
        tail = np.median(A[:, 2] - A[:, 1])
        per = " ".join(f"s{r[0]}:{r[1][1]:.2f}/{r[1][2]:.2f}" for r in rows)
        print(f"TAIL {ds:<10} {label:<13} med 1e-3 {med[0]:.3g} 1e-6 {med[1]:.4g} 1e-9 {med[2]:.4g} tail {tail:.3g} | "
              f"{per} | last gaps {[f'{r[2]:.1e}' for r in rows]}", flush=True)
