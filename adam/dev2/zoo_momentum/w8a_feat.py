"""Lineage zoo_momentum, round 2: (1) how many rows of w8a carry features 183 and 45 (the coordinates of the largest
step in the trace of seed 3) and the distribution of column counts; (2) ms_adam_one_v3 (lineage merge_strict, floor
(1+psi)/2 of the exact table diagonal) on w8a, design seeds 0 to 3, at the lr of ms_adam_one_v2: passes + matrix
passes to 1e-6 and 1e-9. Usage (cluster): python3 work/w8a_feat.py"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_zm2 as c  # noqa: E402


def run(seed):
    prob = c.core.load_problem("w8a")
    prob.b = 128
    m = c.load("ms_adam_one_v3")
    rec = c.core.Recorder(prob, budget=100, stop_gap=1e-9)
    with np.errstate(all="ignore"):
        m.run(prob, {"lr": 0.07711054127039704}, seed, rec)
    rec.finish()
    out = []
    for tol in (1e-6, 1e-9):
        hit = [p for p in rec.points if p[2] <= tol]
        out.append(round(hit[0][0] + hit[0][3], 2) if hit else None)
    return seed, out


if __name__ == "__main__":
    prob = c.core.load_problem("w8a")
    X = prob._X
    if hasattr(X, "tocsc"):
        cnt = np.diff(X.tocsc().indptr)
    else:
        cnt = (np.asarray(X) != 0).sum(axis=0)
    cnt = np.asarray(cnt).ravel()
    print("FEAT n", prob.n, "d", prob.d, "count of col 183:", int(cnt[183]), "col 45:", int(cnt[45]),
          "quantiles of column counts (0, 10, 50, 90, 100%):", np.percentile(cnt, [0, 10, 50, 90, 100]).tolist(), flush=True)
    with ProcessPoolExecutor(4) as ex:
        for seed, out in ex.map(run, [0, 1, 2, 3]):
            print(f"V3 w8a seed {seed}: 1e-6 / 1e-9 = {out}", flush=True)
