"""Row-norm statistics of the stage A datasets (prob.feature_stats: no gradient charge): psi = 1 - (mean r)^2/mean r^2
(r = |x_i|^2), b_imp = round(128 * 0.5 * psi), max r / mean r, share of sum r held by the top 1 % of rows."""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench"))
import core  # noqa: E402

for ds in ["mushrooms", "phishing", "codrna", "shuttle", "ijcnn1", "protein", "w8a", "seismic", "connect4",
           "sensorless", "rcv1", "realsim", "mnist"]:
    prob = core.load_problem(ds)
    r = prob.feature_stats()[0]
    m1, m2 = float(r.mean()), float((r * r).mean())
    psi = 1 - m1 * m1 / m2
    top = np.sort(r)[::-1][:max(1, len(r) // 100)].sum() / r.sum()
    print(f"{ds:<11} n {prob.n:>6} d {prob.d:>6} K {prob.K:>2}  psi {psi:.3f}  b_imp {int(round(128 * 0.5 * psi)):>3}  "
          f"max/mean {r.max() / m1:8.2f}  top1% share {top:.3f}  cv {np.sqrt(max(m2 - m1 * m1, 0)) / m1:.3f}", flush=True)
