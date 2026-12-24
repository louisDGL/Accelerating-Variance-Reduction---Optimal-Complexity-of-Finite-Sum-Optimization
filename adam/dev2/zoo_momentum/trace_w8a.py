"""Lineage zoo_momentum, round 2: trace of one w8a run of the leader (zm_one_dev = ms_adam_one_v2) at its selected
lr, design seed 3 (the seed with an excursion in work/diag_tail.py) and seed 0 (no excursion). The engine prints a
line every MS_DEBUG updates (nu, eta, |g|, step length, refreshes); this script prints the recorded checkpoints
(passes, gap, matrix passes) and the refresh passes. Usage (cluster): MS_DEBUG=97 python3 work/trace_w8a.py <seed>"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_zm2 as c  # noqa: E402

seed = int(sys.argv[1])
prob = c.core.load_problem("w8a")
prob.b = 128
m = c.load("zm_one_dev")
rec = c.core.Recorder(prob, budget=100, stop_gap=1e-9)
with np.errstate(all="ignore"):
    m.run(prob, {"lr": 0.07711054127039704}, seed, rec)
rec.finish()
for p in rec.points:
    print(f"POINT passes {p[0]:.2f} gap {p[2]:.3e} matrix {p[3]:.3f} updates {p[4]}", flush=True)
