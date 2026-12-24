"""Lineage zoo_momentum, round 2: zm_one3_xgd against its two parents, same seed and lr: against ms_adam_one_v3 on
matrix-shape datasets (w8a, shuttle) and against zm_one_xgd on diagonal-shape datasets (mnist, rcv1); final iterates,
charged gradients, matrix passes and recorded gaps must be equal. Usage (cluster): python3 work/check_one3.py"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_zm2 as c  # noqa: E402

CASES = [("w8a", 0.07711054127039704, 500, "ms_adam_one_v3"), ("shuttle", 1.2337686603263527, 400, "ms_adam_one_v3"),
         ("mnist", 0.4362030930661031, 300, "zm_one_xgd"), ("rcv1", 0.3668016172818685, 300, "zm_one_xgd")]


def case(job):
    ds, lr, ups, parent = job
    out = []
    for seed in (3, 12):
        res = []
        for name in (parent, "zm_one3_xgd"):
            prob = c.core.load_problem(ds)
            prob.b = 128
            mod = c.load(name)
            res.append(c.one(prob, mod.run, {"lr": lr}, seed, ups))
        a, b = res
        out.append(f"{ds} seed {seed} {ups} updates, zm_one3_xgd vs {parent}: max|dW| = {np.abs(a[0] - b[0]).max():.3e} "
                   f"(max|W| {np.abs(a[0]).max():.3e}); grads {a[2]} {b[2]}; matrix {a[3]:.6f} {b[3]:.6f}; max|dgap| "
                   f"{max(abs(x - y) for x, y in zip(a[1], b[1])):.3e}")
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(len(CASES)) as ex:
        for lines in ex.map(case, CASES):
            for line in lines:
                print("CHECK3", line, flush=True)
