"""Lineage zoo_momentum, round 2: _zm_one.py with every ZM switch at its default against _ms_one_v2.py (lineage
merge_strict), with the FIXED of ms_adam_one_v2, the same seed and lr: the final iterates must be equal to the
last bit, and the charged gradients, matrix passes and recorded gaps equal. Matrix shape (mushrooms, shuttle) and
diagonal shape (rcv1, mnist). Then the plain-Adam switch: _zm_one.run_one with _zm_one.ADAM against adam.py.
Usage (cluster): python3 work/check_one.py"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_zm2 as c  # noqa: E402

CASES = [("mushrooms", 0.6168843301631763, 600), ("shuttle", 1.2337686603263527, 400),
         ("rcv1", 0.3668016172818685, 300), ("mnist", 0.3668016172818685, 300)]


def case(job):
    ds, lr, ups = job
    import _ms_one_v2, _zm_one  # noqa
    ms = c.load("ms_adam_one_v2")
    out = []
    for seed in (3, 11):
        prob = c.core.load_problem(ds)
        prob.b = 128
        a = c.one(prob, lambda p, cf, s, r: _ms_one_v2.run_one(p, cf, s, r, ms.FIXED), {"lr": lr}, seed, ups)
        prob = c.core.load_problem(ds)
        prob.b = 128
        b = c.one(prob, lambda p, cf, s, r: _zm_one.run_one(p, cf, s, r, ms.FIXED), {"lr": lr}, seed, ups)
        out.append(f"{ds} seed {seed} {ups} updates: max|dW| = {np.abs(a[0] - b[0]).max():.3e} (max|W| "
                   f"{np.abs(a[0]).max():.3e}); grads {a[2]} {b[2]}; matrix {a[3]:.6f} {b[3]:.6f}; max|dgap| "
                   f"{max(abs(x - y) for x, y in zip(a[1], b[1])):.3e}")
    return out


def plain():
    import _zm_one  # noqa
    ad = c.load("adam")
    prob = c.core.load_problem("mushrooms")
    prob.b = 128
    cfg = {"lr": 1e-3}
    a = c.one(prob, ad.run, cfg, 10, 190)
    prob = c.core.load_problem("mushrooms")
    prob.b = 128
    b = c.one(prob, lambda p, cf, s, r: _zm_one.run_one(p, cf, s, r, _zm_one.ADAM), cfg, 10, 190)
    return (f"plain Adam: _zm_one ADAM vs adam.py, mushrooms seed 10, lr 1e-3, 190 updates: max|dW| = "
            f"{np.abs(a[0] - b[0]).max():.3e} (max|W| {np.abs(a[0]).max():.3e}); grads {a[2]} {b[2]}; max|dgap| "
            f"{max(abs(x - y) for x, y in zip(a[1], b[1])):.3e}")


if __name__ == "__main__":
    with ProcessPoolExecutor(min(len(CASES) + 1, len(os.sched_getaffinity(0)))) as ex:
        futs = [ex.submit(case, j) for j in CASES]
        fp = ex.submit(plain)
        for f in futs:
            for line in f.result():
                print("CHECK", line, flush=True)
        print("CHECK", fp.result(), flush=True)
