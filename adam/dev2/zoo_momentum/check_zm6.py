"""_zm_m3x with xg = 0 against _mf_engine3 (mf_merge3's FIXED), mushrooms and shuttle, seed 3, 600 updates (same iterates expected)."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import check_zm2 as c  # noqa: E402
import _mf_engine3, _zm_m3x  # noqa: E402,E401

mf = c.load("mf_merge3")
for ds, lr in (("mushrooms", 0.6169), ("shuttle", 1.2338)):
    prob = c.core.load_problem(ds)
    prob.b = 128
    a = c.one(prob, lambda p, cf, s, r: _mf_engine3.run_mf(p, cf, s, r, mf.FIXED), {"lr": lr}, 3, 600)
    b = c.one(prob, lambda p, cf, s, r: _zm_m3x.run_mf(p, cf, s, r, mf.FIXED), {"lr": lr}, 3, 600)
    print(f"(7) {ds}: _zm_m3x(xg 0) vs _mf_engine3: max|dW| = {np.abs(a[0] - b[0]).max():.3e}; grads {a[2]} {b[2]}; "
          f"matrix {a[3]} {b[3]}; max|dgap| {max(abs(x - y) for x, y in zip(a[1], b[1])):.3e}", flush=True)
