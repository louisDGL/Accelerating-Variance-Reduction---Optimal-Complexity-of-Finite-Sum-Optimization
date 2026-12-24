"""The engine _ac_curv2 with the switches of cc_curv_edge (lineage cheapcurv) against _cc_curv: same iterates.
Usage: python3 work/check_same.py dataset lr passes"""
import os, sys
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(here, "..", "adam", "bench")))
sys.path.insert(0, os.path.join(sys.path[0], "methods"))
import core, _cc_curv, _ac_curv2
CC = {"estimator": "lazy", "order": "strat", "second": "curv", "shape": "auto", "exponent": "psi",
      "beta1": 0.9, "beta2": 0.5, "bias": True, "eps": 0.0, "damp": 0.0, "damp_kind": "sigma", "damp_rel": False,
      "rows": 1024, "rows_mult": 8.0, "rows0_mult": 4.0, "refresh_first": 8, "refresh_growth": 2.0,
      "refresh_cap": 0.5, "full_max": 512, "schedule": "const", "burn": 32, "burn_div": 4, "burn_lr": 1.0,
      "burn_mult": 3.0, "clip": 1.0, "clip_q": 1.0, "clip_norm": "sigma", "curv_rows": "fresh", "rrw": True,
      "gauge": True, "law_floor": 0.1, "law_lip": 1.0, "law_metric": "euclid", "diag_floor": 0.5,
      "imp_share": 0.5, "pairs": 2, "big_shape": "kron", "rows_dim": "matrix", "lazy_tol": 0.0, "blk_mult": 2.0}
ds, lr, budget = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
prob = core.load_problem(ds)
for seed in (0, 1):
    rec = core.Recorder(prob, budget=budget, stop_gap=0.0)
    W1 = _cc_curv.run_curv(prob, {"lr": lr}, seed, rec, CC).copy(); rec.finish(); g1 = [p[2] for p in rec.points]; u1 = rec.updates
    rec = core.Recorder(prob, budget=budget, stop_gap=0.0)
    W2 = _ac_curv2.run_curv(prob, {"lr": lr}, seed, rec, CC).copy(); rec.finish(); g2 = [p[2] for p in rec.points]; u2 = rec.updates
    print(f"{ds}, lr {lr}, seed {seed}: {u1} and {u2} updates; largest entrywise difference of the final iterates "
          f"{float(np.abs(W1 - W2).max()):.3e} (largest entry {float(np.abs(W1).max()):.3g}); largest difference of "
          f"the recorded gaps {max(abs(a - b) for a, b in zip(g1, g2)):.3e}; final gap {g1[-1]:.4g}")
