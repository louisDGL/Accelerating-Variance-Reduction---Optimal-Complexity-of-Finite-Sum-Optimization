"""sd_lean: Adam with a table (gradient minus old table entry plus table mean), a second moment fed by curvature, and
the implicit own-row residual; one dimensionless hyperparameter c in both shapes. STRICT form of Adam's three recurrences.

Same algorithm as sd_rho.py (read its description first) with two changes, both in the matrix shape:
  step    lr_t = c b / tr(V_t P_t), recomputed at every factorization, instead of a constant lr. tr(V_t P_t) is the
          effective number of directions of the preconditioned curvature: b rows are asked to carry c of them.
          Default c = 0.06 (adjusted on seeds 0 to 7 of the ten dense stage A datasets).
  rows    a curvature feed draws max(2 b, 4 (1 + psi) D) rows, twice that at update 0, D the side of the matrix estimated,
          psi = 1 - (mean |x|^2)^2 / mean |x|^4 the dispersion of the squared row norms (0 for equal norms), instead
          of max(1024, 8 D) and four times that at update 0. The constant 4 is adjusted on the same datasets. The rows
          are charged as before (gradients in passes, Gram products in matrix passes).
Diagonal shape (sparse data, or d > 4 b): unchanged from sd_rho, c = 1.5, lr = c b / (pbar_0 mean |x|^2) constant.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _sd_gate3  # noqa: E402

DMAX_MULT = 4.0
FIXED = {"estimator": "lazy", "order": "strat", "second": "curv", "shape": "rule", "dmax_mult": DMAX_MULT,
         "exponent": "psi", "beta1": 0.9, "beta2": 0.5, "bias": True, "eps": 0.0, "damp": 0.0, "damp_kind": "sigma",
         "damp_rel": False, "rows": 1024, "rows_mult": 8.0, "rows0_mult": 2.0, "refresh_first": 8,
         "refresh_growth": 2.0, "refresh_cap": 0.5, "full_max": 512, "schedule": "const", "burn": 32, "burn_div": 4,
         "burn_lr": 1.0, "burn_mult": 3.0, "clip": 1.0, "clip_q": 1.0, "clip_norm": "sigma", "curv_rows": "fresh",
         "rrw": True, "gauge": True, "law_floor": 0.1, "law_lip": 1.0, "law_metric": "euclid", "diag_floor": 0.5,
         "imp_share": 0.5,
         # the curvature feed of the lineage cheapcurv (the switches of cc_curv_edge)
         "pairs": 2, "big_shape": "kron", "rows_dim": "matrix", "lazy_tol": 0.0, "blk_mult": 2.0,
         # the diagonal shape
         "diag_src": "table", "second_diag": "fisher", "exponent_diag": 0.5, "beta2_diag": 0.99, "eps_rel": 1.0,
         "imp_share_diag": 0.0,
         # the gate of the lineage accel (matrix shape only)
         "gate": True,
         # the implicit own-row residual in the matrix shape (0: off)
         "own": 1.0, "unit": "trace", "rows_rule": "psi"}
DIAG = {"estimator": "visit", "second": "curv", "own": 1.0, "expo": 0.5, "beta1": 0.9, "beta2": 0.5, "bias": True,
        "eps": 0.0, "schedule": "const", "gauge": True}


def _matrix_shape(prob):
    return (not prob.sparse) and prob.d <= DMAX_MULT * prob.b


def _center(prob):
    return 0.06 if _matrix_shape(prob) else 1.5


SPEC = {
    "name": "sd_lean",
    "hypers": {"c": {"center": _center, "kind": "log"}},
    "fixed": dict(FIXED, diag=DIAG),
    "default": lambda prob: {"c": _center(prob)},
    "source": "lineage sparse_dual (paper/adam/notes/v3_sparse_dual.md) on acc_ms_gate (lineage accel) and "
              "ms_adam_one_v2 (merge_strict); implicit own-row step: the one-dimensional problem of dual coordinate "
              "methods as implemented in _bp_mbsdca.py; Adam: Kingma and Ba, arXiv:1412.6980v9, Algorithm 1, page 2",
    "needs_dense": False,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    if _matrix_shape(prob):
        return _sd_gate3.run_one(prob, cfg, seed, rec, FIXED)
    c = {k: v for k, v in cfg.items() if k != "c"}
    return _sd_gate3.run_diag(prob, dict(c, lr=_sd_gate3.step_rule(prob, float(cfg["c"]))), seed, rec, DIAG)
