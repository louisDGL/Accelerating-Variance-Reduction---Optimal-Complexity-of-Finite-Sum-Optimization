"""sd_zero (second round, lineage sparse_dual, label strict): sd_rho WITHOUT a tuned hyperparameter. Engine: _sd_gate2.py.

The method is sd_rho.py (read its docstring and that of sd_gate_all.py) with c fixed: c = 0.3 in the matrix shape, 1.5 in
the diagonal shape. c = lr pbar_0 mean|x|^2 / b is the influence of a row of mean squared norm on its own logits through
the first step of a pass; the step lr = c b / (pbar_0 mean|x|^2) is computed once, from quantities already at hand.

Why it is submitted next to sd_rho: over the wide range of c in which the implicit method usually works, the selection of
c on two seeds prefers large values that diverge on other seeds (sensorless: selected 1.85, 4 of 10 reporting seeds
reach; at 0.3, 10 of 10). The two constants were chosen on the stage A datasets (grids of c on seeds 0 to 3): ADJUSTED ON
THESE DATASETS; "no tuned hyperparameter" means that nothing is fitted per dataset. Development results only."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _sd_gate2  # noqa: E402

DMAX_MULT = 4.0
FIXED = {"estimator": "lazy", "order": "strat", "second": "curv", "shape": "rule", "dmax_mult": DMAX_MULT,
         "exponent": "psi", "beta1": 0.9, "beta2": 0.5, "bias": True, "eps": 0.0, "damp": 0.0, "damp_kind": "sigma",
         "damp_rel": False, "rows": 1024, "rows_mult": 8.0, "rows0_mult": 4.0, "refresh_first": 8,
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
         "own": 1.0, "unit": "rho"}
DIAG = {"estimator": "visit", "second": "curv", "own": 1.0, "expo": 0.5, "beta1": 0.9, "beta2": 0.5, "bias": True,
        "eps": 0.0, "schedule": "const", "gauge": True}


def _matrix_shape(prob):
    return (not prob.sparse) and prob.d <= DMAX_MULT * prob.b


def _c(prob):
    return 0.3 if _matrix_shape(prob) else 1.5


SPEC = {
    "name": "sd_zero",
    "hypers": {},
    "fixed": dict(FIXED, diag=DIAG),
    "default": lambda prob: {},
    "source": "lineage sparse_dual (paper/adam/notes/v3_sparse_dual.md) on acc_ms_gate (lineage accel) and "
              "ms_adam_one_v2 (merge_strict); implicit own-row step: the one-dimensional problem of dual coordinate "
              "methods as implemented in _bp_mbsdca.py; Adam: Kingma and Ba, arXiv:1412.6980v9, Algorithm 1, page 2",
    "needs_dense": False,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    cfg = dict({"c": _c(prob)}, **cfg)
    if _matrix_shape(prob):
        return _sd_gate2.run_one(prob, cfg, seed, rec, FIXED)
    c = {k: v for k, v in cfg.items() if k != "c"}
    return _sd_gate2.run_diag(prob, dict(c, lr=_sd_gate2.step_rule(prob, float(cfg["c"]))), seed, rec, DIAG)
