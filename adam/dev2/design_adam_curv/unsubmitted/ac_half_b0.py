"""ac_half_b0 (second round, lineage design_adam_curv; ABLATION ARM, label broad): the method ac_half with beta1 = 0,
that is WITHOUT the first-moment accumulator (the step uses the table estimator g_t itself). Everything else is
ac_half (see its file): the second moment fed by curvature in the full, Kronecker or diagonal shape, the exponent
1/2, the same constants, the same box and default rule. What it keeps of Adam: the second-moment recurrence and the
exponent 1/2; what it does not: the first moment (so it is outside A5.1). Its only purpose is to measure what
Adam's first moment carries in ac_half.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _ac_curv2  # noqa: E402

FIXED = {"estimator": "lazy", "order": "strat", "second": "curv", "shape": "auto", "exponent": 0.5,
         "beta1": 0.0, "beta2": 0.5, "bias": True, "eps": 0.0, "damp": 0.0, "damp_kind": "sigma", "damp_rel": False,
         "rows": 1024, "rows_mult": 8.0, "rows0_mult": 4.0, "refresh_first": 8, "refresh_growth": 2.0,
         "refresh_cap": 0.5, "full_max": 512, "schedule": "const", "burn": 32, "burn_div": 4, "burn_lr": 1.0,
         "burn_mult": 3.0, "clip": 1.0, "clip_q": 1.0, "clip_norm": "sigma", "curv_rows": "fresh", "rrw": True,
         "gauge": True, "law_floor": 0.1, "law_lip": 1.0, "law_metric": "euclid", "diag_floor": 0.5,
         "imp_share": 0.5, "imp_min": 0.5,
         "pairs": 2, "big_shape": "kron", "rows_dim": "matrix", "lazy_tol": 0.0, "blk_mult": 2.0,
         "auto_diag": True, "diag_p": 0.5, "diag_clock": "refresh", "diag_beta2": None, "diag_imp": True,
         "diag_damp": 0.0}


def _diagonal(prob):
    """The shape rule of the engine, read for the default: diagonal when the data are sparse or d > full_max."""
    return bool(prob.sparse or prob.d > FIXED["full_max"])


def _default(prob):
    """lr = 0.085 in the matrix shapes, 0.25 in the diagonal shape (inside the range of lr that reach 1e-6 on both
    tuning seeds on every dataset tried with that shape: tuning-seed grids of ratio 2)."""
    return {"lr": 0.25 if _diagonal(prob) else 0.085}


SPEC = {
    "name": "ac_half_b0",
    "hypers": {"lr": {"center": 0.1, "kind": "log"}},
    "fixed": FIXED,
    "default": _default,
    "source": "second-round development method of the study (protocol, Amendments 4 to 6), successor of "
              "adam_curv_psi (lineage design_adam_curv) with the edge form of the lineage cheapcurv; Adam: Kingma "
              "and Ba, arXiv:1412.6980v9, Algorithm 1, page 2",
    "needs_dense": False,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _ac_curv2.run_curv(prob, cfg, seed, rec, FIXED)
