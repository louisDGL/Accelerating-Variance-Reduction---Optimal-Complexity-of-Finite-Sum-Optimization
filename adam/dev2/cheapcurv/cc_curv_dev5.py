"""cc_curv_dev5 (lineage cheapcurv, development file, not a submission): adam_curv_psi of the lineage design_adam_curv
on the engine _cc_curv_v5.py, with pairs = 2, big_shape "blocks", damp_kind "trace"; cfg keys starting with "_" override
the switches (ablations)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _cc_curv_v5 as _cc_curv  # noqa: E402

FIXED = {"estimator": "lazy", "order": "strat", "second": "curv", "shape": "auto", "exponent": "psi",
         "beta1": 0.9, "beta2": 0.5, "bias": True, "eps": 0.0, "damp": 0.0, "damp_kind": "trace", "damp_rel": False,
         "rows": 1024, "rows_mult": 8.0, "rows0_mult": 4.0, "refresh_first": 8, "refresh_growth": 2.0,
         "refresh_cap": 0.5, "full_max": 512, "schedule": "const", "burn": 32, "burn_div": 4, "burn_lr": 1.0,
         "burn_mult": 3.0, "clip": 1.0, "clip_q": 1.0, "clip_norm": "sigma", "curv_rows": "fresh", "rrw": True,
         "gauge": True, "law_floor": 0.1, "law_lip": 1.0, "law_metric": "euclid", "diag_floor": 0.5,
         "imp_share": 0.5, "pairs": 2, "big_shape": "blocks", "rows_dim": "matrix", "lazy_tol": 0.0, "blk_mult": 2.0, "rm_t0": 0.0, "rm_lr1": 1.0, "snr": 0.9}


def _default(prob):
    r2 = prob.feature_stats()[0]
    m1, m2 = float(r2.mean()), float((r2 * r2).mean())
    psi = 1.0 - m1 * m1 / m2 if m2 > 0 else 0.0
    return {"lr": 0.03 * 2.0 ** psi}


SPEC = {
    "name": "cc_curv_dev5",
    "hypers": {"lr": {"center": 0.1, "kind": "log"}},
    "fixed": FIXED,
    "default": _default,
    "source": "development file of the lineage cheapcurv (protocol, Amendments 4 to 6)",
    "needs_dense": True,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _cc_curv.run_curv(prob, cfg, seed, rec, FIXED)
