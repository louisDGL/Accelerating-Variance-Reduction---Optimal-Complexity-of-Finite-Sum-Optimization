"""adam_curv_q (second round, development VARIANT, not the proposed method): adam_curv with the exponent 3/4 in the
step, W_{t+1} = W_t - c_t lr (V_hat_k + lam I)^(-3/4) m_hat_t, between Adam (1/2) and the Newton-type step (1).
Everything else as adam_curv.py (same engine _curv.py, same constants); centre of the box and default 0.125 (the
geometric mean of those of the exponents 1 and 1/2).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _curv  # noqa: E402

FIXED = {"estimator": "lazy", "order": "strat", "second": "curv", "shape": "auto", "exponent": 0.75,
         "beta1": 0.9, "beta2": 0.5, "bias": True, "eps": 0.0, "damp": 0.0, "damp_kind": "sigma", "damp_rel": False,
         "rows": 1024, "rows_mult": 8.0, "rows0_mult": 4.0, "refresh_first": 8, "refresh_growth": 2.0,
         "refresh_cap": 0.5, "full_max": 512, "schedule": "const", "burn": 32, "burn_div": 4, "burn_lr": 1.0,
         "burn_mult": 3.0, "clip": 1.0, "clip_q": 1.0, "clip_norm": "sigma", "curv_rows": "fresh", "rrw": True,
         "gauge": True, "law_floor": 0.1, "law_lip": 1.0, "law_metric": "euclid", "diag_floor": 0.5,
         "imp_share": 0.5}

SPEC = {
    "name": "adam_curv_q",
    "hypers": {"lr": {"center": 0.125, "kind": "log"}},
    "fixed": FIXED,
    "default": lambda prob: {"lr": 0.125},
    "source": "second-round development method of the study (protocol, Amendments 4 and 5); Adam: Kingma and Ba, "
              "arXiv:1412.6980v9, Algorithm 1, page 2",
    "needs_dense": True,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _curv.run_curv(prob, cfg, seed, rec, FIXED)
