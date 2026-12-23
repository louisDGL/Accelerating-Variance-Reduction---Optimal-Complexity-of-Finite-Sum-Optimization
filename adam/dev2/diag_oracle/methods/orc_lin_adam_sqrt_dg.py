"""ORACLE diagnostic of agent diag_oracle (not a method of the benchmark): SAGA table estimator, linear step,
preconditioned by the DIAGONAL metric "adam_sqrt" computed at the stored solution W_ref (uncharged). Engine: _orc_dg.py."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _orc_dg  # noqa: E402

SPEC = {
    "name": "orc_lin_adam_sqrt_dg",
    "hypers": {"lr": {"center": 0.25, "kind": "log"}},
    "fixed": {"metric": "adam_sqrt", "form": "linear", "sampling": "uniform", "order": "iid"},
    "default": None,
    "source": "oracle diagnostic (diag_oracle, 23 Dec 2026): diagonal metric from W_ref, not charged; not a method",
    "needs_dense": False,
    "role": "arm",
}


def run(prob, cfg, seed, rec):
    return _orc_dg.run_diag(prob, cfg, seed, rec, "adam_sqrt", "linear")
