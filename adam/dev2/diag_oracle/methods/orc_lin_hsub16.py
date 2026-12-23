"""ORACLE diagnostic of agent diag_oracle (not a method of the benchmark): SAGA table estimator, linear step,
preconditioned by the metric "hsub16" computed at the stored solution W_ref (uncharged), sampling uniform.
Engine: _orc.py."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _orc  # noqa: E402

SPEC = {
    "name": "orc_lin_hsub16",
    "hypers": {"lr": {"center": 0.25, "kind": "log"}},
    "fixed": {"metric": "hsub16", "form": "linear", "sampling": "uniform", "alpha": 0.5, "order": "iid"},
    "default": None,
    "source": "oracle diagnostic (diag_oracle, 23 Dec 2026): metric from W_ref, not charged; not a method",
    "needs_dense": True,
    "role": "arm",
}


def run(prob, cfg, seed, rec):
    return _orc.run_orc(prob, cfg, seed, rec, "hsub16", "linear", "uniform", 0.5)
