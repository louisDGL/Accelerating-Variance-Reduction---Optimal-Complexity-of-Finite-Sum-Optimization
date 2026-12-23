"""ORACLE diagnostic of agent diag_oracle (not a method of the benchmark): SAGA table estimator, linear step,
preconditioned by the exact Hessian at the CURRENT iterate, refreshed at 1, 2, 3 passes and then every factor 1.5
(uncharged). Engine: _orc_path.py."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _orc  # noqa: E402
import _orc_path  # noqa: E402

SPEC = {
    "name": "orc_lin_hpath",
    "hypers": {"lr": {"center": 0.25, "kind": "log"}},
    "fixed": {"metric": "exact Hessian at the current iterate, refreshed at 1, 2, 3 passes then x1.5", "form": "linear", "sampling": "uniform", "order": "iid"},
    "default": None,
    "source": "oracle diagnostic (diag_oracle, 23 Dec 2026): exact Hessian along the path, not charged; not a method",
    "needs_dense": True,
    "role": "arm",
}


def run(prob, cfg, seed, rec):
    return _orc_path.run_path(prob, cfg, seed, rec, "linear")
