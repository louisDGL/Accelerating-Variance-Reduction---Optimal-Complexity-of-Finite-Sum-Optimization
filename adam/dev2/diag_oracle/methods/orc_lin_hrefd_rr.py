"""ORACLE diagnostic of agent diag_oracle (not a method of the benchmark): SAGA table estimator, linear step,
preconditioned by the DAMPED exact Hessian at the stored solution, (H_ref + rho e_max I)^-1 (uncharged), rho tuned, batches by random reshuffling (one permutation per pass).
Engine: _orc_damp.py."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _orc_damp  # noqa: E402

SPEC = {
    "name": "orc_lin_hrefd_rr",
    "hypers": {"lr": {"center": 0.25, "kind": "log"}, "rho": {"center": 0.01, "kind": "log", "ratio": 10}},
    "fixed": {"metric": "(H_ref + rho e_max I)^-1", "form": "linear", "sampling": "uniform", "order": "rr"},
    "default": None,
    "source": "oracle diagnostic (diag_oracle, 23 Dec 2026): damped metric from W_ref, not charged; not a method",
    "needs_dense": True,
    "role": "arm",
}


def run(prob, cfg, seed, rec):
    return _orc_damp.run_damp(prob, cfg, seed, rec, order="rr")
