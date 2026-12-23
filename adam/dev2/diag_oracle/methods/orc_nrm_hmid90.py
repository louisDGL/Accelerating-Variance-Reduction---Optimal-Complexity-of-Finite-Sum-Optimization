"""ORACLE diagnostic of agent diag_oracle (not a method of the benchmark): SAGA table estimator, normalized step,
preconditioned by the metric "hmid90" computed at the stored solution W_ref (uncharged), sampling uniform.
Engine: _orc.py."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _orc  # noqa: E402

SPEC = {
    "name": "orc_nrm_hmid90",
    "hypers": {"lr": {"center": lambda prob: 2.0 * float(_orc.load(prob.name, "hmid90", "__wnorm")) * prob.b / prob.n, "kind": "log"}, "q": {"center": 0.85, "kind": "log1m"}},
    "fixed": {"metric": "hmid90", "form": "normalized", "sampling": "uniform", "alpha": 0.5, "order": "iid"},
    "default": None,
    "source": "oracle diagnostic (diag_oracle, 23 Dec 2026): metric from W_ref, not charged; not a method",
    "needs_dense": True,
    "role": "arm",
}


def run(prob, cfg, seed, rec):
    return _orc.run_orc(prob, cfg, seed, rec, "hmid90", "normalized", "uniform", 0.5)
