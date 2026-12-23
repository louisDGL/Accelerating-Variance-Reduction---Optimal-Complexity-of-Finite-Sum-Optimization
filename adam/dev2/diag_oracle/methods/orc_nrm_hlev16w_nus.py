"""ORACLE diagnostic of agent diag_oracle (not a method of the benchmark): SAGA table estimator, normalized step,
preconditioned by the metric "hlev16w" computed at the stored solution W_ref (uncharged), sampling nus.
Engine: _orc.py."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _orc  # noqa: E402

SPEC = {
    "name": "orc_nrm_hlev16w_nus",
    "hypers": {"lr": {"center": lambda prob: 2.0 * float(_orc.load(prob.name, "hlev16w", "__wnorm")) * prob.b / prob.n, "kind": "log"}, "q": {"center": 0.85, "kind": "log1m"}},
    "fixed": {"metric": "hlev16w", "form": "normalized", "sampling": "nus", "alpha": 0.5, "order": "iid"},
    "default": None,
    "source": "oracle diagnostic (diag_oracle, 23 Dec 2026): metric from W_ref, not charged; not a method",
    "needs_dense": True,
    "role": "arm",
}


def run(prob, cfg, seed, rec):
    return _orc.run_orc(prob, cfg, seed, rec, "hlev16w", "normalized", "nus", 0.5)
