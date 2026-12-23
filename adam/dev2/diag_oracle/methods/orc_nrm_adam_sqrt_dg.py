"""ORACLE diagnostic of agent diag_oracle (not a method of the benchmark): SAGA table estimator, normalized step,
preconditioned by the DIAGONAL metric "adam_sqrt" computed at the stored solution W_ref (uncharged). Engine: _orc_dg.py."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _orc_dg  # noqa: E402

SPEC = {
    "name": "orc_nrm_adam_sqrt_dg",
    "hypers": {"lr": {"center": lambda prob: 2.0 * float(_orc_dg.load_diag(prob.name, "adam_sqrt", "__wnorm")) * prob.b / prob.n, "kind": "log"}, "q": {"center": 0.85, "kind": "log1m"}},
    "fixed": {"metric": "adam_sqrt", "form": "normalized", "sampling": "uniform", "order": "iid"},
    "default": None,
    "source": "oracle diagnostic (diag_oracle, 23 Dec 2026): diagonal metric from W_ref, not charged; not a method",
    "needs_dense": False,
    "role": "arm",
}


def run(prob, cfg, seed, rec):
    return _orc_dg.run_diag(prob, cfg, seed, rec, "adam_sqrt", "normalized")
