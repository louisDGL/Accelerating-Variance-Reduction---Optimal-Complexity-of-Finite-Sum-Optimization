"""Scratch front of the engine _ad_u.py (lineage design_adam_diag, second agent): every switch is overridable by a cfg
key starting with "_". Not a candidate: for quick runs only."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _ad_u  # noqa: E402

SPEC = {
    "name": "ad_x",
    "hypers": {"lr": {"center": 0.016, "kind": "log"}},
    "fixed": dict(_ad_u.TABLE_ADAM, **{"est": "lazy", "order": "strat", "law": "gradnorm", "theta": 0.45,
                                       "schedule": "gate", "low": "lin"}),
    "default": None,
    "source": "scratch",
    "needs_dense": False,
    "role": "arm",
}


def run(prob, cfg, seed, rec):
    return _ad_u.run_u(prob, cfg, seed, rec, SPEC["fixed"])
