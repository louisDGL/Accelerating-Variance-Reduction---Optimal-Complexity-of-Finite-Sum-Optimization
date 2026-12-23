"""Experimental front of the engine _tad.py (agent design_adam_diag): every switch is overridable by a cfg key starting
with "_". Not a candidate: a scratch file for local runs (run.py one / work/q.py)."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _tad_dev as _tad  # noqa: E402

SPEC = {
    "name": "tad_y",
    "hypers": {"lr": {"center": 1e-3, "kind": "log"}},
    "fixed": dict(_tad.DEFAULTS),
    "default": None,
    "source": "scratch",
    "needs_dense": False,
    "role": "arm",
}


def run(prob, cfg, seed, rec):
    return _tad.run_tad(prob, cfg, seed, rec, SPEC["fixed"])
