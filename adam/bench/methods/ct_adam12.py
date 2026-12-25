"""CT-Adam, version 12 (third design round): one setting for every problem, all reads counted. See _ct_adam12.py."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _ct_adam12 as engine  # noqa: E402

LAST = {}
SPEC = {"name": "ct_adam12", "hypers": {"kappa": {"center": 1.0, "kind": "log"}}, "fixed": {}, "default": lambda prob: {"kappa": 1.0},
        "source": "this study", "needs_dense": False, "role": "candidate"}


def run(prob, cfg, seed, rec):
    table = engine.shape(prob)(prob, seed, rec, cfg)
    W = engine.adam(prob, rec, table)
    LAST.clear()
    LAST.update(table.report())
    return W
