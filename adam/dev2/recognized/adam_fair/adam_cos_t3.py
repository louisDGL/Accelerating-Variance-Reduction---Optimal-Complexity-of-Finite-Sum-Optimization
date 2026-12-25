"""Selected at 1e-3 (target 1e-3 only). Minibatch Adam, cosine step to zero at T passes. Loop, boxes and purpose: _adam_fair.py."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _adam_fair as engine  # noqa: E402

SPEC = engine.spec("adam_cos_t3", "cos", "iid", False)
SPEC["targets"] = [1e-3]


def run(prob, cfg, seed, rec):
    return engine.run(prob, cfg, seed, rec, "cos", "iid", False)
