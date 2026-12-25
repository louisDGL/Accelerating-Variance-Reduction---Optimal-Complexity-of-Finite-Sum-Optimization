"""Selected at 1e-3 (target 1e-3 only). Minibatch Adam, step lr / (1 + passes / t0). Loop, boxes and purpose: _adam_fair.py."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _adam_fair as engine  # noqa: E402

SPEC = engine.spec("adam_inv_t3", "inv", "iid", False)
SPEC["targets"] = [1e-3]


def run(prob, cfg, seed, rec):
    return engine.run(prob, cfg, seed, rec, "inv", "iid", False)
