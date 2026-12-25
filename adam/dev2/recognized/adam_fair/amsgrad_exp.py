"""AMSGrad, step lr q^(passes). Loop, boxes and purpose: _adam_fair.py."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _adam_fair as engine  # noqa: E402

SPEC = engine.spec("amsgrad_exp", "exp", "iid", True)


def run(prob, cfg, seed, rec):
    return engine.run(prob, cfg, seed, rec, "exp", "iid", True)
