"""Minibatch Adam on random permutations, cosine step to zero at T passes. Loop, boxes and purpose: _adam_fair.py."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _adam_fair as engine  # noqa: E402

SPEC = engine.spec("adam_cos_rr", "cos", "rr", False)


def run(prob, cfg, seed, rec):
    return engine.run(prob, cfg, seed, rec, "cos", "rr", False)
