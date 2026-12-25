"""Minibatch Adam on random permutations, step lr q^(passes). Loop, boxes and purpose: _adam_fair.py."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _adam_fair as engine  # noqa: E402

SPEC = engine.spec("adam_exp_rr", "exp", "rr", False)


def run(prob, cfg, seed, rec):
    return engine.run(prob, cfg, seed, rec, "exp", "rr", False)
