"""_bp_nim2.run (the engine of bp_nim_b1 and bp_nim_sgd, unchanged) with every option open to the configuration: b, init, gam, alpha."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bp_nim2  # noqa: E402
SPEC = {"name": "nim2_any", "hypers": {}, "fixed": {}, "default": lambda prob: {}, "needs_dense": True, "role": "published", "source": "see _bp_nim2.py"}


def run(prob, cfg, seed, rec):
    return _bp_nim2.run(prob, dict(cfg), seed, rec)
