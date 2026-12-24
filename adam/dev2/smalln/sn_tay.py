"""Prototype file of the lineage smalln (see _sn_tay.py)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _sn_tay
FIXED = {}
SPEC = {"name": "sn_tay", "hypers": {"lr": {"center": 0.5, "kind": "log"}}, "fixed": FIXED, "default": lambda prob: {"lr": 1.0},
        "source": "study", "needs_dense": True, "role": "candidate"}
def run(prob, cfg, seed, rec):
    return _sn_tay.run_tay(prob, cfg, seed, rec, FIXED)
