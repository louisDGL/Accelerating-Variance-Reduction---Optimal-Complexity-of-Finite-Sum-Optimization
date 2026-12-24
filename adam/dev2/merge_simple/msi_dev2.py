"""Development method file of the lineage merge_simple: the engine _msi_two.py (blocks shape added) with its DEFAULTS; every ablation is a
cfg key starting with "_". Not a submission."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _msi_two  # noqa: E402

FIXED = {}
SPEC = {
    "name": "msi_dev2",
    "hypers": {"lr": {"center": 0.2, "kind": "log"}},
    "fixed": FIXED,
    "default": lambda prob: {"lr": 0.2},
    "source": "development file of the lineage merge_simple (second round of the Adam study)",
    "needs_dense": False,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _msi_two.run_msi(prob, cfg, seed, rec, FIXED)
