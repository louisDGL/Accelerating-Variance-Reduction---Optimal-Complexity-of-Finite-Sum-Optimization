"""Ladder rung 4 (development, second round): tas_rr0.py with ONE change: the correction of the table estimator is
weighted by the share of the rows not yet visited in the running permutation (est 'visit' of the engine _tas.py).
Box and default of table_adam.py."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _tas  # noqa: E402

SPEC = {
    "name": "tas_v",
    "hypers": {"lr": {"center": 0.016, "kind": "log"}, "q": {"center": 0.85, "kind": "log1m"}},   # the box of table_adam
    "fixed": dict(_tas.TABLE_ADAM, order="rr", init="zero", est="visit"),
    "default": lambda prob: {"lr": 0.016, "q": 0.75},                                              # as table_adam
    "source": "ablation ladder of the second round (paper/adam/notes/v2_design_adam_sparse.md), engine _tas.py",
    "needs_dense": False,
    "role": "arm",
}


def run(prob, cfg, seed, rec):
    return _tas.run_tas(prob, cfg, seed, rec, SPEC["fixed"])
