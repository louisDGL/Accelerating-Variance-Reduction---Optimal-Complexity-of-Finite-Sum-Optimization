"""Rung of the ablation ladder of the second-round design "diagonal Adam fed by a table" (agent design_adam_diag;
engine _tad.py): rung 1 with the step lr/(1 + t/t_0) replaced by the geometric cooldown lr q^(t b/n). Tuned: lr (the box of adam.py) and q (centred on 0.85).
Development result only (protocol, Amendment 4); not a candidate."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _tad  # noqa: E402

SPEC = {
    "name": "tadL2",
    "hypers": {"lr": {"center": 1e-3, "kind": "log"}, "q": {"center": 0.85, "kind": "log1m"}},
    "fixed": dict(_tad.ADAM, est="saga", schedule="geo"),
    "default": lambda prob: {"lr": 1e-3, "q": 0.75},
    "source": "ablation rung (paper/adam/notes/v2_design_adam_diag.md); Adam: Kingma and Ba, arXiv:1412.6980v9, "
              "Algorithm 1 (read by the author of adam.py)",
    "needs_dense": False,
    "role": "arm",
}


def run(prob, cfg, seed, rec):
    return _tad.run_tad(prob, cfg, seed, rec, SPEC["fixed"])
