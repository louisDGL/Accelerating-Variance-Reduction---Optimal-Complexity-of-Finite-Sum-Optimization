"""Development method of the second round (agent design_adam_diag): diagonal Adam fed by a SAGA table, engine _tad.py.
Switches of this file: see SPEC["fixed"]; every other switch has the value of table_adam.py (beta1 = beta2 = 0.7,
eps = 0, bias corrections, geometric cooldown lr q^(t b/n), gauge projection). Tuned: lr and q, the box of table_adam.py
(lr centred on 0.016, q on 0.85). Development result only (protocol, Amendment 4)."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _tad  # noqa: E402

SPEC = {
    "name": "tad_gt",
    "hypers": {"lr": {"center": 0.016, "kind": "log"}, "q": {"center": 0.85, "kind": "log1m"}},
    "fixed": dict(_tad.TABLE_ADAM, **{"est": "lazy", "order": "strat", "law": "gradnorm", "schedule": "gate", "theta": 0.45}),
    "default": lambda prob: {"lr": 0.016, "q": 0.75},
    "source": "second-round design of the study (paper/adam/notes/v2_design_adam_diag.md); Adam: Kingma and Ba, "
              "arXiv:1412.6980v9, Algorithm 1 (read by the author of adam.py)",
    "needs_dense": False,
    "role": "arm",
}


def run(prob, cfg, seed, rec):
    return _tad.run_tad(prob, cfg, seed, rec, SPEC["fixed"])
