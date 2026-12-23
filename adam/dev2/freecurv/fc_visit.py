"""fc_visit: the configuration of adam_visit (agent design_adam_sparse) run through the engine _fc_sec.py, WITHOUT
the acceleration wrapper: the control arm of fc_visit_aa (same box, same engine). Label: strict (it is adam_visit)."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _fc_sec  # noqa: E402

FIXED = {"est": "visit", "init": "zero", "order": "rr", "second": "fisher", "expo": 0.5, "beta1": 0.9, "beta2": 0.99,
         "bias": True, "vmax": False, "eps": 0.0, "eps_anchor": "running", "gauge": True, "sched": "geo",
         "rho_pow": 1.0, "accel": None}

SPEC = {
    "name": "fc_visit",
    "hypers": {"lr": {"center": 0.4, "kind": "log"}, "eps_rel": {"center": 1.0, "kind": "log"}},
    "fixed": FIXED,
    "default": lambda prob: {"lr": 0.4, "eps_rel": 1.0},
    "source": "adam_visit of paper/adam/notes/v2_design_adam_sparse.md through the engine _fc_sec.py",
    "needs_dense": False,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _fc_sec.run_fc(prob, cfg, seed, rec, SPEC["fixed"])
