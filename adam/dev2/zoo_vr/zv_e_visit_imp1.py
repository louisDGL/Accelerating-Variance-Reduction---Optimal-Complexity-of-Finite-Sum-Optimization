"""(imp_share = 1.0: b_imp = round(b psi)) zv_e_visit_imp1: Adam with the step and the table second moment of adam_visit (lineage design_adam_sparse) fed by the
estimator "visit_imp" of the engine _zv_est.py (lineage zoo_vr; development file of the estimator comparison, protocol
Amendment 6, A6.2 b). The engine's docstring defines the estimator and what it charges. Everything else is held fixed
across the zv_e_* files: beta1 = 0.9, beta2 = 0.99, exponent 1/2, bias corrections, relative epsilon, gauge
projection, constant step; same box as adam_visit, centred on (lr, eps_rel) = (0.4, 1) (adjusted on these datasets
by design_adam_sparse). Every figure obtained with it on the stage A datasets is a development result."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _zv_est  # noqa: E402

FIXED = dict(_zv_est.BASE, est="visit_imp", imp_share=1.0)

SPEC = {
    "name": "zv_e_visit_imp1",
    "hypers": {"lr": {"center": 0.4, "kind": "log"}, "eps_rel": {"center": 1.0, "kind": "log"}},
    "fixed": FIXED,
    "default": lambda prob: {"lr": 0.4, "eps_rel": 1.0},
    "source": "development file of the lineage zoo_vr (paper/adam/notes/v2_zoo_vr.md); step and second moment of "
              "adam_visit (paper/adam/notes/v2_design_adam_sparse.md); Adam: Kingma and Ba, arXiv:1412.6980v9, "
              "Algorithm 1, page 2",
    "needs_dense": False,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _zv_est.run_est(prob, cfg, seed, rec, FIXED)
