"""zv_c_rr0: adam_curv_psi (lineage design_adam_curv; method file adam/dev2/design_adam_curv/adam_curv_psi.py, engine
_curv.py copied unchanged as _zv_curv.py) with the estimator changed: permutation only, plain SAGA correction (weight 1) on the lazy table.
Development file of the lineage zoo_vr (estimator comparison inside the curvature step, protocol A6.2 b); the box,
default rule and every other constant are those of adam_curv_psi. Every figure is a development result."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _zv_curv  # noqa: E402

FIXED = {"estimator": "lazy", "order": "strat", "second": "curv", "shape": "auto", "exponent": "psi",
         "beta1": 0.9, "beta2": 0.5, "bias": True, "eps": 0.0, "damp": 0.0, "damp_kind": "sigma", "damp_rel": False,
         "rows": 1024, "rows_mult": 8.0, "rows0_mult": 4.0, "refresh_first": 8, "refresh_growth": 2.0,
         "refresh_cap": 0.5, "full_max": 512, "schedule": "const", "burn": 32, "burn_div": 4, "burn_lr": 1.0,
         "burn_mult": 3.0, "clip": 1.0, "clip_q": 1.0, "clip_norm": "sigma", "curv_rows": "fresh", "rrw": True,
         "gauge": True, "law_floor": 0.1, "law_lip": 1.0, "law_metric": "euclid", "diag_floor": 0.5,
         "imp_share": 0.5}
FIXED.update({"order": "rr", "rrw": False})


def _default(prob):
    r2 = prob.feature_stats()[0]
    m1, m2 = float(r2.mean()), float((r2 * r2).mean())
    psi = 1.0 - m1 * m1 / m2 if m2 > 0 else 0.0
    return {"lr": 0.03 * 2.0 ** psi}


SPEC = {
    "name": "zv_c_rr0",
    "hypers": {"lr": {"center": 0.1, "kind": "log"}},
    "fixed": FIXED,
    "default": _default,
    "source": "development file of the lineage zoo_vr; adam_curv_psi of design_adam_curv (paper/adam/notes/"
              "v2_design_adam_curv.md); Adam: Kingma and Ba, arXiv:1412.6980v9, Algorithm 1, page 2",
    "needs_dense": True,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _zv_curv.run_curv(prob, cfg, seed, rec, FIXED)
