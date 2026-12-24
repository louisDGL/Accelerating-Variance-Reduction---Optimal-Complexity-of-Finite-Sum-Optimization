"""fa_msi (lineage speed, label strict): msi_half_v2 on the fast engine `_fa_core.py` (same algorithm, box, default
rule and constants; same iterates up to rounding at b = 128; note paper/adam/notes/v3_speed.md)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _fa_core  # noqa: E402

FIXED = {"estimator": "visit", "second": "curv", "shape": "auto", "full_max": 1024, "expo": 0.5,
         "beta1": 0.9, "beta2": 0.5, "bias": True, "eps": 0.0, "schedule": "const", "gauge": True,
         "rows": 0, "rows_mult": 8.0, "rows0_mult": 4.0, "pairs": 2, "law_lip": 1.0,
         "first": 8, "growth": 2.0, "cap": 0.5, "cost_mult": 2.0, "floor": 0.5, "clip": None,
         "imp": "psi", "imp_law": 0.9}

SPEC = {
    "name": "fa_msi",
    "hypers": {"lr": {"center": 0.2, "kind": "log"}},
    "fixed": FIXED,
    "default": lambda prob: {"lr": 0.1},
    "source": "second-round development method of the study (protocol, Amendments 4 to 6), lineage merge_simple; "
              "built on the engines of the lineages design_adam_curv, cheapcurv, design_adam_sparse and on the "
              "class blocks of design_adam_matrix; Adam: Kingma and Ba, arXiv:1412.6980v9, Algorithm 1, page 2 "
              "(as read for adam.py)",
    "needs_dense": False,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _fa_core.run_msi(prob, cfg, seed, rec, FIXED)
