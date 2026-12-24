"""msi_half_noimp (lineage merge_simple, second round, development): ABLATION of msi_half, the importance refreshes
removed. It is msi_half.py (see its docstring; same engine _msi_one.py, same box, same default rule) with imp = 0:
every batch is the next 128 rows of the permutation and no table entry is refreshed out of turn. Label: strict (as
msi_half: Adam's three recurrences with beta1 = 0.9 and the exponent 1/2).

Purpose: the scoreboard shows what the importance refreshes are worth (quick loop of the lineage, tuning seeds:
w8a and sensorless are not reached without them, shuttle needs about 50 passes).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _msi_one  # noqa: E402

FIXED = {"estimator": "visit", "second": "curv", "shape": "auto", "full_max": 1024, "expo": 0.5,
         "beta1": 0.9, "beta2": 0.5, "bias": True, "eps": 0.0, "schedule": "const", "gauge": True,
         "rows": 1024, "rows_mult": 8.0, "rows0_mult": 4.0, "pairs": 2, "law_lip": 1.0,
         "first": 8, "growth": 2.0, "cap": 0.5, "cost_mult": 2.0, "floor": 0.5, "clip": None,
         "imp": 0.0, "imp_law": 0.9}

SPEC = {
    "name": "msi_half_noimp",
    "hypers": {"lr": {"center": 0.2, "kind": "log"}},
    "fixed": FIXED,
    "default": lambda prob: {"lr": 0.1},
    "source": "second-round development method of the study (protocol, Amendments 4 to 6), lineage merge_simple; "
              "built on the engines of the lineages design_adam_curv, cheapcurv and design_adam_sparse; Adam: "
              "Kingma and Ba, arXiv:1412.6980v9, Algorithm 1, page 2 (as read for adam.py)",
    "needs_dense": False,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _msi_one.run_msi(prob, cfg, seed, rec, FIXED)
