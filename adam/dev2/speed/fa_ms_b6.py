"""fa_ms_b6 (lineage speed, label strict): ms_adam_one_v2 on the fast engine `_fa_core.py`. The algorithm, the box, the
default rule and every constant are those of ms_adam_one_v2 (read its docstring); at b = 128 the iterates agree up to
rounding and the charges are equal (note paper/adam/notes/v3_speed.md). For b > 128 two rules are fixed so that the
method does not change its form with b: the shape rule is read at 128 (matrix iff the data are dense and d <= 512) and
the first feed of V after update 0 comes after at most half a pass.
This file differs from fa_ms by one rule: beta1 = 0.9 ** (b / 128), a first moment whose memory is constant in rows
(0.9 at b = 128, 0.66 at 512, 0.19 at 2048); and the importance law is refreshed 4 times per pass instead of 20;
and the curvature rows are 8 per dimension of the matrix, without the minimum of 1024 rows, at update 0 as
at the others."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _fa_core  # noqa: E402

DMAX_MULT = 4.0
FIXED = {"estimator": "lazy", "order": "strat", "second": "curv", "shape": "rule", "dmax_mult": DMAX_MULT,
         "exponent": "psi", "beta1": 0.9, "beta2": 0.5, "bias": True, "eps": 0.0, "damp": 0.0, "damp_kind": "sigma",
         "damp_rel": False, "rows": 0, "rows_mult": 8.0, "rows0_mult": 1.0, "refresh_first": 8,
         "refresh_growth": 2.0, "refresh_cap": 0.5, "full_max": 512, "schedule": "const", "burn": 32, "burn_div": 4,
         "burn_lr": 1.0, "burn_mult": 3.0, "clip": 1.0, "clip_q": 1.0, "clip_norm": "sigma", "curv_rows": "fresh",
         "rrw": True, "gauge": True, "law_floor": 0.1, "law_lip": 1.0, "law_metric": "euclid", "diag_floor": 0.5,
         "imp_share": 0.5,
         # the curvature feed of the lineage cheapcurv (the switches of cc_curv_edge)
         "pairs": 2, "big_shape": "kron", "rows_dim": "matrix", "lazy_tol": 0.0, "blk_mult": 2.0,
         # the diagonal shape
         "diag_src": "table", "second_diag": "fisher", "exponent_diag": 0.5, "beta2_diag": 0.99, "eps_rel": 1.0,
         "imp_share_diag": 0.0, "beta1_law": "passes", "law_per_pass": 4}


def _matrix_shape(prob):
    """The shape rule of the engine: a matrix second moment iff the data are dense and d <= 4 b."""
    return (not prob.sparse) and prob.d <= DMAX_MULT * 128


def _center(prob):
    return 0.1 if _matrix_shape(prob) else 0.4


def _default(prob):
    """Matrix shape: lr = 0.03 * 2^psi, psi = 1 - (mean |x|^2)^2 / mean |x|^4 (prob.feature_stats: no gradient
    charge); diagonal shape: lr = 0.4."""
    if not _matrix_shape(prob):
        return {"lr": 0.4}
    r2 = prob.feature_stats()[0]
    m1, m2 = float(r2.mean()), float((r2 * r2).mean())
    psi = 1.0 - m1 * m1 / m2 if m2 > 0 else 0.0
    return {"lr": 0.03 * 2.0 ** psi}


SPEC = {
    "name": "fa_ms_b6",
    "hypers": {"lr": {"center": _center, "kind": "log"}},
    "fixed": FIXED,
    "default": _default,
    "source": "fast engine of ms_adam_one_v2 (same iterates up to rounding at b = 128); second-round development method of the study (protocol, Amendments 4 to 6), merged by the lineage "
              "merge_strict from adam_curv_psi (design_adam_curv), cc_curv_edge (cheapcurv) and adam_visit "
              "(design_adam_sparse); Adam: Kingma and Ba, arXiv:1412.6980v9, Algorithm 1, page 2",
    "needs_dense": False,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _fa_core.run_ms(prob, cfg, seed, rec, FIXED)
