"""smp_mf3_vis (second round, lineage "sampling", development): the method mf_merge3 of the lineage merge_free
(submission 1223-225911: the union under one shape rule of cc_curv_edge, lineage cheapcurv, and adam_visit, lineage
design_adam_sparse; every option, constant, rule, box and default rule of that file is kept) with ONE change: the
law that draws the minibatch, in both shapes, is the module _smp_law_v2.BatchLaw of this lineage.

Matrix shapes: weights "visit" (a draw of a row already visited in the pass is weighted by 0 and only refreshes
the table) and floor 0.03 of the importance law (the law of smp_curv_vis of this lineage).
Diagonal shape: an importance part is added to the permutation, with the weights "cap" at 1 (a draw of a row already
visited is weighted by min(1/(n Q_j), 1): at most the plain SAGA weight) and floor 0.1 (the law of smp_visit_cap).

In both shapes: b_imp = round(b * 0.5 * psi) rows of the batch are independent draws from
p_i = (1 - floor) s_i / sum(s) + floor / n, s_i = (kappa_i + mean kappa) |x_i|^2, kappa_i = 1 - |p_i|^2 at the table point
of row i; the other b - b_imp rows walk through a fresh permutation per pass; psi = 1 - (mean |x|^2)^2 / mean |x|^4
(0 for rows of equal norm: then the batch is the plain permutation with the visit weight u/n, as in mf_merge3). A
draw of a row j not yet visited in the pass is weighted by 1/(n Q_j), Q_j = ((b - b_imp)/b)/u + (b_imp/b) p_j, u
the number of rows not yet visited (the density of the mixture actually sampled). These are the constants and the
law of adam_curv_psi (design_adam_curv); what this file changes is the weight of a draw of a row ALREADY visited in
the pass, which mf_merge3 sets to 1/(n Q_j) = b/(n b_imp p_j) (exactly unbiased, as large as b/(b_imp floor)) in
the matrix shapes, and which does not exist in its diagonal shape (no importance part there).
The resulting estimator is biased (the visited rows are under-weighted), with bounded weights.
The choices were made on the stage A datasets (tuning seeds below 10, note paper/adam/notes/v2_sampling.md,
Sections 3 and 4, with the engines of adam_curv_psi and adam_visit, not with this engine): ADJUSTED ON THESE DATASETS.

Shape rule, recurrences, what survives of Adam, the tuned hyperparameter (one: lr, log box centred on 0.1 in the
matrix shapes and 0.4 in the diagonal shape), the default rule (lr = 0.03 * 2^psi, or 0.4) and the charges: those
of mf_merge3, unchanged; read its docstring (strict: first moment with beta1 = 0.9 everywhere; second moment an
exponential average of a curvature statistic, a matrix with an exponent between 1/2 and 1 in the matrix shapes,
entrywise with Adam's exponent 1/2 in the diagonal shape). Plain minibatch Adam is _smp_mf3.run_tas with the
options _smp_mf3.PLAIN. The law reads row norms (prob.feature_stats) and residuals already computed: no charge.
Two new files are loaded: the engine _smp_mf3.py and the helper _smp_law_v2.py that it imports.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))
import _smp_mf3 as _mf_engine  # noqa: E402

DIM_MAX = 512
MLAW = {'law': 'mix', 'score': 'curv', 'share': 0.5, 'share_rule': 'psi', 'lip': 1.0, 'power': 1.0, 'weights': 'visit', 'floor': 0.03}
DLAW = {'law': 'mix', 'score': 'curv', 'share': 0.5, 'share_rule': 'psi', 'lip': 1.0, 'power': 1.0, 'weights': 'cap', 'wmax': 1.0, 'floor': 0.1}
MATRIX = {"estimator": "lazy", "order": "law", "law": MLAW, "second": "curv", "shape": "auto", "exponent": "psi",
          "beta1": 0.9, "beta2": 0.5, "bias": True, "eps": 0.0, "damp": 0.0, "damp_kind": "sigma", "damp_rel": False,
          "rows": 1024, "rows_mult": 8.0, "rows0_mult": 4.0, "refresh_first": 8, "refresh_growth": 2.0,
          "refresh_cap": 0.5, "full_max": 512, "schedule": "const", "burn": 32, "burn_div": 4, "burn_lr": 1.0,
          "burn_mult": 3.0, "clip": 1.0, "clip_q": 1.0, "clip_norm": "sigma", "curv_rows": "fresh", "rrw": True,
          "gauge": True, "law_floor": 0.1, "law_lip": 1.0, "law_metric": "euclid", "diag_floor": 0.5,
          "imp_share": 0.5,
          "pairs": 2, "big_shape": "kron", "rows_dim": "matrix", "lazy_tol": 0.0, "blk_mult": 2.0}
DIAG = {"est": "law", "law": DLAW, "init": "zero", "order": "rr", "second": "fisher", "expo": 0.5, "beta1": 0.9, "beta2": 0.99,
        "bias": True, "vmax": False, "eps": 0.0, "eps_rel": 1.0, "eps_anchor": "running", "gauge": True,
        "sched": "geo", "rho_pow": 1.0}
FIXED = {"dim_max": DIM_MAX, "matrix": MATRIX, "diag": DIAG}


def _center(prob):
    return 0.4 if _mf_engine.shape_rule(prob, DIM_MAX) == "diag" else 0.1


def _default(prob):
    """lr = 0.4 (diagonal shape); lr = 0.03 * 2^psi (matrix shapes; prob.feature_stats: no gradient charge)."""
    if _mf_engine.shape_rule(prob, DIM_MAX) == "diag":
        return {"lr": 0.4}
    return {"lr": 0.03 * 2.0 ** _mf_engine.psi_of(prob)}


SPEC = {
    "name": "smp_mf3_vis",
    "hypers": {"lr": {"center": _center, "kind": "log"}},
    "fixed": FIXED,
    "default": _default,
    "source": "mf_merge3 of the lineage merge_free with the batch law of the lineage sampling; mf_merge3: union under one shape "
              "rule of cc_curv_edge (lineage cheapcurv, itself adam_curv_psi of design_adam_curv with the edge form "
              "of the curvature) and adam_visit (lineage design_adam_sparse); Adam: "
              "Kingma and Ba, arXiv:1412.6980v9, Algorithm 1, page 2 (as read for adam.py)",
    "needs_dense": False,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _mf_engine.run_mf(prob, cfg, seed, rec, FIXED)
