"""CS-SAGA (finalist 2 of the design panel): SAGA with a constant step in a rank-32 sketch of the feature-covariance
metric, the table sampled by b independent draws from q_i = (1/2) kappa_i / sum(kappa) + (1/2) / n, where
kappa_i = 1 - ||p_i||^2 is the trace of the softmax curvature stored in the table; weights 1 / (n q_i).

Tuned: lr and delta. Search box: delta centred on 10 * trace(X^T X / n) / d (_wcs.delta_center; free, from
prob.feature_stats: the value of the delta rule of the polar steps), lr on _wcs.LR_LINEAR = 4 (a dimensionless step: in
the metric the data term has curvature at most 1/2; the design note selected (lr, delta) = (8.0, 1.0) on MNIST, where
the mean eigenvalue is 0.112). Development data only. Note: adam/bench/methods/cov_saga.py centres its box on (2, 1 * mean
eigenvalue).

Thin file: the loop is the engine adam/bench/methods/_wcs.py (options in its docstring). A cfg key starting with an
underscore overrides a fixed option for an ablation (recorded in the result file; never used in the benchmark).
No default rule. Role "arm" since Amendment 2 of the protocol (22 Dec 2026): by rules G2 and G5 of the development
gate the stratified sampler replaced the independent draws and the polar form became the primary candidate; this
file is the finalist as designed, kept in the tables as an ablation. Dense data only."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _wcs  # noqa: E402

SPEC = {
    "name": "cs_saga",
    "hypers": {"lr": {"center": _wcs.LR_LINEAR, "kind": "log"}, "delta": {"center": _wcs.delta_center, "kind": "log"}},
    "fixed": {"step": "linear", "order": "iid_q", "law": "curv", "alpha": 0.5,
              "rank": 32, "sketch_rows": 4000, "delta": "tuned"},
    "default": None,
    "source": (
              "design 'free' of the study (paper/adam/notes/design_free.md) as consolidated in "
              "paper/adam/notes/panel_judges.md (finalist 2; merged design, corner (linear, iid_q), law 'curv'). "
              "Ingredients named there, not opened by the author of this file: non-uniform SAGA with a half-uniform "
              "law and the 1/(n p_j) estimator (Schmidt et al., arXiv:1504.04406, Sec. 5), curvature weights (Xu et "
              "al., arXiv:1607.00559)"),
    "needs_dense": True,
    "role": "arm",
}


def run(prob, cfg, seed, rec):
    return _wcs.run_wcs(prob, cfg, seed, rec, SPEC["fixed"])
