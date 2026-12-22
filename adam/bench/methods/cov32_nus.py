"""Study baseline: non-uniform SAGA with fixed Lipschitz-type weights in the rank-32 metric: constant step, b
independent draws from q_i = (1/2) ||x_i||^2 / sum_k ||x_k||^2 + (1/2) / n, weights 1 / (n q_i). It is cs_saga.py with
the curvature factor replaced by the squared norm of the row.

Tuned: lr and delta. Search box: delta centred on 10 * trace(X^T X / n) / d (_wcs.delta_center; free, from
prob.feature_stats: the value of the delta rule of the polar steps), lr on _wcs.LR_LINEAR = 4 (a dimensionless step: in
the metric the data term has curvature at most 1/2; the design note selected (lr, delta) = (8.0, 1.0) on MNIST, where
the mean eigenvalue is 0.112). Development data only. Note: adam/bench/methods/cov_saga.py centres its box on (2, 1 * mean
eigenvalue).

Thin file: the loop is the engine adam/bench/methods/_wcs.py (options in its docstring). A cfg key starting with an
underscore overrides a fixed option for an ablation (recorded in the result file; never used in the benchmark).
No default rule yet (SPEC["default"] is None: the development gate proposes one). Dense data only."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _wcs  # noqa: E402

SPEC = {
    "name": "cov32_nus",
    "hypers": {"lr": {"center": _wcs.LR_LINEAR, "kind": "log"}, "delta": {"center": _wcs.delta_center, "kind": "log"}},
    "fixed": {"step": "linear", "order": "iid_q", "law": "lip_x2", "alpha": 0.5,
              "rank": 32, "sketch_rows": 4000, "delta": "tuned"},
    "default": None,
    "source": (
              "study baseline asked by the design panel (paper/adam/notes/panel_judges.md, baselines (c)): the "
              "half-uniform, half-Lipschitz sampling of Schmidt et al. (arXiv:1504.04406, Sec. 5; not opened by the "
              "author of this file, described from the judges' reports), here in the rank-32 metric with "
              "minibatches"),
    "needs_dense": True,
    "role": "study-baseline",
}


def run(prob, cfg, seed, rec):
    return _wcs.run_wcs(prob, cfg, seed, rec, SPEC["fixed"])
