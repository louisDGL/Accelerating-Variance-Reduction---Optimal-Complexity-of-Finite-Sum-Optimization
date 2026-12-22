"""Study baseline: SAGA with a constant step in a rank-32 sketch of the feature-covariance metric, independent uniform
batches (the common stream of the harness). It is cs_saga.py without the curvature sampling and cov_saga.py with the
sketched metric.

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
    "name": "cov32_saga",
    "hypers": {"lr": {"center": _wcs.LR_LINEAR, "kind": "log"}, "delta": {"center": _wcs.delta_center, "kind": "log"}},
    "fixed": {"step": "linear", "order": "iid", "rank": 32, "sketch_rows": 4000, "delta": "tuned"},
    "default": None,
    "source": (
              "study baseline asked by the design panel (paper/adam/notes/panel_judges.md, baselines (b)); family "
              "cov-SAGA of this project (adam/bench/methods/cov_saga.py) with the rank-32 sketch of "
              "paper/adam/notes/design_matrix.md"),
    "needs_dense": True,
    "role": "study-baseline",
}


def run(prob, cfg, seed, rec):
    return _wcs.run_wcs(prob, cfg, seed, rec, SPEC["fixed"])
