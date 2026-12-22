"""Study baseline: SAGA in the rank-32 metric sampled by a stored-gradient-norm law: constant step, b independent draws
from q_i = (1/2) a_i / sum(a) + (1/2) / n with a_i = ||R_i|| ||x_i|| (the norm of the gradient stored in the table),
weights 1 / (n q_i). It is cs_saga.py with the curvature weight replaced by the stored gradient norm.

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
    "name": "cov32_srg",
    "hypers": {"lr": {"center": _wcs.LR_LINEAR, "kind": "log"}, "delta": {"center": _wcs.delta_center, "kind": "log"}},
    "fixed": {"step": "linear", "order": "iid_q", "law": "gradnorm", "alpha": 0.5,
              "rank": 32, "sketch_rows": 4000, "delta": "tuned"},
    "default": None,
    "source": (
              "study baseline asked by the design panel (paper/adam/notes/panel_judges.md, baselines (d)): a "
              "stored-gradient-norm law of the SRG type (arXiv:2103.12293; not opened by the author of this file, "
              "described from the judges' reports)"),
    "needs_dense": True,
    "role": "study-baseline",
}


def run(prob, cfg, seed, rec):
    return _wcs.run_wcs(prob, cfg, seed, rec, SPEC["fixed"])
