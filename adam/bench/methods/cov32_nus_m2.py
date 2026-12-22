"""Study baseline: non-uniform SAGA with fixed Lipschitz weights taken IN the rank-32 metric: constant step, b
independent draws from q_i = (1/2) ||x_i||_M^2 / sum_k ||x_k||_M^2 + (1/2) / n, weights 1 / (n q_i), where
||x||_M^2 = x^T M x is the squared norm of the row in the metric of the step. It is cov32_nus.py with the Euclidean
squared norm of the row replaced by its norm in the metric (the engine's law "lip_m2", whose projection of the n rows
on the 32 sketched directions is charged, as for every law that needs it).

Why this file exists (orchestrator, 23 Dec 2026, 00:18, AFTER the first held-out results of the candidate): the
independent reader of the citations (paper/adam/notes/bench_check_citations.md, finding F2) pointed out that the
design judges asked for the Lipschitz constants of the geometry in use, and that cov32_nus.py takes the Euclidean
ones. Both are run; this file can only lower the smallest passes among the methods to beat (denominator (ii)). Same
search box as cov32_nus.py; no default rule. Dense data only."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _wcs  # noqa: E402

SPEC = {
    "name": "cov32_nus_m2",
    "hypers": {"lr": {"center": _wcs.LR_LINEAR, "kind": "log"}, "delta": {"center": _wcs.delta_center, "kind": "log"}},
    "fixed": {"step": "linear", "order": "iid_q", "law": "lip_m2", "alpha": 0.5,
              "rank": 32, "sketch_rows": 4000, "delta": "tuned"},
    "default": None,
    "source": (
              "study baseline: cov32_nus.py (half-uniform, half-Lipschitz sampling of Schmidt et al., "
              "arXiv:1504.04406, in the rank-32 metric with minibatches) with the Lipschitz weights computed in "
              "the metric of the step instead of the Euclidean ones; added on 23 Dec 2026 at the request of the "
              "independent reader of the citations (finding F2)"),
    "needs_dense": True,
    "role": "study-baseline",
}


def run(prob, cfg, seed, rec):
    return _wcs.run_wcs(prob, cfg, seed, rec, SPEC["fixed"])
