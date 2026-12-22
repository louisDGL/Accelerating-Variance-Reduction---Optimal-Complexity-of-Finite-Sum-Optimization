"""Merged corner (linear, strat) of the design panel (judge 1): constant step in the rank-32 metric with the stratified
sampler (half of each batch from a running permutation, half by independent draws from p = kappa / sum(kappa); weights
1 / (n Q_i), Q_i = 1/(2n) + p_i/2). Never run before the gate: an arm, not a candidate.

Tuned: lr and delta. Search box: lr centred on LR_CENTER = 8 (a dimensionless step) and delta on
DELTA_BATCH * mean_i ||x_i||^2 / b with DELTA_BATCH = 2 (free, from prob.feature_stats; the damping is set against the
batch noise of one row, mean ||x_i||^2 / b, as in the expected-smoothness constant of minibatch SAGA: heuristic).
Default rule: the centres, (lr, delta) = (8, 2 mean ||x_i||^2 / b). Both come from the development gate
(paper/adam/notes/finalists_gate.md, Sections 5 and 6: MNIST at b = 128 and 32, digits at b = 16; numerical,
development data only), where the selected lr / delta is 4.9 to 5.8 times b / mean ||x_i||^2 on MNIST and 15 to 17
times on digits; the default sits at 4. Not tested: d / b below 4 (the cells have 6.1, 24.5 and 4), other lam.
Before the gate the centres were _wcs.LR_LINEAR = 4 and _wcs.delta_center = 10 * trace(X^T X / n) / d (the cells of the
gate were tuned with them; the other linear methods of the engine still use them, and adam/bench/methods/cov_saga.py
centres its box on (2, 1 * mean eigenvalue)).

Thin file: the loop is the engine adam/bench/methods/_wcs.py (options in its docstring). A cfg key starting with an
underscore overrides a fixed option for an ablation (recorded in the result file; never used in the benchmark).
The role ("arm") and the law ("curv") below are unchanged: the freeze of the candidates (protocol, Amendment 2) is
the orchestrator's; the gate proposes the law "curv_x2". Dense data only."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _wcs  # noqa: E402

LR_CENTER, DELTA_BATCH = 8.0, 2.0       # development gate: centres of the box and default rule


def delta_center(prob):
    """DELTA_BATCH * mean_i ||x_i||^2 / b (no gradient charge; the time of prob.feature_stats counts)."""
    return DELTA_BATCH * float(prob.feature_stats()[0].mean()) / prob.b


SPEC = {
    "name": "wcs_linear_strat",
    "hypers": {"lr": {"center": LR_CENTER, "kind": "log"}, "delta": {"center": delta_center, "kind": "log"}},
    "fixed": {"step": "linear", "order": "strat", "law": "curv",
              "rank": 32, "sketch_rows": 4000, "delta": "tuned"},
    "default": lambda prob: {"lr": LR_CENTER, "delta": delta_center(prob)},
    "source": (
              "merged design CS-WP-SAGA of judge 1, mode L, paper/adam/notes/panel_judges.md (with the law 'curv' "
              "fixed by the orchestrator's specification)"),
    "needs_dense": True,
    "role": "arm",
}


def run(prob, cfg, seed, rec):
    return _wcs.run_wcs(prob, cfg, seed, rec, SPEC["fixed"])
