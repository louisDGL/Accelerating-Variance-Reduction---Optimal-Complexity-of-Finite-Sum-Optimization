"""Merged corner (linear, strat) of the design panel (judge 1): constant step in the rank-32 metric with the stratified
sampler (half of each batch from a running permutation, half by independent draws from p = a / sum(a) with
a_i = ||x_i||^2 kappa_i, the law "curv_x2"; weights 1 / (n Q_i), Q_i = 1/(2n) + p_i/2). SECONDARY CANDIDATE, frozen by
Amendment 2 of the protocol (22 Dec 2026): an arm in the sense of A1.3 (same tables, outside the headline); sampler
and law chosen on development data by the rules G2 and G4 of the gate (paper/adam/notes/finalists_gate.md).

Tuned: lr and delta. Search box: the box of the linear steps of the engine, lr centred on _wcs.LR_LINEAR = 4 (a
dimensionless step) and delta on _wcs.delta_center = 10 * trace(X^T X / n) / d (free, from prob.feature_stats); it is
the box of cs_saga and of the study baselines cov32_*, so that the methods that differ by one ingredient are tuned in
the same box (adam/bench/methods/cov_saga.py centres its box on (2, 1 * mean eigenvalue)).
Default rule (development gate, paper/adam/notes/finalists_gate.md, Sections 5 and 6; numerical, development data
only: MNIST at b = 128 and 32, digits at b = 16 and 128): (lr, delta) = (LR_DEFAULT, DELTA_BATCH * mean_i ||x_i||^2 / b)
= (8, 2 mean ||x_i||^2 / b); the damping is set against the batch noise of one row, as in the expected-smoothness
constant of minibatch SAGA (heuristic). In the gate the selected lr / delta is 4.9 to 5.8 times b / mean ||x_i||^2 on
MNIST and 11 to 17 times on digits; the default sits at 4: near the selection on MNIST, slow on digits (it does not
reach 1e-6 within 100 passes on digits at b = 128). A box centred on the default rule was tried in the gate and is not
kept (no fewer passes over the cells, Section 6 of the note).

Thin file: the loop is the engine adam/bench/methods/_wcs.py (options in its docstring). A cfg key starting with an
underscore overrides a fixed option for an ablation (recorded in the result file; never used in the benchmark).
Role "arm" (the secondary candidate is outside the headline); law "curv_x2" since the freeze (the gate cells of this
file with the law "curv" are in the gate's note; those with "curv_x2" were run through the override key).
Dense data only."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _wcs  # noqa: E402

LR_DEFAULT, DELTA_BATCH = 8.0, 2.0      # development gate: default rule (not the centres of the box)


def delta_default(prob):
    """DELTA_BATCH * mean_i ||x_i||^2 / b (no gradient charge; the time of prob.feature_stats counts)."""
    return DELTA_BATCH * float(prob.feature_stats()[0].mean()) / prob.b


SPEC = {
    "name": "wcs_linear_strat",
    "hypers": {"lr": {"center": _wcs.LR_LINEAR, "kind": "log"}, "delta": {"center": _wcs.delta_center, "kind": "log"}},
    "fixed": {"step": "linear", "order": "strat", "law": "curv_x2",
              "rank": 32, "sketch_rows": 4000, "delta": "tuned"},
    "default": lambda prob: {"lr": LR_DEFAULT, "delta": delta_default(prob)},
    "source": (
              "merged design CS-WP-SAGA of judge 1, mode L, paper/adam/notes/panel_judges.md, with the law 'curv_x2' "
              "chosen by rule G4 of the development gate (paper/adam/notes/finalists_gate.md)"),
    "needs_dense": True,
    "role": "arm",
}


def run(prob, cfg, seed, rec):
    return _wcs.run_wcs(prob, cfg, seed, rec, SPEC["fixed"])
