"""Merged corner (polar, strat) of the design panel (judge 1): the polar step in the rank-32 metric with the stratified
sampler (half of each batch from a running permutation, half by independent draws from p = kappa / sum(kappa); weights
1 / (n Q_i), Q_i = 1/(2n) + p_i/2); delta by the rule. Never run before the gate: an arm, not a candidate.

Tuned: lr and q (cooldown lr * q^(t b / n)). Search box: q as adam/bench/methods/saga_muon.py (centre 0.85, scanned
through 1 - q); lr centred on _wcs.LR_POLAR = 0.08, the value selected on MNIST by the design note at rank 32 (under
the delta rule lr is unchanged when the features are multiplied by a constant: W, delta^(-1/2) and the step scale
together). Development data only.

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
    "name": "wcs_polar_strat",
    "hypers": {"lr": {"center": _wcs.LR_POLAR, "kind": "log"}, "q": {"center": 0.85, "kind": "log1m"}},
    "fixed": {"step": "polar", "order": "strat", "law": "curv", "rank": 32,
              "sketch_rows": 4000, "delta": "rule", "delta_mult": 10.0, "polar": "gram"},
    "default": None,
    "source": (
              "merged design CS-WP-SAGA of judge 1, mode P, paper/adam/notes/panel_judges.md (with the law 'curv' "
              "fixed by the orchestrator's specification)"),
    "needs_dense": True,
    "role": "arm",
}


def run(prob, cfg, seed, rec):
    return _wcs.run_wcs(prob, cfg, seed, rec, SPEC["fixed"])
