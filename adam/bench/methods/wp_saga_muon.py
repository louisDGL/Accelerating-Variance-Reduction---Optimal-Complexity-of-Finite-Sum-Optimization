"""WP-SAGA-Muon (finalist 1 of the design panel): the polar step of the SAGA-Muon recipe in a rank-32 sketch of the
feature-covariance metric, SAGA table, one fresh permutation per pass, geometric cooldown; the damping follows the rule
delta = 10 trace(A_s) / d.

Tuned: lr and q (cooldown lr * q^(t b / n)). Search box: q as adam/bench/methods/saga_muon.py (centre 0.85, scanned
through 1 - q); lr centred on _wcs.LR_POLAR = 0.08, the value selected on MNIST by the design note at rank 32 (under
the delta rule lr is unchanged when the features are multiplied by a constant: W, delta^(-1/2) and the step scale
together). Development data only.

Thin file: the loop is the engine adam/bench/methods/_wcs.py (options in its docstring). A cfg key starting with an
underscore overrides a fixed option for an ablation (recorded in the result file; never used in the benchmark).
No default rule. Role "arm" since Amendment 2 of the protocol (22 Dec 2026): by rule G1 of the development gate the
stratified sampler replaced the pure permutation in the primary candidate (wcs_polar_strat.py); this file is the
finalist as designed, kept in the tables as an ablation. Dense data only."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _wcs  # noqa: E402

SPEC = {
    "name": "wp_saga_muon",
    "hypers": {"lr": {"center": _wcs.LR_POLAR, "kind": "log"}, "q": {"center": 0.85, "kind": "log1m"}},
    "fixed": {"step": "polar", "order": "perm", "rank": 32, "sketch_rows": 4000,
              "delta": "rule", "delta_mult": 10.0, "polar": "gram"},
    "default": None,
    "source": (
              "design 'matrix' of the study (paper/adam/notes/design_matrix.md) as consolidated in "
              "paper/adam/notes/panel_judges.md (finalist 1; merged design, corner (polar, perm)). Ingredients "
              "named there, not opened by the author of this file: whitened polar step (Mousse, arXiv:2603.09697, "
              "Alg. 1), SAGA (Defazio et al. 2014), the SAGA-Muon recipe of this project's paper"),
    "needs_dense": True,
    "role": "arm",
}


def run(prob, cfg, seed, rec):
    return _wcs.run_wcs(prob, cfg, seed, rec, SPEC["fixed"])
