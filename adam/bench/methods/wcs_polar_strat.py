"""Merged corner (polar, strat) of the design panel (judge 1): the polar step in the rank-32 metric with the stratified
sampler (half of each batch from a running permutation, half by independent draws from p = kappa / sum(kappa); weights
1 / (n Q_i), Q_i = 1/(2n) + p_i/2); delta by the rule. Never run before the gate: an arm, not a candidate.

Tuned: lr and q (cooldown lr * q^(t b / n)). Search box: q as adam/bench/methods/saga_muon.py (centre 0.85, scanned
through 1 - q); lr centred on LR_PATH * b / n with LR_PATH = 200 (under the delta rule lr is unchanged when the
features are multiplied by a constant: W, delta^(-1/2) and the step scale together; a polar step has the same length
whatever the gradient, so lr * n / b is the path per pass in the metric). Default rule: (lr, q) = (200 b / n, 0.7).
Both come from the development gate (paper/adam/notes/finalists_gate.md, Sections 5 and 6: MNIST at b = 128 and 32,
digits at b = 16; numerical, development data only): at q = 0.7 the two tuning seeds reach 1e-6 from lr = 75 b / n
upwards and freeze at lr = 19 b / n in the three cells. Not tested: other lam, K other than 10, n / b below 112.
Before the gate the centre was _wcs.LR_POLAR = 0.08 (the cells of the gate were tuned with it).

Thin file: the loop is the engine adam/bench/methods/_wcs.py (options in its docstring). A cfg key starting with an
underscore overrides a fixed option for an ablation (recorded in the result file; never used in the benchmark).
The role below is still "arm": the freeze of the candidates (protocol, Amendment 2) is the orchestrator's.
Dense data only."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _wcs  # noqa: E402

LR_PATH, Q_DEFAULT = 200.0, 0.7         # development gate: lr = LR_PATH * b / n (centre of the box and default)


def lr_center(prob):
    return LR_PATH * prob.b / prob.n


SPEC = {
    "name": "wcs_polar_strat",
    "hypers": {"lr": {"center": lr_center, "kind": "log"}, "q": {"center": 0.85, "kind": "log1m"}},
    "fixed": {"step": "polar", "order": "strat", "law": "curv", "rank": 32,
              "sketch_rows": 4000, "delta": "rule", "delta_mult": 10.0, "polar": "gram"},
    "default": lambda prob: {"lr": lr_center(prob), "q": Q_DEFAULT},
    "source": (
              "merged design CS-WP-SAGA of judge 1, mode P, paper/adam/notes/panel_judges.md (with the law 'curv' "
              "fixed by the orchestrator's specification)"),
    "needs_dense": True,
    "role": "arm",
}


def run(prob, cfg, seed, rec):
    return _wcs.run_wcs(prob, cfg, seed, rec, SPEC["fixed"])
