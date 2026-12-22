"""Merged corner (polar, strat) of the design panel (judge 1): the polar step in the rank-32 metric with the stratified
sampler (half of each batch from a running permutation, half by independent draws from p = kappa / sum(kappa); weights
1 / (n Q_i), Q_i = 1/(2n) + p_i/2); delta by the rule. PRIMARY CANDIDATE of the benchmark, frozen by Amendment 2
of the protocol (22 Dec 2026): chosen on development data by the rules G1 and G5 of the gate
(paper/adam/notes/finalists_gate.md); it was an arm before the gate.

Tuned: lr and q (cooldown lr * q^(t b / n)). Search box: q as adam/bench/methods/saga_muon.py (centre 0.85, scanned
through 1 - q); lr centred on _wcs.LR_POLAR = 0.08, the value selected on MNIST by the design note at rank 32 (under
the delta rule lr is unchanged when the features are multiplied by a constant: W, delta^(-1/2) and the step scale
together). The cells of the development gate were tuned with this box, and the gate keeps it: a box centred on
200 b / n was tried in the gate and selected, on MNIST at b = 128, a cooldown that reaches 1e-6 and freezes above
1e-9 on the ten reporting seeds (paper/adam/notes/finalists_gate.md, Section 6).
Default rule, from the same gate (MNIST at b = 128 and 32, digits at b = 16; numerical, development data only):
(lr, q) = (LR_PATH b / n, 0.7) with LR_PATH = 200. A polar step has the same length whatever the gradient, so
lr * n / b is the path per pass in the metric; at q = 0.7 the two tuning seeds reach 1e-6 from lr = 75 b / n upwards
and freeze at lr = 19 b / n in the three cells. With the rule 1e-6 and 1e-9 are reached on the ten reporting seeds
in these three cells; on digits at b = 128 (n / b = 14, added to the gate) 1e-6 is reached on the ten seeds and 1e-9
on none within 100 passes, as at the configuration selected by tuning there. Not tested: other lam, K other than 10.

Thin file: the loop is the engine adam/bench/methods/_wcs.py (options in its docstring). A cfg key starting with an
underscore overrides a fixed option for an ablation (recorded in the result file; never used in the benchmark).
Role "candidate": the one primary candidate (protocol, A1.3 and Amendment 2); the only headline registered is its.
Dense data only."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _wcs  # noqa: E402

LR_PATH, Q_DEFAULT = 200.0, 0.7         # development gate: default rule lr = LR_PATH * b / n, q = Q_DEFAULT

SPEC = {
    "name": "wcs_polar_strat",
    "hypers": {"lr": {"center": _wcs.LR_POLAR, "kind": "log"}, "q": {"center": 0.85, "kind": "log1m"}},
    "fixed": {"step": "polar", "order": "strat", "law": "curv", "rank": 32,
              "sketch_rows": 4000, "delta": "rule", "delta_mult": 10.0, "polar": "gram"},
    "default": lambda prob: {"lr": LR_PATH * prob.b / prob.n, "q": Q_DEFAULT},
    "source": (
              "merged design CS-WP-SAGA of judge 1, mode P, paper/adam/notes/panel_judges.md (with the law 'curv' "
              "fixed by the orchestrator's specification)"),
    "needs_dense": True,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _wcs.run_wcs(prob, cfg, seed, rec, SPEC["fixed"])
