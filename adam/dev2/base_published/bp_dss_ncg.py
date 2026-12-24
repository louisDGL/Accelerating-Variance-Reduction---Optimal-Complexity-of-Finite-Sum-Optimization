"""Newton-CG with dynamic sampling (Byrd, Chin, Nocedal, Wu, Mathematical Programming 134 (2012) 127-155, Algorithm
5.2 with Algorithm 5.1), role published, lineage base_published. A published counterpart of the growing-sample Newton
methods of the round (lineage hybrid).

Rendered pages read: 4, 5, 6, 15, 16, 17, 18, 19 of the authors' PDF. Everything (formulas, the details the paper
leaves open, the charges) is in the engine's docstring (_bp_dss.py). Function values, gradients and Hessian-vector
products are charged as component gradients (no matrix pass).

Tuned hyperparameters (two, the two constants of the paper's experiment): the Hessian ratio R = |H|/|S| (box centred
on the published 0.1, ratio 4: coarse 0.0125, 0.05, 0.2, 0.8; values above 1 clipped to 1) and theta of the test (3.9)
(centred on the published 0.5, kind log1m: coarse 1 - theta in 0.25, 0.5, 1, i.e. theta = 0.75, 0.5, 0, where
theta = 0 means the full sample from the first test on). Fixed: S_0 = 1 % of the rows (published), Wolfe constants
c1 = 1e-4, c2 = 0.9 (not given by the paper). Default track: the published R = 0.1, theta = 0.5."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bp_dss  # noqa: E402

SPEC = {
    "name": "bp_dss_ncg",
    "hypers": {"R": {"center": 0.1, "kind": "log"},
               "theta": {"center": 0.5, "kind": "log1m"}},
    "fixed": {"S0": "1 % of the rows", "wolfe_c1": _bp_dss.C1, "wolfe_c2": _bp_dss.C2,
              "max_trials": _bp_dss.MAX_TRIALS, "cg_cap": "2 K d", "R_clipped_to": 1.0,
              "sampling": "uniform without replacement, new sample each iteration, augmentation by new rows"},
    "default": lambda prob: {"R": 0.1, "theta": 0.5},
    "source": "Byrd, Chin, Nocedal, Wu, Sample size selection in optimization methods for machine learning, Math. "
              "Program. 134 (2012): Section 3 p. 4, (3.6), (3.9), (3.12) p. 5, Algorithm 3.1 p. 6, (5.1)-(5.6) pp. 15-16, "
              "Algorithm 5.1 p. 17, Algorithm 5.2 p. 18, R = 0.1, S_0 = 1 %, theta = 0.5 p. 19 (rendered pages of the "
              "authors' PDF read)",
    "needs_dense": False,
    "role": "published",
}


def run(prob, cfg, seed, rec):
    return _bp_dss.dss_loop(prob, rec, seed, cfg["R"], cfg["theta"])
