"""The two-level dual coordinate descent method for maximum entropy (multinomial logistic regression) of Yu, Huang
and Lin (2011), all K. Role published, lineage base_published. No tuned hyperparameter (the paper's method has none:
sigma^2 = 1/lam is the problem's); the tuned track and the default track are the method as it is.

Yu, Huang, Lin, "Dual coordinate descent methods for logistic regression and maximum entropy models", Machine
Learning 85 (2011) 41-75 (rendered pages 3, 11, 13, 15, 16, 17, 18, 19, 21, 24 read): Algorithm 7 with Algorithm 6
(maximal violating pair) and Algorithm 4 for the two-variable problems. Formulation, charges, the details the paper
leaves open and the one deviation (the initial point) are in the engine's docstring (_bp_dcd_me.py). Sequential:
one row per update, a fresh random permutation per epoch (the seed's second stream); one epoch = one pass; no matrix
pass.

K = 2 is NOT run by this file (the run records the start): for two classes the maximum-entropy dual is the
logistic-regression dual, which bp_dcd_lr solves with LIBLINEAR's own code (the two engines agree on mushrooms, codrna
and ijcnn1, seed 0: 5.0, 23, 89 passes against 5.0, 22, 89). Running both on binary data would make each binary target
the smaller of two runs of one dual on the reporting seeds."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bp_dcd_me  # noqa: E402

SPEC = {
    "name": "bp_dcd_me",
    "hypers": {},
    "fixed": {"sigma2": "1/lam (the benchmark objective as ME problem (5))", "xi": _bp_dcd_me.XI,
              "xi0": _bp_dcd_me.XI0, "max_inner_newton": _bp_dcd_me.MAX_INNER,
              "max_pairs": _bp_dcd_me.MAX_PAIRS, "inner_eps_start": _bp_dcd_me.INNEREPS0,
              "inner_eps_floor": _bp_dcd_me.INNEREPS_MIN,
              "inner_eps_rule": "x0.1 after an epoch with <= n/10 Newton steps (also the stop of Algorithm 6)",
              "alpha_init": "(51) with eps = 1e-10, lazily at the first visit", "order": "fresh permutation per epoch",
              "batch": 1, "margin_floor": _bp_dcd_me.PY_FLOOR, "binary": "not run (bp_dcd_lr)"},
    "default": lambda prob: {},
    "source": "Yu, Huang, Lin, Dual coordinate descent methods for logistic regression and maximum entropy models, "
              "Machine Learning 85 (2011): primal (5) p. 3, dual (38)-(40) p. 15, (42)-(44) p. 16, Algorithm 6 and (47) "
              "p. 17, (48)-(49) and Algorithm 7 p. 18, (50)-(51) p. 19, Algorithm 4 p. 13, settings pp. 21 and 24 "
              "(rendered pages of the authors' PDF read)",
    "needs_dense": False,
    "role": "published",
}


def run(prob, cfg, seed, rec):
    if prob.K == 2:                                  # binary data: bp_dcd_lr (see the docstring)
        rec.note_memory(0)
        return np.zeros((prob.K, prob.d))
    return _bp_dcd_me.me_loop(prob, rec, seed)
