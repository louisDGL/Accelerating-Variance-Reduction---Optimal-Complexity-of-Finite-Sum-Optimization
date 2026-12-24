"""LIBLINEAR's dual coordinate descent method for L2-regularized logistic regression (solver -s 7), binary problems.
Role published, lineage base_published. No tuned hyperparameter: LIBLINEAR's solver has none (C is the problem's:
C = 2/(lam n)); the tuned track and the default track are the method as it is.

Yu, Huang, Lin, "Dual coordinate descent methods for logistic regression and maximum entropy models", Machine
Learning 85 (2011) 41-75 (rendered pages 2, 7, 8, 11, 12, 13, 14, 21 read), Algorithm 5 with the modified Newton
method of Algorithm 4; the details of the public code (solve_l2r_lr_dual, linear.cpp of LIBLINEAR, read as text).
Everything, including the charges and the one deviation (the initial point), is in the engine's docstring
(_bp_dcd.py). Sequential: one coordinate (row) per update, a fresh random permutation per epoch (the seed's second
stream); one epoch = one pass; no matrix pass. K > 2: not run (records the start)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bp_dcd  # noqa: E402

SPEC = {
    "name": "bp_dcd_lr",
    "hypers": {},
    "fixed": {"C": "2/(lam n) (the benchmark objective in LIBLINEAR's form)", "xi": _bp_dcd.XI,
              "max_inner_newton": _bp_dcd.MAX_INNER, "inner_eps_start": _bp_dcd.INNEREPS0,
              "inner_eps_floor": _bp_dcd.INNEREPS_MIN, "inner_eps_rule": "x0.1 after an epoch with <= n/10 Newton steps",
              "alpha_init": "min(1e-3 C, 1e-8), lazily at the first visit", "order": "fresh permutation per epoch",
              "batch": 1, "binary_only": True, "margin_floor": _bp_dcd.PY_FLOOR},
    "default": lambda prob: {},
    "source": "Yu, Huang, Lin, Dual coordinate descent methods for logistic regression and maximum entropy models, "
              "Machine Learning 85 (2011): dual (2)-(3) p. 2, sub-problem (18) p. 7, (22)-(24) p. 8, Algorithm 3 p. 11, "
              "(31)-(34) p. 12, Algorithm 4 p. 13, Algorithm 5 and (36) p. 14, settings p. 21 (rendered pages of the "
              "authors' PDF read); LIBLINEAR linear.cpp solve_l2r_lr_dual (read as text)",
    "needs_dense": False,
    "role": "published",
}


def run(prob, cfg, seed, rec):
    return _bp_dcd.dcd_loop(prob, rec, seed)
