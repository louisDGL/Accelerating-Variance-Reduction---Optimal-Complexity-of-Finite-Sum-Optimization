"""bp_ssn_bns at its published default sample size, with no tuned hyperparameter: s = 20 (K - 1) d rows per Hessian
(block-norm-squares Poisson sampling), the geometric mean (22.1, rounded) of the sizes Xu et al. selected for their
block-norm-squares method on their four datasets (arXiv:1607.00559v2, Figure 3, page 18: 10 d, 60 d, 20 d, 20 d).
Same algorithm, engine and charges as bp_ssn_bns (_bp_ssn.py); c = 20 is the default rule declared in bp_ssn_bns.py
before its first run. Role published.

Why this file exists (lineage base_published, 23 Dec 2026): the registered tuning (protocol Section 5) selects the
configuration with the fewest PASSES to 1e-6, while the figure of an added method is passes PLUS matrix passes (A5.3,
A6.2). For a sample-size knob the passes-only selection drifts to large samples (the evaluator's tuned bp_ssn_bns
selected c = 80 on mushrooms, 1396 on codrna and ijcnn1, 1974 on seismic, 75121 on w8a), so its tuned figure can be
above its default figure (evaluator, ten seeds: mushrooms 17.34 tuned against 13.18 default, connect4 14.13 against
7.085, seismic 29.72 against 12.83). Precedent for counting the better of the tuned and default tracks of a published
method: the docstring of the roster file lbfgs.py ("the L-BFGS line of the tuned table is the better of the two
stored tracks by passes to 1e-6"). The minimum of two files of one family favours the methods to beat (as README Section 12 says for
the Katyusha and covariance-SAGA families); this is disclosed with the figure."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bp_ssn  # noqa: E402

C_DEFAULT = 20.0

SPEC = {
    "name": "bp_ssn_bns_c20",
    "hypers": {},
    "fixed": {"c": C_DEFAULT, "law": "bns (block norm squares, Poisson sampling q_i = min(s p_i, 1), weights 1/q_i)",
              "sample_size": "s = c (K - 1) d", "solve": "cholesky (exact)", "armijo_c1": _bp_ssn.C1,
              "backtracking": _bp_ssn.SHRINK, "max_trials": _bp_ssn.MAX_TRIALS, "unit_initial_step": True,
              "kd_max": _bp_ssn.KD_MAX},
    "default": lambda prob: {},
    "source": "Xu, Yang, Roosta-Khorasani, Re, Mahoney, arXiv:1607.00559v2: Algorithm 1 (page 7), eq. (9) (page 8), "
              "footnote 3 (page 8), sample sizes of Figure 3 (page 18); line search: Roosta-Khorasani, Mahoney, "
              "arXiv:1601.04737v3, (11a)-(11c) and Algorithm 1, page 10 (rendered pages read)",
    "needs_dense": True,
    "role": "published",
}


def run(prob, cfg, seed, rec):
    return _bp_ssn.ssn_loop(prob, rec, seed, "bns", C_DEFAULT)
