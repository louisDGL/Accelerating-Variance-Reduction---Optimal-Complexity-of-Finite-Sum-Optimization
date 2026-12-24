"""bp_ssn_unit at its default sample size c = 20, no tuned hyperparameter (protocol, A7.3: both tracks are kept as two files, because the registered tuning
selects by passes alone while the figure counted is passes + matrix passes; precedent: bp_ssn_bns_c20.py). Role published. See _bp_ssn_unit.py."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bp_ssn_unit  # noqa: E402

C_DEFAULT = 20.0        # geometric mean (22.1, rounded) of the sizes of Figure 3, page 18: 10 d, 60 d, 20 d, 20 d (the default of bp_ssn_bns)

SPEC = {
    "name": "bp_ssn_unit_c20",
    "hypers": {},
    "fixed": {"c": C_DEFAULT, "law": "block norm squares, independent draws q_i = min(s p_i, 1), weights 1/q_i", "sample_size": "s = c (K - 1) d",
              "step": "unit, no line search", "solve": "Cholesky (exact)", "kd_max": _bp_ssn_unit.KD_MAX},
    "default": lambda prob: {},
    "source": "Xu, Yang, Roosta-Khorasani, Re, Mahoney, Sub-sampled Newton Methods with Non-uniform Sampling, arXiv:1607.00559v2: Algorithm 1 p. 7, "
              "eq. (9) p. 8, start and unit step p. 16 (footnote 10), sample sizes Figure 3 p. 18 (rendered pages "
              "read)",
    "needs_dense": True,
    "role": "published",
}


def run(prob, cfg, seed, rec):
    return _bp_ssn_unit.unit_loop(prob, rec, seed, C_DEFAULT)
