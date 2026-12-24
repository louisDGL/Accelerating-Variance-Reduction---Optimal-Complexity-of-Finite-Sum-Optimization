"""Sub-sampled Newton with block-norm-squares sampling and unit steps, as Algorithm 1 of Xu et al. (arXiv:1607.00559v2, page 7) prints it: no line search.
Role published. One tuned hyperparameter: c, rows per parameter (centre 20, the default). Everything else is in the docstring of _bp_ssn_unit.py.
The registered tuning selects by passes alone and so drifts to large c; bp_ssn_unit_c20.py is the default as its own file (protocol, A7.3)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bp_ssn_unit  # noqa: E402

C_DEFAULT = 20.0        # geometric mean (22.1, rounded) of the sizes of Figure 3, page 18: 10 d, 60 d, 20 d, 20 d (the default of bp_ssn_bns)

SPEC = {
    "name": "bp_ssn_unit",
    "hypers": {"c": {"center": C_DEFAULT, "kind": "log"}},
    "fixed": {"law": "block norm squares, independent draws q_i = min(s p_i, 1), weights 1/q_i", "sample_size": "s = c (K - 1) d",
              "step": "unit, no line search", "solve": "Cholesky (exact)", "kd_max": _bp_ssn_unit.KD_MAX},
    "default": lambda prob: {"c": C_DEFAULT},
    "source": "Xu, Yang, Roosta-Khorasani, Re, Mahoney, Sub-sampled Newton Methods with Non-uniform Sampling, arXiv:1607.00559v2: Algorithm 1 p. 7, "
              "eq. (9) p. 8, start and unit step p. 16 (footnote 10), sample sizes Figure 3 p. 18 (rendered pages "
              "read)",
    "needs_dense": True,
    "role": "published",
}


def run(prob, cfg, seed, rec):
    return _bp_ssn_unit.unit_loop(prob, rec, seed, float(cfg["c"]))
