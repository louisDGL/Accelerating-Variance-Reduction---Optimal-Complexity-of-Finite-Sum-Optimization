"""Sub-sampled Newton method with block-norm-squares sampling of the Hessian (Xu, Yang, Roosta-Khorasani, Re,
Mahoney, arXiv:1607.00559v2, Algorithm 1 page 7 and eq. (9) page 8), full gradients, exact solve, inside the Armijo
line search of Roosta-Khorasani and Mahoney, arXiv:1601.04737v3, Algorithm 1 and (11a)-(11c), page 10 (the globally
convergent phase that Xu et al. recommend in footnote 3, page 8). Role published (lineage base_published, added under
Amendment 4 A4.6 and Amendment 6 A6.2 of the protocol). Engine and full description, sources and charges:
_bp_ssn.py.

Tuned hyperparameter (one): c, the sample size in units of the parameter dimension, s = c (K - 1) d (the paper's
s = c d for binary problems); box centred on 40 (ratio 4: coarse values 0.31 to 5120), which contains the grid of the
paper's experiments, {10d, ..., 1000d} (footnote 11, page 17). Default rule: c = 20, the geometric mean (22.1,
rounded) of the sizes the paper selected for its block-norm-squares method (RNormSS) on its four datasets in
Figure 3, page 18: 3850 = 10 d (CT slices), 3300 = 60 d (Forest), 2460 = 20 d (Adult), 1560 = 20 d (Buzz).
Fixed constants: Armijo beta = 1e-4, halving, unit initial step, at most 40 trials (the constants of newton_cg.py);
KD_MAX = 4096 (resource rule of the engine: MNIST is not attempted). Dense data only."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bp_ssn  # noqa: E402

SPEC = {
    "name": "bp_ssn_bns",
    "hypers": {"c": {"center": 40.0, "kind": "log"}},
    "fixed": {"law": "bns (block norm squares, Poisson sampling q_i = min(s p_i, 1), weights 1/q_i)",
              "sample_size": "s = c (K - 1) d", "solve": "cholesky (exact)", "armijo_c1": _bp_ssn.C1,
              "backtracking": _bp_ssn.SHRINK, "max_trials": _bp_ssn.MAX_TRIALS, "unit_initial_step": True,
              "kd_max": _bp_ssn.KD_MAX},
    "default": lambda prob: {"c": 20.0},
    "source": "Xu, Yang, Roosta-Khorasani, Re, Mahoney, Sub-sampled Newton methods with non-uniform sampling, "
              "arXiv:1607.00559v2: Algorithm 1 (page 7), block norm squares eq. (9) (page 8), footnote 3 (page 8), "
              "experiments pages 15-18 (w0 = 0, sample sizes, footnote 11 page 17); line search: Roosta-Khorasani, "
              "Mahoney, Sub-sampled Newton methods I, arXiv:1601.04737v3, (11a)-(11c) and Algorithm 1, page 10 "
              "(rendered pages read)",
    "needs_dense": True,
    "role": "published",
}


def run(prob, cfg, seed, rec):
    return _bp_ssn.ssn_loop(prob, rec, seed, "bns", float(cfg["c"]))
