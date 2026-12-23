"""Sub-sampled Newton method with a uniformly sub-sampled Hessian, full gradients, exact solve and Armijo
backtracking (Roosta-Khorasani and Mahoney, "Sub-Sampled Newton Methods I: Globally Convergent Algorithms",
arXiv:1601.04737v3: eq. (8) page 8, exact update (11a)-(11c) and Algorithm 1 page 10, Theorem 2 page 11). Role
published (lineage base_published, added under Amendment 4 A4.6 and Amendment 6 A6.2 of the protocol). Engine and
full description, sources and charges: _bp_ssn.py. Differs from the roster's newton_cg_sub (Bollapragada, Byrd,
Nocedal; CG with at most maxcg products) by the exact solve: the sub-sampled Hessian is built (K (K - 1)/2 weighted
Gram matrices on s rows: matrix passes) instead of applied by Hessian-vector products (passes).

Tuned hyperparameter (one): c, the sample size in units of the parameter dimension, s = c (K - 1) d, s distinct rows
drawn without replacement at every iteration (s >= n: the exact Hessian, i.e. exact Newton); box centred on 40 (the
same box as bp_ssn_bns). Default rule: c = 200, the geometric mean (178, rounded) of the sizes selected for the
uniform method in the experiments of Xu et al., arXiv:1607.00559v2, Figure 3 page 18 (7700 = 20 d, 27500 = 500 d,
24600 = 200 d, 39000 = 500 d); RKM16 gives a sample-size bound (Lemma 1, page 9) in unknown constants, not a value.
Fixed constants: Armijo beta = 1e-4, halving, unit initial step, at most 40 trials (newton_cg.py); KD_MAX = 4096.
Dense data only."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bp_ssn  # noqa: E402

SPEC = {
    "name": "bp_ssn_uniform",
    "hypers": {"c": {"center": 40.0, "kind": "log"}},
    "fixed": {"law": "uniform without replacement, weights 1/s", "sample_size": "s = c (K - 1) d",
              "solve": "cholesky (exact)", "armijo_c1": _bp_ssn.C1, "backtracking": _bp_ssn.SHRINK,
              "max_trials": _bp_ssn.MAX_TRIALS, "unit_initial_step": True, "kd_max": _bp_ssn.KD_MAX},
    "default": lambda prob: {"c": 200.0},
    "source": "Roosta-Khorasani, Mahoney, Sub-sampled Newton methods I: globally convergent algorithms, "
              "arXiv:1601.04737v3: eq. (8) page 8, (11a)-(11c) and Algorithm 1 page 10, Theorem 2 page 11 (rendered "
              "pages read); default size from Xu et al., arXiv:1607.00559v2, Figure 3 page 18",
    "needs_dense": True,
    "role": "published",
}


def run(prob, cfg, seed, rec):
    return _bp_ssn.ssn_loop(prob, rec, seed, "uniform", float(cfg["c"]))
