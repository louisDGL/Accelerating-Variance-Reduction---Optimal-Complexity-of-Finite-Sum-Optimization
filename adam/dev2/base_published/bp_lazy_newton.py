"""Regularized Newton with Lazy Hessians (Doikov, Chayti, Jaggi, ICML 2023, arXiv:2212.00781v3, Algorithm 2, page 6),
full gradients, the exact Hessian recomputed every m iterations, the gradient regularization
lambda_k = sqrt(M ||g_k||_*) in the norm of B = A^T A + delta I that the paper recommends for generalized linear models
(page 5) and uses in its experiments (eq. (31), page 8). Role published (lineage base_published, added under
Amendment 4 A4.6 and Amendment 6 A6.2 of the protocol). Engine, sources and charges: _bp_lazy.py.

Tuned hyperparameters (two): M (regularization constant; box centred on the paper's experimental value M = 1, page 8,
ratio 4: coarse 0.125, 0.5, 2, 8) and m (snapshot period; box centred on 3, ratio 3: coarse 1, 3, 9, rounded to an
integer >= 1; m = 1 is the gradient-regularized Newton method with a Hessian at every step). Default rule: M = 1 and
m = (K - 1) d, the paper's experimental M and its "optimal choice" m = d of Corollary 3.6, page 5 (also the best
frequency of its experiments, page 8), with d read as the dimension of the gauge subspace (= d for K = 2).
Fixed: B = I_K (x) (X^T X/n + lam I) (delta = lam, our rule), no line search (Algorithm 2 has none), KD_MAX = 4096
(MNIST not attempted). Dense data only."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bp_lazy  # noqa: E402

SPEC = {
    "name": "bp_lazy_newton",
    "hypers": {"M": {"center": 1.0, "kind": "log"},
               "m": {"center": 3.0, "kind": "log", "ratio": 3.0}},
    "fixed": {"B": "I_K (x) (X^T X / n + lam I), one matrix pass", "hessian": "exact at the snapshot (K(K-1)/2 "
              "matrix passes)", "snapshot": "pi(k) = k - k mod m", "line_search": "none", "m_rounded": True,
              "kd_max": _bp_lazy.KD_MAX},
    "default": lambda prob: {"M": 1.0, "m": float((prob.K - 1) * prob.d)},
    "source": "Doikov, Chayti, Jaggi, Second-order optimization with lazy Hessians, ICML 2023, arXiv:2212.00781v3: "
              "Algorithm 2 (page 6), pi(k) eq. (10) (page 4), norm eq. (2) (page 3), B = A^T A for GLMs (page 5), "
              "Corollary 3.6 m = d (page 5), eq. (20) (page 6), Section 6.1 factorization (page 7), experiments "
              "M = 1, B eq. (31) (page 8) (rendered pages read)",
    "needs_dense": True,
    "role": "published",
}


def run(prob, cfg, seed, rec):
    m = max(1, int(round(float(cfg["m"]))))
    return _bp_lazy.lazy_loop(prob, rec, float(cfg["M"]), m)
