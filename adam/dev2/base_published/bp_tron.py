"""TRON, the trust region Newton method of LIBLINEAR (Lin, Weng, Keerthi, JMLR 9 (2008) 627-650, Algorithms 1 and 2),
role published, lineage base_published. LIBLINEAR's primal solver for L2-regularised logistic regression; completes
the roster's full-batch Newton family (newton_cg: line search, forcing min(0.5, sqrt ||g||); TRON: trust region,
fixed CG tolerance 0.1 ||g||).

Rendered pages read: 631, 632, 635 of the JMLR PDF; the radius rules inside the intervals (10), which the paper takes
from Lin and More (1999), are those of the authors' code (LIBLINEAR 1.94, tron.cpp, read as text). Formulas, the
scaling of Delta_0 and the charges: docstring of the engine (_bp_tron.py). Every function value and every
Hessian-vector product is one pass; no matrix pass.

No tuned hyperparameter: all constants at their published values (eta_0 = 1e-4, eta_1 = 0.25, eta_2 = 0.75,
sigma_1 = 0.25, sigma_2 = 0.5, sigma_3 = 4, xi = 0.1, Delta_0 = ||grad f(w_0)|| on the LIBLINEAR scaling). The tuned
track and the default track are the method as it is (deterministic: the seed is not used)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bp_tron  # noqa: E402

SPEC = {
    "name": "bp_tron",
    "hypers": {},
    "fixed": {"eta0": _bp_tron.ETA0, "eta1": _bp_tron.ETA1, "eta2": _bp_tron.ETA2, "sigma1": _bp_tron.SIGMA1,
              "sigma2": _bp_tron.SIGMA2, "sigma3": _bp_tron.SIGMA3, "xi": _bp_tron.XI,
              "delta0": "||grad F(W_0)|| / lam (= ||grad f(w_0)|| for f = 1/2 ||w||^2 + C sum loss, C = 1/(lam n))",
              "radius_rules": "LIBLINEAR 1.94 tron.cpp", "hessian": "full (one pass per product)"},
    "default": lambda prob: {},
    "source": "Lin, Weng, Keerthi, Trust region Newton method for large-scale logistic regression, JMLR 9 (2008): "
              "Algorithm 1, (8)-(10) p. 631, Algorithm 2, (12)-(13) p. 632, constants p. 635 (rendered pages read); "
              "radius rules of LIBLINEAR 1.94 tron.cpp (read as text)",
    "needs_dense": False,
    "role": "published",
}


def run(prob, cfg, seed, rec):
    return _bp_tron.tron_loop(prob, rec, seed)
