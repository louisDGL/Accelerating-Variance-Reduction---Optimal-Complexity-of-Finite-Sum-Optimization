"""Mini-batch SDCA for L2-regularised logistic regression (Takac, Richtarik, Srebro, "Distributed mini-batch SDCA",
arXiv:1507.08322v1, 2015: the update (2), Algorithm 1, the safe weights of page 5), role published, lineage
base_published: the dual method of LIBLINEAR's -s 7 solver (Yu, Huang, Lin 2011) at the protocol's batch size b.
Binary problems only (K = 2).

Rendered pages read: 3, 4, 5 of the arXiv PDF (and, for the one-dimensional solver, pages 7, 13 of Yu, Huang, Lin).
Everything (the derivation, the charges, the estimate of the safe weights) is in the docstring of _bp_mbsdca.py.

One tuned hyperparameter: beta, the factor of the weights v_i = beta ||x_i||^2 of the update (2) (kind log, box of
the protocol centred on the paper's safe value beta_ESO = 1 + (b - 1)(n sigma^2 - 1)/max(1, n - 1), n sigma^2
estimated by power iteration). Default track: beta_ESO (its estimate charged to the run). Fixed: the batches are
the harness's random reshuffling (the one deviation from the paper's independent subsets; see the engine), the
one-dimensional problems solved to |g'| < 1e-8, LIBLINEAR's alpha_init and Algorithm 4 constants."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bp_mbsdca  # noqa: E402

SPEC = {
    "name": "bp_mbsdca",
    "hypers": {"beta": {"center": _bp_mbsdca.beta_eso, "kind": "log"}},
    "fixed": {"order": "rr (random reshuffling; the paper samples independent subsets)",
              "inner_tol": _bp_mbsdca.INNER_EPS, "max_inner": _bp_mbsdca.MAX_INNER, "xi": _bp_mbsdca.XI,
              "alpha_init": "min(1e-3 C, 1e-8)",
              "nsigma2_estimate": "10 power iterations, 2048-row subsample (seed 12345), times n/m",
              "binary_only": True},
    "default": lambda prob: {"beta": _bp_mbsdca.beta_eso(prob)},
    "source": "Takac, Richtarik, Srebro, Distributed mini-batch SDCA, arXiv:1507.08322v1: (2) p. 3, Algorithm 1 p. 4, "
              "safe weights p. 5 (rendered pages read); one-dimensional solver: Yu, Huang, Lin, Machine Learning 85 "
              "(2011), (18) p. 7, Algorithm 4 p. 13 (rendered pages read), linear.cpp of LIBLINEAR (read as text)",
    "needs_dense": False,
    "role": "published",
}


def run(prob, cfg, seed, rec):
    return _bp_mbsdca.mbsdca_loop(prob, rec, seed, float(cfg["beta"]))
