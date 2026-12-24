"""NIM (Rodomanov, Kropotov, ICML 2016), role published, with the SECOND start of Section 4.1, page 5: "perform n - 1 iterations of any other incremental
method (such as SGD) from x_0 to obtain the points x_1, ..., x_{n-1} and build up the quantities H, u and g during the process". Pass 1: minibatch SGD with the
constant step gam 4 / mean |x|^2 (4 / |x|^2 is 1 / the smoothness of a row for two classes), every row computed once; then the unit step, cyclic order. One tuned
number: gam (the paper leaves it free). Default gam = 1. Engine _bp_nim2.py; charges as bp_nim."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bp_nim2  # noqa: E402

SPEC = {
    "name": "bp_nim_sgd",
    "hypers": {"gam": {"center": 1.0, "kind": "log"}},
    "fixed": {"init": "sgd", "alpha": 1.0, "order": "cyclic over one random permutation", "solve": "Cholesky (exact)", "kd_max": _bp_nim2.KD_MAX},
    "default": lambda prob: {"gam": 1.0},
    "source": "Rodomanov, Kropotov, A Superlinearly-Convergent Proximal Newton-Type Method for the Optimization of Finite Sums, ICML 2016, PMLR 48: "
              "Algorithm 1 p. 4, Section 4.1 p. 5 (rendered pages read by audit_integ)",
    "needs_dense": True,
    "role": "published",
}


def run(prob, cfg, seed, rec):
    return _bp_nim2.run(prob, {"init": "sgd", "gam": float(cfg["gam"])}, seed, rec)
