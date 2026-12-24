"""NIM, the Newton-type incremental method (Rodomanov, Kropotov, ICML 2016), role published. No tuned hyperparameter:
unit step and cyclic order, as in the paper's experiments. Everything is in the docstring of _bp_nim.py."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bp_nim  # noqa: E402

SPEC = {
    "name": "bp_nim",
    "hypers": {},
    "fixed": {"alpha": 1.0, "order": "cyclic over one random permutation", "solve": "Cholesky (exact)",
              "kd_max": _bp_nim.KD_MAX},
    "default": lambda prob: {},
    "source": "Rodomanov, Kropotov, A Superlinearly-Convergent Proximal Newton-Type Method for the Optimization of "
              "Finite Sums, ICML 2016, PMLR 48: model (3)-(4) p. 2, (5)-(7) p. 3, Algorithm 1 p. 4, Sections 4.1 to 4.3 "
              "p. 5, experiments p. 6 (rendered pages read)",
    "needs_dense": True,
    "role": "published",
}


def run(prob, cfg, seed, rec):
    return _bp_nim.nim_loop(prob, rec, seed, 1.0, "cyc")
