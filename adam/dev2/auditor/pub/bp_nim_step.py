"""NIM, the Newton-type incremental method (Rodomanov, Kropotov, ICML 2016), role published, with its step length alpha
(input "alpha > 0: step length" of Algorithm 1, page 4; alpha_k in (0, 1], page 2) tuned by the registered procedure.
Box (kind log): coarse values 1, 1/4, 1/16, ... (centre 1/8; the coarse value above 1 is clipped to 1). Default rule:
alpha = 1, the paper's experiments (= bp_nim). Everything else is in the docstring of _bp_nim.py."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bp_nim  # noqa: E402

SPEC = {
    "name": "bp_nim_step",
    "hypers": {"alpha": {"center": 0.125, "kind": "log"}},
    "fixed": {"alpha_max": 1.0, "order": "cyclic over one random permutation", "solve": "Cholesky (exact)",
              "kd_max": _bp_nim.KD_MAX},
    "default": lambda prob: {"alpha": 1.0},
    "source": "Rodomanov, Kropotov, A Superlinearly-Convergent Proximal Newton-Type Method for the Optimization of "
              "Finite Sums, ICML 2016, PMLR 48: model (3)-(4) p. 2, (5)-(7) p. 3, Algorithm 1 p. 4, Sections 4.1 to 4.3 "
              "p. 5, experiments p. 6 (rendered pages read)",
    "needs_dense": True,
    "role": "published",
}


def run(prob, cfg, seed, rec):
    return _bp_nim.nim_loop(prob, rec, seed, min(float(cfg["alpha"]), 1.0), "cyc")
