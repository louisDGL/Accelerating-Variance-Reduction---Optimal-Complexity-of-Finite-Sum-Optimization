"""NIM (Rodomanov, Kropotov, ICML 2016) with the inexact inner solver of its authors' public code, unit step, the batch of the cell (128; the paper's best for
this problem is 100, page 7). Role published, no tuned hyperparameter. Differs from bp_nim.py by the inner solver only. See _bp_nim_pub.py."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bp_nim_pub  # noqa: E402

SPEC = {
    "name": "bp_nim_pub",
    "hypers": {},
    "fixed": {"batch": "prob.b", "alpha": 1.0, "order": "cyclic over one random permutation", "start": "empty (self-init)",
              "solve": "conjugate gradients, warm start, sup norm of the residual <= 1 in pass 1, then min(1, sqrt(s)) s", "kd_max": _bp_nim_pub.KD_MAX},
    "default": lambda prob: {},
    "source": "Rodomanov, Kropotov, A Superlinearly-Convergent Proximal Newton-Type Method for the Optimization of Finite Sums, ICML 2016, PMLR 48: (6), (7), (9) "
              "p. 3, Algorithm 1 p. 4, Sections 4.1 to 4.3 p. 5, experiments p. 6 and 7 (rendered pages read); inner solver and its tolerance: the authors' public "
              "code arodomanov/nim_icml16_code, optim.cc (read as text)",
    "needs_dense": True,
    "role": "published",
}


def run(prob, cfg, seed, rec):
    return _bp_nim_pub.nim_pub_loop(prob, rec, seed, int(prob.b))
