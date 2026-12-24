"""Sub-sampled Newton with UNIT steps and no line search, as Algorithm 1 of Xu et al. (arXiv:1607.00559v2, page 7) prints it (start 0 and unit step: footnote 10,
page 16; "Uniform" and "RNormSS" are two of its five compared methods). Same Hessians, same random numbers and same charges as _bp_ssn.py; the only difference is that no
function value is needed, so the iterate after k steps has cost k full gradients and not k + 1. cfg: law ("uniform", "bns"), c (rows per parameter)."""
import os
import sys

import numpy as np
import scipy.linalg as sla

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bp_ssn as E  # noqa: E402

SPEC = {"name": "ssn_unit", "hypers": {}, "fixed": {}, "default": lambda prob: {"law": "bns", "c": 20.0}, "needs_dense": True, "role": "published",
        "source": "Xu et al., arXiv:1607.00559v2, Algorithm 1 page 7"}


def run(prob, cfg, seed, rec):
    n, K, d, lam = prob.n, prob.K, prob.d, prob.lam
    law = cfg["law"]; s = max(1, int(np.ceil(float(cfg["c"]) * (K - 1) * d)))
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
    sq = prob.feature_stats()[0] if law == "bns" else None
    W = np.zeros((K, d)); rec.note_memory(n * K + (K * d) ** 2)
    while not rec.stop and rec.room(n):
        R = prob.full_residuals(W); G = prob.full_backproject(R) / n + lam * W
        P = prob.probabilities(R)
        idx, w = E.draw_rows(prob, P, law, s, rng, sq)
        H = E.sampled_hessian(prob, P, idx, w)
        W = W - sla.cho_solve(sla.cho_factor(H, lower=True, overwrite_a=True), G.ravel()).reshape(K, d)
        rec.after_update(W)
    return W
