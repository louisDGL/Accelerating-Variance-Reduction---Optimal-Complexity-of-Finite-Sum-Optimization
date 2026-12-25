"""Engine of bp_ssn_unit and bp_ssn_unit_c20 (role published): the sub-sampled Newton method with non-uniform sampling exactly as Algorithm 1, page 7, of
Xu, Yang, Roosta-Khorasani, Re, Mahoney, arXiv:1607.00559v2, prints it: at every iteration a full gradient, a sub-sampled Hessian, the step
w+ = w - H~^(-1) g with UNIT length; NO line search. Start 0 (page 16; its footnote 10: 0 is a point from which Newton's method converges with a unit step
on the authors' data, which is not guaranteed elsewhere: the method can diverge, and does on some of our problems).

Difference from _bp_ssn.py (bp_ssn_bns): that engine wraps the same Hessians in the Armijo search of another paper (arXiv:1601.04737v3), which the first
paper only suggests as an initial phase (footnote 3, page 8). The search evaluates F at the new point before accepting it: the iterate after k accepted unit
steps has then cost k + 1 passes. Here it has cost k. Sampling law (block norm squares, eq. (9) page 8, independent draws q_i = min(s p_i, 1), weights 1/q_i),
softmax form, sample size s = c (K - 1) d, random numbers, Hessian assembly and its charge: the functions of _bp_ssn.py, unchanged.

CHARGES. Per iteration one pass (full residuals at the current point) and K (K - 1)/2 |I|/n matrix passes. No other access to the data: no full pass is
charged that Algorithm 1 does not need (its line 10 computes the full gradient at every iterate, the start included). The sampling probabilities come from
the residuals of that pass and from the row norms (feature_stats, free for every method). Cholesky: seconds only.
CHOICES. Exact solve (the paper: conjugate gradients to 1e-6, page 16). K d > KD_MAX = 4096 is refused, as in _bp_ssn.py. Dense data only.
A run whose numbers are no longer finite is ended by the harness as diverged."""
import os
import sys

import numpy as np
import scipy.linalg as sla

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bp_ssn  # noqa: E402

KD_MAX = _bp_ssn.KD_MAX


def unit_loop(prob, rec, seed, c, law="bns"):
    n, K, d, lam = prob.n, prob.K, prob.d, prob.lam
    W = np.zeros((K, d))
    if prob.sparse or K * d > KD_MAX:
        rec.note_memory(0)
        return W
    s = max(1, int(np.ceil(c * (K - 1) * d)))
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
    rows_sq = prob.feature_stats()[0]
    rec.note_memory(n * K + (K * d) ** 2 + 3 * K * d + n)
    while not rec.stop and rec.room(n):
        R = prob.full_residuals(W)
        G = prob.full_backproject(R) / n + lam * W
        idx, w = _bp_ssn.draw_rows(prob, prob.probabilities(R), law, s, rng, rows_sq)
        H = _bp_ssn.sampled_hessian(prob, prob.probabilities(R), idx, w)
        cf = sla.cho_factor(H, lower=True, overwrite_a=True, check_finite=True)
        W = W - sla.cho_solve(cf, G.ravel(), check_finite=False).reshape(K, d)
        rec.after_update(W)
    return W
