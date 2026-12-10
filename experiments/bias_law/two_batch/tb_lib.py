"""Shared helpers of the two-batch study: the finite-sum instance of the paper's Figure 3, a fast polar factor for
stacks of 2 x d matrices, and the per-step directions that are compared.

Directions, from one draw of 2b samples split in two halves (G1, G2 the half-batch gradients, Gm their mean):
    muon_b     polar(G1)                                   b gradients,  1 polar factor
    muon_2b    polar(Gm)                                   2b gradients, 1 polar factor
    R1         sqrt(2) polar(Gm) - polar(G1)               2b gradients, 2 polar factors   (the step as first stated)
    R2         sqrt(2) polar(Gm) - (polar(G1) + polar(G2))/2     2b gradients, 3 polar factors (same mean field)
    naive      2 polar(Gm) - polar(G1)                     control with the Richardson weight 2
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "muon", "theory_checks"))
from make_paper_figures import ls_problem, weighted_lad, length, polar_stack  # noqa: E402  (the paper's own functions)

SQ2 = float(np.sqrt(2.0))
NOTABLE = ("muon_b", "muon_2b", "R1", "R2", "naive")
COST = {  # gradients per step (in units of b), polar factors per step, memory beyond the iterate
    "muon_b": (1, 1, "none"), "muon_2b": (2, 1, "none"), "R1": (2, 2, "none"), "R2": (2, 3, "none"),
    "naive": (2, 2, "none"), "saga_muon_fixed": (1, 1, "n x K table"), "saga_muon_nuc": (1, 1, "n x K table"),
    "saga_euclid": (1, 0, "n x K table")}


def polar2(M, rank_one=False):
    """Polar factor of every matrix of a stack (..., 2, d). Rank two: (M M^T)^(-1/2) M with the closed-form inverse
    square root of a 2 x 2 matrix; ill-conditioned or zero matrices go through the paper's SVD routine.
    rank_one=True: the matrices are known to have rank one (a single-sample gradient r x^T), polar = M / ||M||_F."""
    u, v = M[..., 0, :], M[..., 1, :]
    a = (u * u).sum(-1); f = (v * v).sum(-1)
    if rank_one:
        return M / np.sqrt(a + f)[..., None, None]
    e = (u * v).sum(-1)
    s = np.sqrt(np.maximum(a * f - e * e, 0.0))
    t = np.sqrt(a + f + 2.0 * s)
    with np.errstate(divide="ignore", invalid="ignore"):
        P = np.empty_like(M)
        P[..., 0, :] = (f + s)[..., None] * u - e[..., None] * v
        P[..., 1, :] = (a + s)[..., None] * v - e[..., None] * u
        P /= (s * t)[..., None, None]
    bad = ~(s > 1e-6 * (a + f))
    if bad.any():
        P[bad] = polar_stack(M[bad])
    return P


def direction(method, G1, G2, b):
    """The step direction of a method without a table, from the two half-batch gradients (stacks (..., 2, d))."""
    one = (b == 1)                                    # a half-batch of one sample has a rank-one gradient
    if method == "muon_b":
        return polar2(G1, one)
    Pm = polar2(0.5 * (G1 + G2))
    if method == "muon_2b":
        return Pm
    if method == "R1":
        return SQ2 * Pm - polar2(G1, one)
    if method == "R2":
        return SQ2 * Pm - 0.5 * (polar2(G1, one) + polar2(G2, one))
    if method == "naive":
        return 2.0 * Pm - polar2(G1, one)
    raise ValueError(method)


def nuc_stack(M):
    return np.linalg.svd(M, compute_uv=False).sum(-1)


def distinct_batches(rng, n, shape):
    """Index array of the given shape (chains, b) whose rows have distinct entries (uniform without replacement)."""
    B = rng.integers(0, n, shape)
    if shape[1] == 1:
        return B
    while True:
        Bs = np.sort(B, axis=1)
        dup = (Bs[:, 1:] == Bs[:, :-1]).any(axis=1)
        if not dup.any():
            return B
        B[dup] = rng.integers(0, n, (int(dup.sum()), shape[1]))
