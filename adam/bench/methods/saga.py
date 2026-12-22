"""Minibatch SAGA with a constant step (Defazio, Bach, Lacoste-Julien 2014), the loop of adam/experiments/n3_mnist.py
(family "SAGA"): W <- W - lr * omega, omega the table estimator of core.saga_run.

Default rule (protocol, Section 6, item 1): lr = 1/(3 L_b), with the expected-smoothness constant of b-nice sampling
    L_b = n (b - 1) / (b (n - 1)) * L  +  (n - b) / (b (n - 1)) * L_max
(Gower, Loizou, Qian, Sailanbayev, Shulgin, Richtarik, "SGD: General Analysis and Improved Rates", arXiv:1901.09401,
Proposition 3.8 (iv), equation (24), read on the rendered page 6 of the arXiv PDF). There L is the smoothness constant
of the whole objective and L_max = max_i L_i; it is NOT the mean of the L_i (the mean is a valid but looser upper
bound of L). For ridge softmax regression the Hessian of logsumexp is at most I/2, hence
    L_i = ||x_i||^2 / 2 + lam,       L = lambda_max(X^T X) / (2 n) + lam.
lambda_max is estimated by a power iteration on a uniform subsample of the rows (counted: see `smoothness`).
The factor 1/3 is the step 1/(3 L) of SAGA: Defazio, Bach, Lacoste-Julien, arXiv:1407.0202, Section 2, page 2 of
the arXiv PDF ("when this step size gamma = 1/(3L) is used, our algorithm automatically adapts to the level of strong
convexity"; there for one sample per step and f_i L-smooth). Read on the rendered page by the checker "sources" on
22 Dec 2026; the author of this file had not reopened it."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

POWER_ROWS, POWER_ITERS = 2048, 10


def smoothness(prob, variant="gower"):
    """(L_b, L, L_max, mean of the L_i). variant "gower": L from 10 power iterations on X_S^T X_S / |S| for a fixed
    uniform subsample S of min(n, 2048) rows, started at the column root mean squares (charged |S|/K gradients per
    iteration through prob.gram_matvec; a sample covariance overestimates lambda_max on average, an unconverged
    power iteration underestimates it). variant "mean": L replaced by the mean of the L_i (no power iteration)."""
    n, lam, b = prob.n, prob.lam, prob.b
    rows, cols = prob.feature_stats()
    Lmax = 0.5 * float(rows.max()) + lam
    Lbar = 0.5 * float(rows.mean()) + lam
    if variant == "mean":
        L = Lbar
    else:
        m = min(n, POWER_ROWS)
        idx = np.sort(np.random.default_rng(12345).choice(n, m, replace=False)) if m < n else None
        v = cols / np.linalg.norm(cols)
        top = 0.0
        for _ in range(POWER_ITERS):
            u = prob.gram_matvec(v, idx)
            top = float(np.linalg.norm(u))            # -> lambda_max(X_S^T X_S) as v converges
            v = u / top
        L = min(Lbar, 0.5 * top / m + lam)            # L <= mean of the L_i always holds
    Lb = n * (b - 1) / (b * (n - 1)) * L + (n - b) / (b * (n - 1)) * Lmax
    return Lb, L, Lmax, Lbar


def default(prob):
    return {"lr": 1.0 / (3.0 * smoothness(prob)[0])}


SPEC = {
    "name": "saga",
    # the search box is centred on the cheap version of the default (L replaced by the mean of the L_i)
    "hypers": {"lr": {"center": lambda prob: 1.0 / (3.0 * smoothness(prob, variant="mean")[0]), "kind": "log"}},
    "fixed": {"order": "iid"},                       # the batch size is prob.b (128 in the main tables)
    "default": default,
    "source": "Defazio, Bach, Lacoste-Julien 2014, arXiv:1407.0202 (SAGA, step 1/(3L): Section 2, page 2, read); default "
              "step 1/(3 L_b), L_b from "
              "Gower et al. 2019, arXiv:1901.09401, Proposition 3.8 (iv), eq. (24), page 6 of the arXiv PDF (read)",
    "needs_dense": False,
}


def step(state, W, omega, t, info):
    return info["cfg"]["lr"] * omega


def run(prob, cfg, seed, rec):
    return core.saga_run(prob, cfg, seed, rec, step, b=prob.b, order=SPEC["fixed"]["order"],
                         remean=cfg.get("remean", True))
