"""Loopless Katyusha in the feature-covariance metric with the residuals of the reference point stored: the iteration
of lkatyusha_cov.py (same estimator, same random numbers, same rules for delta and mu, same iterates up to rounding),
charged b gradients per update instead of 2b.

Why this file exists (orchestrator, 22 Dec 2026, before any candidate ran on a held-out dataset): see lsvrg_sr.py. The
checker of the added baselines estimated from stored iterates that lkatyusha_cov would need 23.2 instead of 34.4
median passes to 1e-6 on MNIST with this accounting (derived, development data). Study baseline, like its parent.

Tuned: L, same box as lkatyusha_cov.py. No default rule. Dense data only."""
import importlib.util
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "bench_lkatyusha_cov", os.path.join(os.path.dirname(os.path.abspath(__file__)), "lkatyusha_cov.py"))
parent = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(parent)

SPEC = {
    "name": "lkatyusha_cov_sr",
    "hypers": {"L": dict(parent.SPEC["hypers"]["L"])},
    "fixed": dict(parent.SPEC["fixed"], reference_residuals="stored (n K floats)"),
    "default": None,
    "source": parent.SPEC["source"] + "; same iteration as lkatyusha_cov.py with the residuals of the reference point "
              "kept (n K floats) instead of recomputed: b gradients per update instead of 2b",
    "needs_dense": True,
    "role": "study-baseline",
}


def run(prob, cfg, seed, rec):
    n, K, d, lam, b = prob.n, prob.K, prob.d, prob.lam, prob.b
    L = float(cfg["L"])
    delta = float(cfg["delta"]) if "delta" in cfg else parent.delta_rule(prob)
    Sigma = prob.weighted_gram() / n                    # one matrix pass (charged by the primitive)
    h, V = np.linalg.eigh(Sigma)
    h = np.maximum(h, 0.0)
    del Sigma
    M = (V * (1.0 / (h + delta))) @ V.T                 # (Sigma + delta I)^-1
    mu = lam / (float(h.min()) + delta)                 # the rule of lkatyusha_cov.py
    p = b / n
    sigma = mu / L
    theta2 = parent.SPEC["fixed"]["theta2"]
    theta1 = min(math.sqrt(2.0 * sigma / (3.0 * p)), 0.5)
    eta = theta2 / ((1.0 + theta2) * theta1)
    coin = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])   # [0] drives the batches
    stream = core.batches(prob, seed, b, parent.SPEC["fixed"]["order"])
    y = np.zeros((K, d))
    z = y.copy()
    w = y.copy()
    Rw = prob.full_residuals(w)                         # residuals at the reference point, kept; charged n
    gw = prob.full_backproject(Rw) / n
    rec.note_memory(4 * K * d + d * d + n * K)          # z, w, the full gradient at w, x, the metric, the residuals
    while not rec.stop and rec.room(b):
        idx = next(stream)
        x = theta1 * z + theta2 * w + (1.0 - theta1 - theta2) * y
        Rx = prob.residuals(x, idx)
        g = prob.backproject(Rx - Rw[idx], idx) / len(idx) + gw + lam * x
        z_new = (eta * sigma * x + z - (eta / L) * (g @ M)) / (1.0 + eta * sigma)
        y_new = x + theta1 * (z_new - z)
        renew = coin.random() < p
        if renew:
            w = y
        y, z = y_new, z_new
        rec.after_update(y)
        if renew and not rec.stop:
            if not rec.room(n):
                break
            Rw = prob.full_residuals(w)
            gw = prob.full_backproject(Rw) / n
    return y
