"""Loopless Katyusha with the residuals of the reference point stored and its strong-convexity constant tuned: the
iteration of lkatyusha.py (same estimator, same random numbers, same iterates up to rounding at equal L and mu),
charged b gradients per update instead of 2b.

Why this file exists (orchestrator, 22 Dec 2026, before any candidate ran on a held-out dataset): see lsvrg_sr.py
(the residuals at the reference point are kept, n K floats, instead of recomputed) and lkatyusha_mu.py (mu = lam is
only a lower bound of the strong convexity). This is the strongest form of the accelerated baseline that the study
could assemble; the published form (lkatyusha.py) and the form with mu tuned (lkatyusha_mu.py) are run as well, and
each counts as a method to beat. Not a form printed in the source; its memory is reported.

Tuned: L (same centre as lkatyusha.py) and mu = mu_mult * lam (mu_mult centred on 16, as lkatyusha_mu.py). No default
rule."""
import importlib.util
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "bench_lkatyusha", os.path.join(os.path.dirname(os.path.abspath(__file__)), "lkatyusha.py"))
lkatyusha = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lkatyusha)

SPEC = {
    "name": "lkatyusha_sr",
    "hypers": {"L": dict(lkatyusha.SPEC["hypers"]["L"]),
               "mu_mult": {"center": 16.0, "kind": "log"}},
    "fixed": dict(lkatyusha.SPEC["fixed"], mu="mu_mult * lam (tuned)", reference_residuals="stored (n K floats)"),
    "default": None,
    "source": lkatyusha.SPEC["source"] + "; same iteration as lkatyusha.py with the strong-convexity constant tuned "
              "(mu = mu_mult * lam) and the residuals of the reference point kept (n K floats) instead of "
              "recomputed: b gradients per update instead of 2b (implementation variant of the study, in the "
              "baseline's favour)",
    "needs_dense": False,
}


def run(prob, cfg, seed, rec):
    n, K, d, lam, b = prob.n, prob.K, prob.d, prob.lam, prob.b
    L = float(cfg["L"])
    mu = float(cfg["mu_mult"]) * lam
    p = b / n
    sigma = mu / L
    theta2 = lkatyusha.SPEC["fixed"]["theta2"]
    theta1 = min(math.sqrt(2.0 * sigma / (3.0 * p)), 0.5)
    eta = theta2 / ((1.0 + theta2) * theta1)
    coin = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])   # [0] drives the batches
    stream = core.batches(prob, seed, b, lkatyusha.SPEC["fixed"]["order"])
    y = np.zeros((K, d))
    z = y.copy()
    w = y.copy()
    Rw = prob.full_residuals(w)                         # residuals at the reference point, kept; charged n
    gw = prob.full_backproject(Rw) / n
    rec.note_memory(4 * K * d + n * K)                  # z, w, the full gradient at w, x, and the stored residuals
    while not rec.stop and rec.room(b):
        idx = next(stream)
        x = theta1 * z + theta2 * w + (1.0 - theta1 - theta2) * y
        Rx = prob.residuals(x, idx)
        g = prob.backproject(Rx - Rw[idx], idx) / len(idx) + gw + lam * x
        z_new = (eta * sigma * x + z - (eta / L) * g) / (1.0 + eta * sigma)
        y_new = x + theta1 * (z_new - z)
        renew = coin.random() < p
        if renew:
            w = y                                       # w^{k+1} = y^k (y is rebound below, never modified in place)
        y, z = y_new, z_new
        rec.after_update(y)
        if renew and not rec.stop:
            if not rec.room(n):
                break
            Rw = prob.full_residuals(w)
            gw = prob.full_backproject(Rw) / n
    return y
