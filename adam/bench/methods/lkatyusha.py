"""Minibatch loopless Katyusha (L-Katyusha) of Kovalev, Horvath and Richtarik, tuned on its smoothness estimate L with
the strong-convexity constant mu = lam known (as the task prescribes).

Source: D. Kovalev, S. Horvath, P. Richtarik, "Don't jump through hoops and remove those loops: SVRG and Katyusha are
better without the outer loop", ALT 2020; arXiv:1901.08689v2. Read on the rendered pages of the arXiv PDF
(pdftoppm -r 110):
- Algorithm 2, page 5: parameters theta_1, theta_2, p; y^0 = w^0 = z^0, eta = theta_2 / ((1 + theta_2) theta_1),
  sigma = mu / L; at each step
      x^k     = theta_1 z^k + theta_2 w^k + (1 - theta_1 - theta_2) y^k
      g^k     = grad f_i(x^k) - grad f_i(w^k) + grad f(w^k)
      z^{k+1} = (eta sigma x^k + z^k - (eta / L) g^k) / (1 + eta sigma)
      y^{k+1} = x^k + theta_1 (z^{k+1} - z^k)
      w^{k+1} = y^k with probability p, w^k otherwise (y^k: the point BEFORE the step).
- Theorem 4.6, page 6: theta_1 = min(sqrt(2 sigma n / 3), 1/2), theta_2 = 1/2, p = 1/n; Section 5 (page 7): the
  experiments use these values.

Minibatch version (not in the source, which samples one index): an independent batch of b distinct indices
(core.batches), p = b/n, and theta_1 = min(sqrt(2 sigma / (3 p)), 1/2), i.e. the theorem's value written with
n = 1/p; L is the smoothness constant of the minibatch estimator: the default is L_b of Gower et al. 2019 (saga.py,
counted power iteration), equal to max_i L_i for b = 1. Costs: 2b gradients per step, n per reference update.
Tuned track: L only (it sets sigma, theta_1, eta and the step eta/L together), mu = lam. cfg["mu"], if present,
overrides mu (not used by the benchmark). Tried and not kept (22 Dec 2026, on the held-out phishing and pendigits,
hence not usable to design a variant): tuning (L, mu) on the 4 x 3 grid of the harness with mu centred on lam did not
reach 1e-6 on phishing either and was worse on pendigits; a single-seed scan found 1e-6 in 42 passes on phishing at
(L, mu) = (0.59, 16 lam), outside that grid (lam is only a lower bound of the strong convexity of F).
Default track: L = L_b, mu = lam.
The recorded iterate is y^k (the output point of Katyusha-type methods; f(y^k) enters the Lyapunov function of the
source, eq. (13), page 5).
"""
import importlib.util
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "bench_classic_saga", os.path.join(os.path.dirname(os.path.abspath(__file__)), "saga.py"))
saga = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(saga)


def default(prob):
    return {"L": saga.smoothness(prob)[0]}


SPEC = {
    "name": "lkatyusha",
    # the box is centred on L_b with L replaced by the mean of the L_i (cheap, no counted work)
    "hypers": {"L": {"center": lambda prob: saga.smoothness(prob, variant="mean")[0], "kind": "log"}},
    "fixed": {"order": "iid", "p": "b/n", "theta2": 0.5, "theta1": "min(sqrt(2 sigma/(3p)), 1/2)", "mu": "lam"},
    "default": default,
    "source": "Kovalev, Horvath, Richtarik, ALT 2020, arXiv:1901.08689v2: Algorithm 2 (page 5), Theorem 4.6 "
              "(theta_1, theta_2 = 1/2, p = 1/n, page 6), experiments with these values (page 7); read on the "
              "rendered PDF pages. Minibatch constant L_b: Gower et al. 2019, arXiv:1901.09401 (see saga.py)",
    "needs_dense": False,
}


def full_loss_gradient(prob, W):
    """Gradient of the data term at W, charged n."""
    return prob.full_backproject(prob.full_residuals(W)) / prob.n


def run(prob, cfg, seed, rec):
    n, K, d, lam, b = prob.n, prob.K, prob.d, prob.lam, prob.b
    L = float(cfg["L"])
    p = b / n
    sigma = float(cfg.get("mu", lam)) / L               # sigma = mu / L
    theta2 = SPEC["fixed"]["theta2"]
    theta1 = min(math.sqrt(2.0 * sigma / (3.0 * p)), 0.5)
    eta = theta2 / ((1.0 + theta2) * theta1)
    coin = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])   # [0] drives the batches
    stream = core.batches(prob, seed, b, SPEC["fixed"]["order"])
    y = np.zeros((K, d))
    z = y.copy()
    w = y.copy()
    gw = full_loss_gradient(prob, w)
    rec.note_memory(4 * K * d)                          # z, w, the full gradient at w, and x (y is the iterate)
    while not rec.stop and rec.room(2 * b):
        idx = next(stream)
        x = theta1 * z + theta2 * w + (1.0 - theta1 - theta2) * y
        Rx = prob.residuals(x, idx)
        Rw = prob.residuals(w, idx)
        g = prob.backproject(Rx - Rw, idx) / len(idx) + gw + lam * x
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
            gw = full_loss_gradient(prob, w)
    return y
