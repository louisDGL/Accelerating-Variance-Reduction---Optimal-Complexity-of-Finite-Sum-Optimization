"""Minibatch SGD on F with the step schedule fixed by the protocol (Section 6, item 12: "tuned schedules", the 1e-3
target only):
    W <- W - lr_t g_B(W),   g_B = minibatch gradient of F (data term on the batch + lam W),
    lr_t = lr_0 / (1 + t / t_0),   t = updates already made,  t_0 = n / b updates (one pass),
on the common batch stream core.batches (size prob.b). No momentum, no variance reduction.

Tuned: lr_0, box centred on the cheap version of SAGA's default step 1/(3 L_b) (saga.py: L replaced by the mean of the
L_i = ||x_i||^2/2 + lam; free statistics). No published default for this schedule: default None.
Source: the textbook method (Robbins and Monro 1951; not reopened here, as no formula of it is used beyond the update
above); the schedule is the protocol's."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402


def center(prob):
    """1/(3 L_b), L_b = n(b-1)/(b(n-1)) Lbar + (n-b)/(b(n-1)) Lmax with Lbar the mean of the L_i (as saga.py's centre)."""
    n, b, lam = prob.n, prob.b, prob.lam
    rows = prob.feature_stats()[0]
    Lmax, Lbar = 0.5 * float(rows.max()) + lam, 0.5 * float(rows.mean()) + lam
    return 1.0 / (3.0 * (n * (b - 1) / (b * (n - 1)) * Lbar + (n - b) / (b * (n - 1)) * Lmax))


SPEC = {
    "name": "sgd",
    "hypers": {"lr": {"center": center, "kind": "log"}},
    "fixed": {"schedule": "lr_0 / (1 + t / t_0), t_0 = n/b updates", "order": "iid"},
    "default": None,
    "source": "plain minibatch SGD (Robbins and Monro 1951, not reopened: no formula beyond the update is used); "
              "schedule lr_0/(1 + t/t_0) with t_0 one pass fixed by the benchmark protocol (Section 6, item 12)",
    "needs_dense": False,
    "targets": [1e-3],
}


def run(prob, cfg, seed, rec):
    n, b, lam = prob.n, prob.b, prob.lam
    lr0, t0 = float(cfg["lr"]), n / b
    W = np.zeros((prob.K, prob.d))
    stream = core.batches(prob, seed, b)
    t = 0
    while not rec.stop and rec.room(b):
        idx = next(stream)
        g = prob.backproject(prob.residuals(W, idx), idx) / len(idx) + lam * W
        W -= (lr0 / (1.0 + t / t0)) * g
        t += 1
        rec.after_update(W)
    return W
