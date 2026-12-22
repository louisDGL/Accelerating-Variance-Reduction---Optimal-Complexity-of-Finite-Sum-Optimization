"""Minibatch Adam (Kingma and Ba, "Adam: A Method for Stochastic Optimization", arXiv:1412.6980v9, Algorithm 1, read on
the rendered page 2: m, v exponential averages of the stochastic gradient and of its square, bias corrections
1/(1 - beta^t), theta <- theta - alpha mhat / (sqrt(vhat) + eps), defaults beta1 = 0.9, beta2 = 0.999, eps = 1e-8,
alpha = 0.001), on the minibatch gradient of F (batches of the common stream core.batches, size prob.b), with the
step schedule fixed by the protocol (Section 6, item 12: "tuned schedules", the 1e-3 target only):
    alpha_t = lr_0 / (1 + t / t_0),     t = updates already made,  t_0 = n / b updates (one pass).
No variance reduction, no gauge projection.

Tuned: lr_0, box centred on Adam's default alpha = 1e-3. Default: lr_0 = 1e-3 (the published default step, used as the
initial value of the protocol's schedule)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

BETA1, BETA2, EPS = 0.9, 0.999, 1e-8

SPEC = {
    "name": "adam",
    "hypers": {"lr": {"center": 1e-3, "kind": "log"}},
    "fixed": {"beta1": BETA1, "beta2": BETA2, "eps": EPS, "schedule": "lr_0 / (1 + t / t_0), t_0 = n/b updates",
              "order": "iid"},
    "default": lambda prob: {"lr": 1e-3},
    "source": "Kingma and Ba, arXiv:1412.6980v9, Algorithm 1 and its default settings, page 2 (read); schedule "
              "lr_0/(1 + t/t_0) with t_0 one pass fixed by the benchmark protocol (Section 6, item 12)",
    "needs_dense": False,
    "targets": [1e-3],
}


def run(prob, cfg, seed, rec):
    n, b, lam = prob.n, prob.b, prob.lam
    lr0, t0 = float(cfg["lr"]), n / b
    W = np.zeros((prob.K, prob.d))
    m, v = np.zeros_like(W), np.zeros_like(W)
    rec.note_memory(2 * W.size)
    stream = core.batches(prob, seed, b)
    t = 0
    while not rec.stop and rec.room(b):
        idx = next(stream)
        g = prob.backproject(prob.residuals(W, idx), idx) / len(idx) + lam * W
        lr = lr0 / (1.0 + t / t0)
        t += 1
        m *= BETA1
        m += (1 - BETA1) * g
        v *= BETA2
        v += (1 - BETA2) * g * g
        W -= lr * (m / (1 - BETA1 ** t)) / (np.sqrt(v / (1 - BETA2 ** t)) + EPS)
        rec.after_update(W)
    return W
