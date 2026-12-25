"""Adam (Kingma and Ba, arXiv:1412.6980v9, Algorithm 1) with a geometric cooldown lr_t = lr0 q^(passes made), on the batches of one
fresh random order per pass (what training loops do). Two tuned hyperparameters: lr0 and q. Stress test of ct_adam10."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

SPEC = {"name": "adam_cool", "hypers": {"lr": {"center": 1e-2, "kind": "log"}, "q": {"center": 0.85, "kind": "log"}},
        "fixed": {"beta1": 0.9, "beta2": 0.999, "eps": 1e-8, "order": "rr"}, "default": lambda prob: {"lr": 1e-2, "q": 0.85},
        "source": "Kingma and Ba, arXiv:1412.6980v9, Algorithm 1; geometric cooldown added here", "needs_dense": False}


def run(prob, cfg, seed, rec):
    n, b, lam, lr0, q = prob.n, prob.b, prob.lam, float(cfg["lr"]), float(cfg["q"])
    W = np.zeros((prob.K, prob.d))
    m, v, t, seen = np.zeros_like(W), np.zeros_like(W), 0, 0
    rec.note_memory(2 * W.size)
    stream = core.batches(prob, seed, b, "rr")
    while not rec.stop and rec.room(b):
        idx = next(stream)
        g = prob.backproject(prob.residuals(W, idx), idx) / len(idx) + lam * W
        lr = lr0 * q ** (seen / n)
        t += 1
        seen += len(idx)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        W -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        rec.after_update(W)
    return W
