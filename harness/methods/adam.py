"""Adam (Kingma and Ba 2015), one step for every task."""
import numpy as np

KNOBS = {"lr": 1e-2, "beta1": 0.9, "beta2": 0.999, "eps": 1e-8, "last": 1.0}      # last: the step at the end of the budget over the first one (0: linear decrease to zero)


def run(prob, knobs, seed, rec):
    lr, b1, b2, eps, last = (knobs[k] for k in ("lr", "beta1", "beta2", "eps", "last"))
    w = prob.start(seed)
    m, v = np.zeros_like(w), np.zeros_like(w)
    rec.note_memory(2 * w.size)
    for t, idx in enumerate(prob.batches(seed), 1):
        g = prob.grad(w, idx)
        m += (1 - b1) * (g - m)
        v += (1 - b2) * (g * g - v)
        step = lr * (1 - (1 - last) * min(1.0, rec.passes() / rec.budget))
        w -= step / (1 - b1 ** t) * m / (np.sqrt(v / (1 - b2 ** t)) + eps)
        if rec(w):
            return
