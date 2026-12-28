"""Stochastic gradient descent with momentum."""
import numpy as np

KNOBS = {"lr": 1e-1, "momentum": 0.9, "last": 1.0}                               # last: the step at the end of the budget over the first one (0: linear decrease to zero)


def run(prob, knobs, seed, rec):
    w = prob.start(seed)
    u = np.zeros_like(w)
    rec.note_memory(w.size)
    for idx in prob.batches(seed, order="rr"):
        u = knobs["momentum"] * u + prob.grad(w, idx)
        w -= knobs["lr"] * (1 - (1 - knobs["last"]) * min(1.0, rec.passes() / rec.budget)) * u
        if rec(w):
            return
