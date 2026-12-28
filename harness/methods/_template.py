"""NAME: say in one line what the idea is and why it should help."""
import numpy as np

KNOBS = {"lr": 1e-2, "beta": 0.9}           # the settings and their values: the same for every task


def run(prob, knobs, seed, rec):
    w = prob.start(seed)                    # the starting point: zeros (K, d) for a linear model
    m = np.zeros_like(w)
    rec.note_memory(m.size)                 # numbers stored besides the data and w
    for idx in prob.batches(seed):          # batches of prob.b row numbers
        g = prob.grad(w, idx)               # mean gradient on these rows, ridge included: charged len(idx) reads
        m = knobs["beta"] * m + (1 - knobs["beta"]) * g
        w -= knobs["lr"] * m
        if rec(w):                          # after EVERY change of w; True when the run is over
            return
