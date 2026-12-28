"""adam_table: Adam on the SAGA estimator. The diagnosis of plain Adam says "noise in the steep directions"; a table of residuals removes it."""
import numpy as np

KNOBS = {"lr": 1e-2, "beta1": 0.9, "beta2": 0.999}


def run(prob, knobs, seed, rec):
    if prob.kind != "linear":
        raise ValueError("adam_table: linear models only")
    lr, b1, b2 = (knobs[k] for k in ("lr", "beta1", "beta2"))
    w = prob.start(seed)
    table = prob.full_residuals(w)                      # one pass: the residual of every row
    mean = prob.full_backproject(table) / prob.n
    m, v = np.zeros_like(w), np.zeros_like(w)
    rec.note_memory(table.size + 3 * w.size)
    for t, idx in enumerate(prob.batches(seed), 1):
        new = prob.residuals(w, idx)
        change = prob.backproject(new - table[idx], idx)
        g = change / len(idx) + mean + prob.lam * w     # its noise vanishes at the minimum
        mean += change / prob.n
        table[idx] = new
        m += (1 - b1) * (g - m)
        v += (1 - b2) * (g * g - v)
        w -= lr / (1 - b1 ** t) * m / (np.sqrt(v / (1 - b2 ** t)) + 1e-8)
        if rec(w):
            return
