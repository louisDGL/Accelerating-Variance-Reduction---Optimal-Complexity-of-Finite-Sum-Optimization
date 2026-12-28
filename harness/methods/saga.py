"""Minibatch SAGA (Defazio, Bach, Lacoste-Julien 2014): a table of the last residual of every row corrects each step. Linear models only."""
import numpy as np

KNOBS = {"step": 1.0}                       # multiplies the published step 1/(3 L)


def run(prob, knobs, seed, rec):
    if prob.kind != "linear":
        raise ValueError("saga: linear models only")
    n, b = prob.n, prob.b
    w = prob.start(seed)
    squares, _ = prob.feature_stats()                               # squared norms of the rows; one pass over the data, charged
    mean, top = squares.mean() / 2 + prob.lam, squares.max() / 2 + prob.lam
    L = n * (b - 1) / (b * (n - 1)) * mean + (n - b) / (b * (n - 1)) * top      # of a batch of b rows
    lr = knobs["step"] / (3 * L)
    table = prob.full_residuals(w)                                  # one pass
    average = prob.full_backproject(table) / n
    rec.note_memory(table.size + average.size)
    for idx in prob.batches(seed):
        new = prob.residuals(w, idx)
        change = prob.backproject(new - table[idx], idx)
        w -= lr * (change / len(idx) + average + prob.lam * w)
        average += change / n
        table[idx] = new
        if rec(w):
            return
