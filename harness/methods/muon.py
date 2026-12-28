"""Muon (Jordan 2024): each matrix moves by the polar factor of its averaged gradient; Adam on the vectors."""
import numpy as np

KNOBS = {"lr": 3e-3, "momentum": 0.95, "last": 1.0, "vectors": 1.0}              # vectors: step of Adam on the offsets and gains, over lr


def polar(M):
    """U V^T of M = U S V^T, by the smaller of its two squares."""
    if M.shape[0] > M.shape[1]:
        return polar(M.T).T
    e, Q = np.linalg.eigh(M @ M.T)
    e = np.maximum(e, 1e-12 * e[-1] + 1e-300)
    return (Q / np.sqrt(e)) @ (Q.T @ M)


def run(prob, knobs, seed, rec):
    w = prob.start(seed)
    m, v = np.zeros_like(w), np.zeros_like(w)
    W, M = prob.matrices(w), prob.matrices(m)                                     # views: changing a matrix changes w
    flat = np.ones(w.shape, bool)
    for x in prob.matrices(flat):
        x[...] = False
    rec.note_memory(2 * w.size)
    b = knobs["momentum"]
    for t, idx in enumerate(prob.batches(seed), 1):
        g = prob.grad(w, idx)
        m += (1 - b) * (g - m)
        v[flat] += 0.001 * (g[flat] ** 2 - v[flat])
        step = knobs["lr"] * (1 - (1 - knobs["last"]) * min(1.0, rec.passes() / rec.budget)) / (1 - b ** t)
        for a, c in zip(W, M):
            a -= step * np.sqrt(max(a.shape)) * polar(c)
        w[flat] -= step * knobs["vectors"] * m[flat] / (np.sqrt(v[flat] / (1 - 0.999 ** t)) + 1e-8)
        if rec(w):
            return
