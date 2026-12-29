"""soap_net: SOAP (Vyas et al. 2024, arXiv 2409.11321, Algorithm 3) on the weight matrices of a network; vectors by Adam.

Per weight matrix W (out x in) with batch gradient g (ridge included):
  L <- b2 L + (1 - b2) g g',  R <- b2 R + (1 - b2) g' g          (a side longer than maxd keeps Q = I: one-sided SOAP, as in the paper's Section 7)
  every `every` steps (and at the first): QL, QR = eigenvectors of L, R (numpy eigh; the paper uses one power step and a QR), the first moment re-expressed in the new basis
  g~ = QL' g QR;  M~ <- b1 M~ + (1 - b1) g~;  V <- b2 V + (1 - b2) g~^2
  W <- W - lr_t * sqrt(1 - b2^t) / (1 - b1^t) * QL [M~ / (sqrt(V) + eps)] QR'
Vectors: Adam (beta1 .9, beta2 .999) with step vec * lr_t. lr_t decays linearly to last * lr at the end of the budget.
Differences with the paper's code: no weight decay (the objective has its ridge), the statistics L, R take the current gradient before the step, eigh instead of power-QR."""
import math

import numpy as np

KNOBS = {"lr": 3e-3, "last": 0.0, "b": 128, "beta1": 0.95, "beta2": 0.95, "eps": 1e-8, "every": 10, "maxd": 300, "vec": 1.0}


def run(prob, o, seed, rec):
    b = int(o["b"]) or prob.b
    w = prob.start(seed)
    W = prob.matrices(w)
    flat = np.ones(w.shape, bool)
    for x in prob.matrices(flat):
        x[...] = False
    m, v = np.zeros_like(w), np.zeros_like(w)
    b1, b2, eps, every, md = o["beta1"], o["beta2"], o["eps"], int(o["every"]), int(o["maxd"])
    st = []
    for a in W:
        p, q = a.shape
        st.append(dict(L=np.zeros((p, p)) if p <= md else None, R=np.zeros((q, q)) if q <= md else None, QL=None, QR=None,
                       M=np.zeros_like(a), V=np.zeros_like(a)))
    rec.note_memory(3 * w.size + sum((0 if s["L"] is None else 2 * s["L"].size) + (0 if s["R"] is None else 2 * s["R"].size) for s in st))

    def proj(s, X):
        if s["QL"] is not None:
            X = s["QL"].T @ X
        return X @ s["QR"] if s["QR"] is not None else X

    def back(s, X):
        if s["QL"] is not None:
            X = s["QL"] @ X
        return X @ s["QR"].T if s["QR"] is not None else X

    for t, idx in enumerate(prob.batches(seed, b), 1):
        lr = o["lr"] * (1 - (1 - o["last"]) * min(1.0, rec.passes() / rec.budget))
        g = prob.grad(w, idx)
        c = math.sqrt(1 - b2 ** t) / (1 - b1 ** t)
        for a, G, s in zip(W, prob.matrices(g), st):
            if s["L"] is not None:
                s["L"] += (1 - b2) * (G @ G.T - s["L"])
            if s["R"] is not None:
                s["R"] += (1 - b2) * (G.T @ G - s["R"])
            if t == 1 or t % every == 0:
                Mo = back(s, s["M"])
                s["QL"] = np.linalg.eigh(s["L"])[1] if s["L"] is not None else None
                s["QR"] = np.linalg.eigh(s["R"])[1] if s["R"] is not None else None
                s["M"] = proj(s, Mo)
            Gt = proj(s, G)
            s["M"] += (1 - b1) * (Gt - s["M"])
            s["V"] += (1 - b2) * (Gt * Gt - s["V"])
            a -= lr * c * back(s, s["M"] / (np.sqrt(s["V"]) + eps))
        m[flat] += 0.1 * (g[flat] - m[flat])
        v[flat] += 0.001 * (g[flat] ** 2 - v[flat])
        w[flat] -= lr * o["vec"] * (m[flat] / (1 - 0.9 ** t)) / (np.sqrt(v[flat] / (1 - 0.999 ** t)) + 1e-8)
        if rec(w):
            return
