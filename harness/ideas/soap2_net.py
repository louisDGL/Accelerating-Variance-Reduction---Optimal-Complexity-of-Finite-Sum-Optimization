"""soap2_net: SOAP (Vyas et al. 2024, arXiv 2409.11321, Algorithm 3) on the weight matrices of a network, with the knobs of rivals_muon (muon_v2):
Adam part (vectors, and the last matrix if head = 1) with its own step lra, batch b, step schedule to 0 at `hor` passes, warm-up, EMA of the weights.

Each weight matrix W (out x in) other than the head, batch gradient g (ridge included):
  L <- b2 L + (1 - b2) g g',  R <- b2 R + (1 - b2) g' g        (a side longer than maxd keeps Q = I: one-sided SOAP, the paper's Section 7)
  every `every` steps (and at the first): QL, QR = eigenvectors of L, R (numpy eigh; the paper: one power step and a QR); the first moment re-expressed
  g~ = QL' g QR;  M~ <- b1 M~ + (1 - b1) g~;  V <- b2 V + (1 - b2) g~^2
  W <- W - lr s(t) sqrt(1 - b2^t) / (1 - b1^t) QL [M~ / (sqrt(V) + eps)] QR'
Adam part: beta1 .9, beta2 .999, step lra s(t).  Schedule s(t) and EMA exactly as rivals_muon (p = passes / hor capped at 1):
  const 1;  lin 1 - p;  cos (1 + cos(pi p)) / 2;  wsd 1 until p = .8 then linear to 0;  linear warm-up over `warm` passes.
ema > 0: exponential average of the weights over `ema` passes (weight max(1/t, 1/H)), the returned point; no read.
The run ends at hor + 3 ema + .5 passes when the schedule has reached 0 (saves compute; the point no longer moves but for the EMA's tail).
Differences with the paper's code: no weight decay (the objective has its ridge), L and R take the current gradient before the step, eigh."""
import math

import numpy as np

KNOBS = {"lr": 3e-3, "lra": 3e-3, "head": 0, "b": 128, "sched": "lin", "hor": 50.0, "warm": 0.0, "dropf": 0.1, "ema": 0.0,
         "beta1": 0.95, "beta2": 0.95, "eps": 1e-8, "every": 10, "maxd": 300}


def schedule(o, passes):
    s = 1.0
    if o["warm"] > 0 and passes < o["warm"]:
        s = max(passes / o["warm"], 1e-3)
    p = min(1.0, passes / o["hor"])
    k = o["sched"]
    if k == "lin":
        s *= 1 - p
    elif k == "cos":
        s *= 0.5 * (1 + math.cos(math.pi * p))
    elif k == "wsd":
        s *= min(1.0, (1 - p) / 0.2)
    elif k == "drop":
        s *= 1.0 if p < 0.5 else o["dropf"]
    return s


def run(prob, o, seed, rec):
    b = int(o["b"]) or prob.b
    w = prob.start(seed)
    v = np.zeros_like(w)
    W = prob.matrices(w)
    flat = np.ones(w.shape, bool)
    mats = prob.matrices(flat)
    for x in (mats[:-1] if int(o["head"]) else mats):
        x[...] = False
    if int(o["head"]):
        W = W[:-1]
    b1, b2, eps, every, md = o["beta1"], o["beta2"], o["eps"], int(o["every"]), int(o["maxd"])
    st = []
    for a in W:
        p, q = a.shape
        st.append(dict(L=np.zeros((p, p)) if p <= md else None, R=np.zeros((q, q)) if q <= md else None, QL=None, QR=None,
                       M=np.zeros_like(a), V=np.zeros_like(a)))
    ema = o["ema"] > 0
    A = w.copy() if ema else None
    H = max(1.0, o["ema"] * prob.n / b)
    rec.note_memory((4 if ema else 3) * w.size + sum((0 if s["L"] is None else 2 * s["L"].size) + (0 if s["R"] is None else 2 * s["R"].size) for s in st))
    mv = np.zeros(int(flat.sum()))

    def proj(s, X):
        if s["QL"] is not None:
            X = s["QL"].T @ X
        return X @ s["QR"] if s["QR"] is not None else X

    def back(s, X):
        if s["QL"] is not None:
            X = s["QL"] @ X
        return X @ s["QR"].T if s["QR"] is not None else X

    for t, idx in enumerate(prob.batches(seed, b), 1):
        g = prob.grad(w, idx)
        sc = schedule(o, rec.passes())
        c = math.sqrt(1 - b2 ** t) / (1 - b1 ** t)
        for a, G, s in zip(W, prob.matrices(g)[:len(W)], st):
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
            a -= o["lr"] * sc * c * back(s, s["M"] / (np.sqrt(s["V"]) + eps))
        gf = g[flat]
        mv += 0.1 * (gf - mv)
        v[flat] += 0.001 * (gf * gf - v[flat])
        w[flat] -= o["lra"] * sc * (mv / (1 - 0.9 ** t)) / (np.sqrt(v[flat] / (1 - 0.999 ** t)) + 1e-8)
        out = w
        if ema:
            A += max(1.0 / t, 1.0 / H) * (w - A)
            out = A
        if rec(out):
            return
        if o["sched"] in ("lin", "cos", "wsd") and rec.passes() > o["hor"] + 3 * o["ema"] + 0.5:    # the step is 0 and the EMA has settled: nothing more can move
            return
