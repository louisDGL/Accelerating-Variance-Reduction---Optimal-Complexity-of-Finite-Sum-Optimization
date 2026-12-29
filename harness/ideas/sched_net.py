"""sched_net: Adam, schedule-free AdamW, the stored Muon and mN8 with a choice of step schedule and batch ramp, for tuning the schedule per budget.

Methods (knob m):
  adam  Adam (Kingma and Ba 2015), beta1 .9, beta2 b2, eps 1e-8:  w -= lr s(p) m_hat / (sqrt(v_hat) + eps).
  sf    schedule-free AdamW (Defazio et al. 2024): gradient at y = (1 - b1) z + b1 x; z -= g_t g / (sqrt(v_hat) + eps); x <- x + (g_t^2 / sum g_i^2)(z - x);
        g_t = lr times the warm-up factor only (the shape is ignored: schedule-free); x is the returned point.
  muon  the stored Muon of harness/methods/muon.py: momentum .95 (no Nesterov), every matrix (head included) moves by sqrt(max dim) polar(m_hat),
        offsets and gains by Adam (beta1 .95, beta2 .999) with step lra (lra = 0: tied, lra = lr as stored).
  mn8   mN8 of round 1: Nesterov momentum .8, update clipped at 2 rms, offsets and gains by Adam (beta1 .9) with step lra (lra = 0: tied, 3 lr).
Schedule s(p), p = passes / H (capped at 1), H = hor passes, or the budget of the run if hor = 0 (then the method is tied to the budget):
  const 1;  lin 1 - p;  cos (1 + cos pi p) / 2;  wsd min(1, (1 - p) / f) with f = wsd (warm-up, stable, linear decay over the last fraction f);
  onecycle .04 + .96 p / .3 up to p = .3, then (1 + cos(pi (p - .3) / .7)) / 2;  drop 1, then .1 after p = .5, .01 after p = .75.
  warm > 0: times min(1, p / warm) (a linear warm-up over the first fraction warm of H).
Batch ramp: ramp = r > 0 doublings, at equal shares of H: batch b 2^k for p in [k / (r + 1), (k + 1) / (r + 1)). The step is not changed with the batch."""
import math

import numpy as np

KNOBS = {"m": "adam", "lr": 1e-3, "b": 128, "b2": 0.999, "lra": 0.0, "shape": "const", "hor": 0.0, "warm": 0.0, "wsd": 0.2, "ramp": 0}


def polar(M):
    """U V^T of M = U S V^T, by the smaller of its two squares."""
    if M.shape[0] > M.shape[1]:
        return polar(M.T).T
    e, Q = np.linalg.eigh(M @ M.T)
    e = np.maximum(e, 1e-12 * e[-1] + 1e-300)
    return (Q / np.sqrt(e)) @ (Q.T @ M)


def factor(o, p):
    p = min(1.0, max(0.0, p))
    k, s = o["shape"], 1.0
    if k == "lin":
        s = 1 - p
    elif k == "cos":
        s = 0.5 * (1 + math.cos(math.pi * p))
    elif k == "wsd":
        s = min(1.0, (1 - p) / o["wsd"])
    elif k == "onecycle":
        s = 0.04 + 0.96 * p / 0.3 if p < 0.3 else 0.5 * (1 + math.cos(math.pi * (p - 0.3) / 0.7))
    elif k == "drop":
        s = 1.0 if p < 0.5 else (0.1 if p < 0.75 else 0.01)
    if o["warm"] > 0 and p < o["warm"]:
        s *= max(p / o["warm"], 1e-3)
    return s


def stream(prob, o, seed, H, rec):
    """Batches; with a ramp, the batch doubles at equal shares of H."""
    b, r = int(o["b"]) or prob.b, int(o["ramp"])
    if r <= 0:
        yield from prob.batches(seed, b)
        return
    gens = [prob.batches(seed * 16 + k, b * 2 ** k) for k in range(r + 1)]
    while True:
        k = min(r, int((r + 1) * rec.passes() / H))
        yield next(gens[k])


def run(prob, o, seed, rec):
    H = o["hor"] or rec.budget
    lr, m = o["lr"], o["m"]
    w = prob.start(seed)
    mo, v = np.zeros_like(w), np.zeros_like(w)
    rec.note_memory(2 * w.size)
    if m == "adam":
        b1, b2 = 0.9, o["b2"]
        for t, idx in enumerate(stream(prob, o, seed, H, rec), 1):
            g = prob.grad(w, idx)
            mo += (1 - b1) * (g - mo)
            v += (1 - b2) * (g * g - v)
            w -= lr * factor(o, rec.passes() / H) / (1 - b1 ** t) * mo / (np.sqrt(v / (1 - b2 ** t)) + 1e-8)
            if rec(w):
                return
        return
    if m == "sf":
        b1, b2, z, x, sw = 0.9, o["b2"], w.copy(), w, 0.0
        for t, idx in enumerate(stream(prob, o, seed, H, rec), 1):
            y = (1 - b1) * z + b1 * x
            g = prob.grad(y, idx)
            v += (1 - b2) * (g * g - v)
            p = rec.passes() / H
            gt = lr * (max(p / o["warm"], 1e-3) if o["warm"] > 0 and p < o["warm"] else 1.0)
            z -= gt * g / (np.sqrt(v / (1 - b2 ** t)) + 1e-8)
            sw += gt * gt
            x += (gt * gt / sw) * (z - x)
            if rec(x):
                return
        return
    stored = m == "muon"
    mom, nest, clip = (0.95, 0, 0.0) if stored else (0.8, 1, 2.0)
    lra = o["lra"] or (lr if stored else 3 * lr)
    b1 = max(0.9, mom)
    W, M = prob.matrices(w), prob.matrices(mo)                                   # views: changing a matrix changes w
    flat = np.ones(w.shape, bool)
    for x in prob.matrices(flat):
        x[...] = False
    for t, idx in enumerate(stream(prob, o, seed, H, rec), 1):
        g = prob.grad(w, idx)
        s = factor(o, rec.passes() / H)
        for a, c, gg in zip(W, M, prob.matrices(g)):
            c += (1 - mom) * (gg - c)
            D = (mom * c + (1 - mom) * gg) if nest else c
            U = math.sqrt(max(a.shape)) * polar(D / (1 - mom ** t))
            if clip > 0:
                lim = clip * math.sqrt(float((U * U).mean()))
                np.clip(U, -lim, lim, out=U)
            a -= lr * s * U
        gf = g[flat]
        mo[flat] += (1 - b1) * (gf - mo[flat])
        v[flat] += 0.001 * (gf * gf - v[flat])
        w[flat] -= lra * s * (mo[flat] / (1 - b1 ** t)) / (np.sqrt(v[flat] / (1 - 0.999 ** t)) + 1e-8)
        if rec(w):
            return
