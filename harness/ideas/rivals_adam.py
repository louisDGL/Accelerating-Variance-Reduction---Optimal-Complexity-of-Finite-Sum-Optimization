"""rivals_adam: published Adam variants as a tuned rival on the networks: Adam (Kingma and Ba 2015), AdamW (Loshchilov and Hutter 2019, decoupled decay wd),
schedule-free AdamW (Defazio et al. 2024), each with usual step schedules and an optional EMA of the weights.

Adam / AdamW (sf = 0): m <- b1 m + (1 - b1) g;  v <- b2 v + (1 - b2) g^2;  w -= lr s(t) [m_hat / (sqrt(v_hat) + eps) + wd w].
Schedule-free AdamW (sf = 1): gradient g at y = (1 - b1) z + b1 x;  v as above;  z -= g_t [g / (sqrt(v_hat) + eps) + wd y] with g_t = lr times a linear warm-up
over `warm` passes;  x <- (1 - c) x + c z, c = g_t^2 / sum of g_i^2;  x is the returned point (sched is ignored: schedule-free).
Schedule s(t) as in rivals_muon: p = passes / hor (capped at 1), linear warm-up over `warm` passes; const, lin (to 0 at hor), cos, wsd (decay over the last 20 %),
drop (times dropf after p = .5).  ema > 0: an exponential average of the weights over `ema` passes is the returned point (no read)."""
import math

import numpy as np

KNOBS = {"lr": 3e-3, "b1": 0.9, "b2": 0.999, "eps": 1e-8, "wd": 0.0, "sf": 0, "b": 128, "sched": "lin", "hor": 50.0, "warm": 0.0, "dropf": 0.1, "ema": 0.0}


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
    lr, b1, b2, eps, wd = o["lr"], o["b1"], o["b2"], o["eps"], o["wd"]
    w = prob.start(seed)
    m, v = np.zeros_like(w), np.zeros_like(w)
    ema = o["ema"] > 0
    A = w.copy() if ema else None
    H = max(1.0, o["ema"] * prob.n / b)
    rec.note_memory((3 if ema else 2) * w.size)
    if int(o["sf"]):
        z, x, sw = w.copy(), w.copy(), 0.0
        for t, idx in enumerate(prob.batches(seed, b), 1):
            y = (1 - b1) * z + b1 * x
            g = prob.grad(y, idx)
            v += (1 - b2) * (g * g - v)
            gt = lr * (min(1.0, max(rec.passes() / o["warm"], 1e-3)) if o["warm"] > 0 else 1.0)
            z -= gt * (g / (np.sqrt(v / (1 - b2 ** t)) + eps) + wd * y)
            sw += gt * gt
            x += (gt * gt / sw) * (z - x)
            out = x
            if ema:
                A += max(1.0 / t, 1.0 / H) * (x - A)
                out = A
            if rec(out):
                return
        return
    for t, idx in enumerate(prob.batches(seed, b), 1):
        g = prob.grad(w, idx)
        m += (1 - b1) * (g - m)
        v += (1 - b2) * (g * g - v)
        st = lr * schedule(o, rec.passes())
        w -= st * (m / (1 - b1 ** t) / (np.sqrt(v / (1 - b2 ** t)) + eps) + wd * w)
        out = w
        if ema:
            A += max(1.0 / t, 1.0 / H) * (w - A)
            out = A
        if rec(out):
            return
