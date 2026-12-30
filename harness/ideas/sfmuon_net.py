"""sfmuon_net: schedule-free Muon (AMUSE, Kim et al. 2026, arXiv 2605.22432, Algorithm 1) on the base of rivals2_muon.py (muon_v3), for agent sfmuon
(30 Dec 2026). Nothing new: the published method, with the knobs of the grid-tuned Muon kept so that only the schedule and the averaging change.
Sequences: z (base), x (average, the point returned to the recorder), y = (1 - beta_t) z + beta_t x (where the gradient is read).
  s_t = min(1, t / T0) (warm-up, T0 = max(2, warm * n / b) steps); c = t^r s_t^2 / sum_{i<=t} i^r s_i^2 (r > 0: the polynomial weights of
  Defazio et al.'s code, which forget the early iterates; r = 0: AMUSE); c_w = c at t = T0;
  beta_t = beta for t <= T0, else 1 - (c (1 - c_w) / (c_w (1 - c)))^rho (1 - beta)      (Eq. 5; rho = 0: fixed-beta SF-Muon)
  g = grad at y on the batch (Grokfast filter as rivals2_muon if gfa > 0)
  matrices: M <- mom M + (1 - mom) g; D = nu M + (1 - nu) g (nu = mom: Nesterov as AMUSE); U = f polar(D); clip at clip * rms(U) if clip > 0;
            cautious (caut = 1): U <- U * 1[U g > 0] * size / (kept + 1) (Liang et al. 2024); z -= lr s_t U
  vectors and the head if head = 1: schedule-free AdamW part (no first moment): v <- b2 v + (1 - b2) g^2; z -= lra s_t g / (sqrt(v / (1 - b2^t)) + 1e-8)
            (a cautious mask would keep every coordinate there: the update has the sign of g).
  x <- (1 - c) x + c z.   No decay, no horizon.  Reads: one gradient on b rows per step, as Muon.  Memory: z, x, y, M, v."""
import math

import numpy as np

KNOBS = {"lr": 1e-3, "lra": 1e-3, "b": 128, "mom": 0.95, "nu": -1.0, "beta": 0.9, "rho": 0.0, "warm": 0.5, "clip": 0.0, "caut": 0, "head": 0,
         "rr": 1, "scale": "rms", "gfa": 0.0, "gfl": 0.0, "gfo": 4, "b2": 0.999, "r": 0.0}


def polar(M):
    """U V^T of M = U S V^T, by the smaller of its two squares (as rivals2_muon)."""
    if M.shape[0] > M.shape[1]:
        return polar(M.T).T
    e, Q = np.linalg.eigh(M @ M.T)
    e = np.maximum(e, 1e-12 * e[-1] + 1e-300)
    return (Q / np.sqrt(e)) @ (Q.T @ M)


def stream(prob, o, seed, b):
    if not int(o["rr"]):
        yield from prob.batches(seed, b)
        return
    draw = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[0])           # the same permutations as rivals2_muon with rr = 1
    n, perm, pos = prob.n, None, prob.n
    b = min(max(b, 1), n)
    while True:
        if pos + b > n:
            perm, pos = draw.permutation(n), 0
        yield perm[pos:pos + b]
        pos += b


def run(prob, o, seed, rec):
    b = int(o["b"]) or prob.b
    z = prob.start(seed)
    x, y = z.copy(), z.copy()
    m, v = np.zeros_like(z), np.zeros_like(z)
    Z, M, G = prob.matrices(z), prob.matrices(m), None
    flat = np.ones(z.shape, bool)
    mats = prob.matrices(flat)
    for q in (mats[:-1] if int(o["head"]) else mats):
        q[...] = False
    if int(o["head"]):
        Z, M = Z[:-1], M[:-1]
    mom, clip, caut = o["mom"], o["clip"], int(o["caut"])
    nu = mom if o["nu"] < 0 else o["nu"]
    if o["scale"] in ("spec", "jordan") and Z:
        r = [a.shape[0] / a.shape[1] for a in Z]
        if o["scale"] == "jordan":
            r = [max(1.0, q) for q in r]
        cc = np.mean([math.sqrt(max(a.shape)) for a in Z]) / np.mean([math.sqrt(q) for q in r])
        fac = [cc * math.sqrt(q) for q in r]
    else:
        fac = [math.sqrt(max(a.shape)) for a in Z]
    gfa, gfl = o["gfa"], o["gfl"]
    h = np.zeros_like(z) if gfa > 0 else None
    if h is not None and int(o["gfo"]) in (3, 4):
        lam = np.zeros(z.shape)
        lam[(~flat) if int(o["gfo"]) == 3 else flat] = gfl
    else:
        lam = gfl
    b2, beta0, rho = o["b2"], o["beta"], o["rho"]
    T0 = max(2, int(round(o["warm"] * prob.n / b)))
    S2, cw = 0.0, None
    rec.note_memory(5 * z.size + (z.size if h is not None else 0))
    for t, idx in enumerate(stream(prob, o, seed, b), 1):
        s = min(1.0, t / T0)
        wt = t ** o["r"] * s * s
        S2 += wt
        c = wt / S2
        if t == T0:
            cw = c
        if t <= T0 or rho == 0:
            bt = beta0
        else:
            bt = 1.0 - (c * (1 - cw) / (cw * (1 - c))) ** rho * (1 - beta0)
        np.multiply(z, 1 - bt, out=y)
        y += bt * x
        g = prob.grad(y, idx)
        if h is not None:
            h += (1 - gfa) * (g - h)
            g = g + lam * h
        for a, mm, gg, f in zip(Z, M, prob.matrices(g)[:len(Z)], fac):
            mm += (1 - mom) * (gg - mm)
            U = f * polar(nu * mm + (1 - nu) * gg)
            if clip > 0:
                lim = clip * math.sqrt(float((U * U).mean()))
                np.clip(U, -lim, lim, out=U)
            if caut:
                keep = (U * gg) > 0
                U *= keep * (U.size / (keep.sum() + 1.0))
            a -= o["lr"] * s * U
        gf = g[flat]
        v[flat] += (1 - b2) * (gf * gf - v[flat])
        z[flat] -= o["lra"] * s * gf / (np.sqrt(v[flat] / (1 - b2 ** t)) + 1e-8)
        x += c * (z - x)
        if rec(x):
            return
