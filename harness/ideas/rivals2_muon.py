"""rivals2_muon: the grid-tuned Muon of rivals_muon.py (muon_v2) with the knobs that wave B found helpful, for a joint re-tuning (agent rivals2, 30 Dec 2026).
Defaults give rivals_muon.py bit for bit (same knobs, same meaning, same arithmetic). Added knobs (all published; nothing new):
  rr     1: reshuffle the rows once per epoch (a new permutation, cut in blocks of b_t; a tail that does not fill a block is dropped), instead of the
         harness's independent batches (contra_sample, 30 Dec: 18-30 % fewer passes for muon_v2).  0: the harness stream (rivals_muon).
  scale  'rms' (rivals_muon: U = sqrt(max dim) polar(D)); 'spec': U = c sqrt(out / in) polar(D) (spectral condition, Yang, Simon, Bernstein 2023;
         modular dualization, Bernstein and Newhouse 2024); 'jordan': c sqrt(max(1, out / in)) (Muon reference code); c = mean sqrt(max dim) /
         mean sqrt(ratio) over the matrices of the polar step, as in layer_net.py (so that lr keeps its range).
  nu     < 0: D = mom M + (1 - mom) g if nest (rivals_muon);  >= 0 with nest = 1: quasi-hyperbolic momentum D = nu M + (1 - nu) g (QHM, Ma and Yarats 2019).
  gfa, gfl, gfo   Grokfast-EMA filter (Lee et al. 2024) when gfa > 0: h <- gfa h + (1 - gfa) g, g <- g + gfl h, applied on: gfo = 0 the whole
         gradient, 3 the matrices of the polar step only, 4 the part that Adam trains (vectors and an Adam head) only (as mom_net.py).
  dg     > 0 (with ema > 0): the returned point is a lag-corrected double EMA (Brown's double exponential smoothing, as accel_rna.py mode 3):
         E1 <- E1 + a (w - E1), E2 <- E2 + a (E1 - E2), a = max(1/t, 1/H), point E1 + dg gamma (E1 - E2), gamma = lag1 / (lag2 - lag1) from the time
         centroids of the two averages (dg = 1 removes the lag of a linear drift); dg = 0: the EMA of rivals_muon.  No read.
Base update (rivals_muon): each weight matrix W other than the head: M <- mom M + (1 - mom) g; D as above; U = f polar(D / (1 - mom^t)); clip at
clip * rms(U) if clip > 0; W -= lr s(t) U.  Vectors and the head if head = 1: Adam beta1 = max(.9, mom), beta2 .999, step lra s(t).
Schedule s(t) and batch ramp (bend, rhor): as rivals_muon."""
import math

import numpy as np

KNOBS = {"lr": 1e-3, "mom": 0.95, "nest": 0, "clip": 0.0, "lra": 1e-3, "head": 0, "b": 128, "sched": "lin", "hor": 50.0, "warm": 0.0, "dropf": 0.1,
         "ema": 0.0, "bend": 0, "rhor": 0.0, "rr": 0, "scale": "rms", "nu": -1.0, "gfa": 0.0, "gfl": 0.0, "gfo": 4, "dg": 0.0}


def polar(M):
    """U V^T of M = U S V^T, by the smaller of its two squares."""
    if M.shape[0] > M.shape[1]:
        return polar(M.T).T
    e, Q = np.linalg.eigh(M @ M.T)
    e = np.maximum(e, 1e-12 * e[-1] + 1e-300)
    return (Q / np.sqrt(e)) @ (Q.T @ M)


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


def stream(prob, o, seed, rec, b):
    rr, ramp = int(o["rr"]), int(o["bend"])
    if not ramp and not rr:
        yield from prob.batches(seed, b)
        return
    draw = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[0])
    e, R = ramp, (o["rhor"] or o["hor"])
    n, perm, pos = prob.n, None, prob.n
    while True:
        bt = int(round(b * (e / b) ** min(1.0, rec.passes() / R))) if ramp else b
        bt = min(max(bt, 1), n)
        if not rr:
            yield draw.choice(n, bt, replace=False, shuffle=False)
            continue
        if pos + bt > n:
            perm, pos = draw.permutation(n), 0
        yield perm[pos:pos + bt]
        pos += bt


def run(prob, o, seed, rec):
    b = int(o["b"]) or prob.b
    w = prob.start(seed)
    m, v = np.zeros_like(w), np.zeros_like(w)
    W, M = prob.matrices(w), prob.matrices(m)                                     # views: changing a matrix changes w
    flat = np.ones(w.shape, bool)
    mats = prob.matrices(flat)
    for x in (mats[:-1] if int(o["head"]) else mats):
        x[...] = False
    if int(o["head"]):
        W, M = W[:-1], M[:-1]
    mom, nest, clip = o["mom"], int(o["nest"]), o["clip"]
    nu = mom if o["nu"] < 0 else o["nu"]
    if o["scale"] in ("spec", "jordan") and W:
        r = [a.shape[0] / a.shape[1] for a in W]
        if o["scale"] == "jordan":
            r = [max(1.0, x) for x in r]
        c = np.mean([math.sqrt(max(a.shape)) for a in W]) / np.mean([math.sqrt(x) for x in r])
        fac = [c * math.sqrt(x) for x in r]
    else:
        fac = [math.sqrt(max(a.shape)) for a in W]
    gfa, gfl = o["gfa"], o["gfl"]
    h = np.zeros_like(w) if gfa > 0 else None
    if h is not None and int(o["gfo"]) in (3, 4):
        lam = np.zeros(w.shape)
        lam[(~flat) if int(o["gfo"]) == 3 else flat] = gfl
    else:
        lam = gfl
    b1 = max(0.9, mom)
    mv = np.zeros(int(flat.sum()))                                                # first moment of the Adam part
    ema = o["ema"] > 0
    A = w.copy() if ema else None
    H = max(1.0, o["ema"] * prob.n / b)
    dg = o["dg"] if ema else 0.0
    if dg > 0:
        E2, Y, T1, T2 = w.copy(), np.empty_like(w), 1.0, 1.0
    rec.note_memory((3 if ema else 2) * w.size + (2 * w.size if dg > 0 else 0) + (w.size if h is not None else 0))
    for t, idx in enumerate(stream(prob, o, seed, rec, b), 1):
        g = prob.grad(w, idx)
        if h is not None:
            h += (1 - gfa) * (g - h)
            g = g + lam * h
        s = schedule(o, rec.passes())
        for a, c, gg, f in zip(W, M, prob.matrices(g)[:len(W)], fac):
            c += (1 - mom) * (gg - c)
            D = (nu * c + (1 - nu) * gg) if nest else c
            U = f * polar(D / (1 - mom ** t))
            if clip > 0:
                lim = clip * math.sqrt(float((U * U).mean()))
                np.clip(U, -lim, lim, out=U)
            a -= o["lr"] * s * U
        gf = g[flat]
        mv += (1 - b1) * (gf - mv)
        v[flat] += 0.001 * (gf * gf - v[flat])
        w[flat] -= o["lra"] * s * (mv / (1 - b1 ** t)) / (np.sqrt(v[flat] / (1 - 0.999 ** t)) + 1e-8)
        out = w
        if ema:
            al = max(1.0 / t, 1.0 / H)
            A += al * (w - A)
            out = A
            if dg > 0:
                E2 += al * (A - E2)
                T1 += al * (t - T1)
                T2 += al * (T1 - T2)
                gam = (t - T1) / (T1 - T2) if T1 - T2 > 1e-12 else 0.0
                np.subtract(A, E2, out=Y)
                Y *= dg * gam
                Y += A
                out = Y
        if rec(out):
            return
