"""rivals_muon: published Muon variants as a tuned rival on the networks (Jordan et al. 2024; Nesterov form of the Muon reference code; update clipping;
last layer and vectors by Adam with their own step, as in the Muon reference code (Moonlight also keeps Adam on them, with RMS matching); EMA of the weights; usual step schedules).

Each weight matrix W (prob.matrices) other than the head: M <- mom M + (1 - mom) g;  D = mom M + (1 - mom) g if nest else M;  D /= 1 - mom^t;
U = sqrt(max dim) polar(D) (exact polar factor);  if clip > 0: entries of U clipped at clip * rms(U);  W -= lr s(t) U.
Vectors (offsets, gains), and the last matrix if head = 1: Adam with beta1 = max(.9, mom), beta2 = .999, step lra s(t) (lra = absolute step, tuned apart).
Schedule s(t), p = passes / hor (capped at 1), with a linear warm-up over the first `warm` passes:
  const 1;  lin 1 - p (to 0 at `hor` passes, then 0);  cos (1 + cos(pi p)) / 2;  wsd 1 until p = .8, then linear to 0 at p = 1;  drop 1, then `dropf` after p = .5.
ema > 0: an exponential average of the weights over `ema` passes (weight max(1/t, 1/H)) is the returned point; it costs no read.
mom = .8, nest = 1, clip = 2, lra = 3 lr, head = 0 is the variant mN8 of round 1 (contra_search).
bend > 0: batch ramp (Smith et al. 2018, "Don't decay the learning rate, increase the batch size"; Muon with a batch ramp: round 2, speeds2): the batch
grows geometrically from b to bend over the first `rhor` passes (rhor = 0: over `hor`), b_t = round(b (bend / b)^min(1, passes / rhor)); iid batches of
distinct rows as the harness draws them; each row read is charged."""
import math

import numpy as np

KNOBS = {"lr": 1e-3, "mom": 0.95, "nest": 0, "clip": 0.0, "lra": 1e-3, "head": 0, "b": 128, "sched": "lin", "hor": 50.0, "warm": 0.0, "dropf": 0.1,
         "ema": 0.0, "bend": 0, "rhor": 0.0}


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
    if not int(o["bend"]):
        yield from prob.batches(seed, b)
        return
    draw = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[0])
    e, R = int(o["bend"]), (o["rhor"] or o["hor"])
    while True:
        bt = int(round(b * (e / b) ** min(1.0, rec.passes() / R)))
        yield draw.choice(prob.n, min(max(bt, 1), prob.n), replace=False, shuffle=False)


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
    b1 = max(0.9, mom)
    mv = np.zeros(int(flat.sum()))                                                # first moment of the Adam part
    ema = o["ema"] > 0
    A = w.copy() if ema else None
    H = max(1.0, o["ema"] * prob.n / b)
    rec.note_memory((3 if ema else 2) * w.size)
    for t, idx in enumerate(stream(prob, o, seed, rec, b), 1):
        g = prob.grad(w, idx)
        s = schedule(o, rec.passes())
        for a, c, gg in zip(W, M, prob.matrices(g)[:len(W)]):
            c += (1 - mom) * (gg - c)
            D = (mom * c + (1 - mom) * gg) if nest else c
            U = math.sqrt(max(a.shape)) * polar(D / (1 - mom ** t))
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
            A += max(1.0 / t, 1.0 / H) * (w - A)
            out = A
        if rec(out):
            return
