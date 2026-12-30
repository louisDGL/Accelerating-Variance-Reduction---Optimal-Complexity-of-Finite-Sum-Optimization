"""mom_net: published momentum variants on the tuned rivals of the networks (agent mom, night of 29-30 December 2026).

opt = "muon": the structure of rivals_muon exactly (knobs lr, mom, nest, clip, lra, head, b, sched, hor, warm, dropf, ema, bend, rhor have its meaning), with,
per weight matrix (not the head), gradient g after the gradient filter below:
  M <- mom M + (1 - mom) g;  D = nu M + (1 - nu) g if nest else M  (nu < 0: nu = mom, the Nesterov form of rivals_muon; nu >= 0: quasi-hyperbolic
  momentum QHM, Ma and Yarats 2019; nest = 0 is heavy ball);  D /= 1 - mom^t;
  aggb = "b_1,...,b_K" (AggMo, Lucas et al. 2019): K buffers M_i <- b_i M_i + g (the paper's unnormalized velocities), D = sum_i M_i / sum_i S_i with
  S_i <- b_i S_i + 1 (bias correction, so that D is an average of g with weights summing to 1); replaces M and nest.
  rstc >= 0 (gradient restart, O'Donoghue and Candes 2015, per layer): if cos(g, U_prev) < -rstc (the last update direction is uphill for the new
  gradient), the layer's momentum is set to the current gradient (M = g; AggMo: M_i = g, S_i = 1) before the update.
  U = sqrt(max dim) polar(D), clip at clip * rms(U), W -= lr s(t) U.  Vectors (and the head if head = 1): Adam beta1 = max(.9, mom), beta2 .999, step lra s(t).
opt = "adam": rivals_adam (knobs lr, b1, b2, eps, wd, sf, b, sched, hor, warm, dropf, ema), with for sf = 0 QHAdam (Ma and Yarats 2019):
  w -= lr s(t) [(nu1 m_hat + (1 - nu1) g) / (sqrt(nu2 v_hat + (1 - nu2) g^2) + eps) + wd w]   (nu1 = nu2 = 1: Adam; nu1 = b1, nu2 = 1: NAdam, nearly);
  aggb (AggMo first moment, as above, in place of m_hat), rstc (restart on the whole vector: m = g when cos(g, step_prev) < -rstc).
Both opts:
  gradient filter gfa > 0 (Grokfast-EMA, Lee et al. 2024): h <- gfa h + (1 - gfa) g;  g <- g + gfl h  (before the optimizer; gfo = 0: on the whole
  gradient, gfo = 1: on the weight matrices only, gfo = 2: on the vectors only, gfo = 3: on the matrices of the polar step only (not an Adam head),
  gfo = 4: on all that Adam trains (vectors and an Adam head); h is kept on all).
  Lookahead lak > 0 (Zhang et al. 2019): slow weights P; every lak steps P <- P + laa (w - P), w <- P (optimizer state kept); the returned point is w
  (or its EMA).  ema > 0: exponential average of the weights over `ema` passes is the returned point (no read).
Defaults give rivals_muon (opt muon) or rivals_adam (opt adam) exactly."""
import math

import numpy as np

KNOBS = {"opt": "muon", "lr": 1e-3, "mom": 0.95, "nest": 0, "clip": 0.0, "lra": 1e-3, "head": 0, "b": 128, "sched": "lin", "hor": 50.0, "warm": 0.0,
         "dropf": 0.1, "ema": 0.0, "bend": 0, "rhor": 0.0, "nu": -1.0, "aggb": "", "rstc": -1.0, "gfa": 0.0, "gfl": 0.0, "lak": 0, "laa": 0.5, "gfo": 0,
         "b1": 0.9, "b2": 0.999, "eps": 1e-8, "wd": 0.0, "sf": 0, "nu1": 1.0, "nu2": 1.0}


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


def betas(o):
    s = str(o["aggb"]).strip()
    return [float(x) for x in s.split(",")] if s else []


class Extras:
    """Gradient filter (Grokfast-EMA), Lookahead and the EMA of the weights, common to both opts."""

    def __init__(self, o, w, prob, b):
        self.o, self.w = o, w
        self.h = np.zeros_like(w) if o["gfa"] > 0 else None
        self.lam = o["gfl"]
        if self.h is not None and int(o["gfo"]):
            mm = np.zeros(w.shape, bool)
            mats = prob.matrices(mm)
            for x in (mats[:-1] if int(o["gfo"]) >= 3 and o["opt"] == "muon" and int(o["head"]) else mats):
                x[...] = True                                                     # gfo 3, 4: the polar matrices (all but an Adam head)
            self.lam = o["gfl"] * (mm if int(o["gfo"]) in (1, 3) else ~mm)
        self.P = w.copy() if int(o["lak"]) > 0 else None
        self.A = w.copy() if o["ema"] > 0 else None
        self.H = max(1.0, o["ema"] * prob.n / b)

    def filt(self, g):
        if self.h is None:
            return g
        self.h += (1 - self.o["gfa"]) * (g - self.h)
        return g + self.lam * self.h

    def after(self, t):
        if self.P is not None and t % int(self.o["lak"]) == 0:
            self.P += self.o["laa"] * (self.w - self.P)
            self.w[...] = self.P
        if self.A is None:
            return self.w
        self.A += max(1.0 / t, 1.0 / self.H) * (self.w - self.A)
        return self.A


def run(prob, o, seed, rec):
    if o["opt"] == "adam":
        return run_adam(prob, o, seed, rec)
    b = int(o["b"]) or prob.b
    w = prob.start(seed)
    m, v = np.zeros_like(w), np.zeros_like(w)
    W, M = prob.matrices(w), prob.matrices(m)
    flat = np.ones(w.shape, bool)
    mats = prob.matrices(flat)
    for x in (mats[:-1] if int(o["head"]) else mats):
        x[...] = False
    if int(o["head"]):
        W, M = W[:-1], M[:-1]
    mom, nest, clip = o["mom"], int(o["nest"]), o["clip"]
    nu = mom if o["nu"] < 0 else o["nu"]
    bs = betas(o)
    agg = [[np.zeros_like(a) for _ in bs] for a in W] if bs else None
    aggS = [[0.0 for _ in bs] for _ in W] if bs else None
    rstc = o["rstc"]
    Uprev = [None for _ in W]
    b1 = max(0.9, mom)
    mv = np.zeros(int(flat.sum()))
    ex = Extras(o, w, prob, b)
    rec.note_memory((2 + len(bs) + (ex.h is not None) + (ex.P is not None) + (ex.A is not None)) * w.size)
    for t, idx in enumerate(stream(prob, o, seed, rec, b), 1):
        g = ex.filt(prob.grad(w, idx))
        s = schedule(o, rec.passes())
        for li, (a, c, gg) in enumerate(zip(W, M, prob.matrices(g)[:len(W)])):
            restart = False
            if rstc >= 0 and Uprev[li] is not None:
                cs = float((gg * Uprev[li]).sum()) / (np.linalg.norm(gg) * np.linalg.norm(Uprev[li]) + 1e-30)
                restart = cs < -rstc
            if agg is not None:
                for i, bi in enumerate(bs):
                    if restart:
                        agg[li][i][...] = gg
                        aggS[li][i] = 1.0
                    else:
                        agg[li][i] *= bi
                        agg[li][i] += gg
                        aggS[li][i] = bi * aggS[li][i] + 1.0
                D = sum(agg[li]) / sum(aggS[li])
            else:
                if restart:
                    c[...] = gg
                    D = gg.copy()
                else:
                    c += (1 - mom) * (gg - c)
                    D = (nu * c + (1 - nu) * gg) if nest else c
                    D = D / (1 - mom ** t)
            U = math.sqrt(max(a.shape)) * polar(D)
            if clip > 0:
                lim = clip * math.sqrt(float((U * U).mean()))
                np.clip(U, -lim, lim, out=U)
            if rstc >= 0:
                Uprev[li] = U
            a -= o["lr"] * s * U
        gf = g[flat]
        mv += (1 - b1) * (gf - mv)
        v[flat] += 0.001 * (gf * gf - v[flat])
        w[flat] -= o["lra"] * s * (mv / (1 - b1 ** t)) / (np.sqrt(v[flat] / (1 - 0.999 ** t)) + 1e-8)
        if rec(ex.after(t)):
            return


def run_adam(prob, o, seed, rec):
    b = int(o["b"]) or prob.b
    lr, b1, b2, eps, wd, nu1, nu2, rstc = o["lr"], o["b1"], o["b2"], o["eps"], o["wd"], o["nu1"], o["nu2"], o["rstc"]
    w = prob.start(seed)
    m, v = np.zeros_like(w), np.zeros_like(w)
    ex = Extras(o, w, prob, b)
    rec.note_memory(4 * w.size)
    if int(o["sf"]):
        z, x, sw = w.copy(), w, 0.0                                              # x is w itself (Extras acts on it)
        for t, idx in enumerate(prob.batches(seed, b), 1):
            y = (1 - b1) * z + b1 * x
            g = ex.filt(prob.grad(y, idx))
            v += (1 - b2) * (g * g - v)
            gt = lr * (min(1.0, max(rec.passes() / o["warm"], 1e-3)) if o["warm"] > 0 else 1.0)
            z -= gt * (g / (np.sqrt(v / (1 - b2 ** t)) + eps) + wd * y)
            sw += gt * gt
            x += (gt * gt / sw) * (z - x)
            if rec(ex.after(t)):
                return
        return
    bs = betas(o)
    agg = [np.zeros_like(w) for _ in bs]
    aggS = [0.0 for _ in bs]
    step_prev = None
    for t, idx in enumerate(prob.batches(seed, b), 1):
        g = ex.filt(prob.grad(w, idx))
        restart = False
        if rstc >= 0 and step_prev is not None:
            restart = float(g @ step_prev) / (np.linalg.norm(g) * np.linalg.norm(step_prev) + 1e-30) < -rstc
        v += (1 - b2) * (g * g - v)
        if bs:
            for i, bi in enumerate(bs):
                if restart:
                    agg[i][...] = g
                    aggS[i] = 1.0
                else:
                    agg[i] *= bi
                    agg[i] += g
                    aggS[i] = bi * aggS[i] + 1.0
            mh = sum(agg) / sum(aggS)
        else:
            if restart:
                m[...] = g * (1 - b1 ** t)
            else:
                m += (1 - b1) * (g - m)
            mh = m / (1 - b1 ** t)
        vh = v / (1 - b2 ** t)
        num = nu1 * mh + (1 - nu1) * g if nu1 != 1.0 else mh
        den = np.sqrt(nu2 * vh + (1 - nu2) * g * g) if nu2 != 1.0 else np.sqrt(vh)
        d = num / (den + eps)
        if rstc >= 0:
            step_prev = d
        w -= lr * schedule(o, rec.passes()) * (d + wd * w)
        if rec(ex.after(t)):
            return
