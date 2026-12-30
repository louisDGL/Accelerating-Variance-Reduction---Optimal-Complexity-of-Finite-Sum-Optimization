"""kronv3_net: muon_v3 (rivals2_muon.py, every knob kept: rows reshuffled, QHM nu, Grokfast filter, EMA / double EMA of the weights, Adam part,
schedule, relative clip) with the polar step replaced by the Kronecker whitening of PSGD-Kron (psgd_net2.py, alg kron: Li 2015 arXiv 1512.04202,
Li 2024 arXiv 2402.11858, class KronWhiten of Li's psgd_torch). Agent kronv3, 30 Dec 2026.
Per weight matrix W (p x q) other than an Adam head, with g the (possibly Grokfast-filtered) gradient block G:
  c <- mom c + (1 - mom) G;  D = nu c / (1 - mom^t) + (1 - nu) G   (QHM with bias-corrected momentum; nest = 0: D = c / (1 - mom^t))
  fit (Q1, Q2) on G (kfit = 0) or on the raw unfiltered gradient block (kfit = 1), exactly as psgd_net2 (lrp, betaL, damping, Procrustes, balance);
  pre = P1 D P2, P_i = Q_i' Q_i;  rms(pre) capped at clipa;  entries capped at clipe;  if clip > 0 entries capped at clip x rms(pre) (muon_v3's clip);
  W <- W - lr s(t) pre.   The factors are fitted at a step with probability pu (1: every step).
The Kron step is scale-free in G (P scales as 1 / |G|), so the polar step's rms scale factor is not used.  Vectors and the head (head = 1): Adam,
as rivals2_muon.  The run ends at hor + 3 ema + .5 passes when the schedule reaches 0 (the end rule of psgd_net2 and contra_psgd_v3stop)."""
import importlib.util
import math
from pathlib import Path

import numpy as np


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_V3 = _load("kronv3_inner_v3", "rivals2_muon.py")
_PK = _load("kronv3_inner_pk", "psgd_net2.py")

KNOBS = dict(_V3.KNOBS, lrp=0.3, skew=1e9, betaL=0.9, damping=1e-9, clipa=2.0, clipe=10.0, kfit=0, pu=1.0)


def _fit(S, F, o, rng):
    damp = o["damping"] + np.finfo(F.dtype).eps * np.abs(F)
    Pg = _PK.pmul(S, F + damp * rng.standard_normal(F.shape))
    n = F.size
    for i in (0, 1):
        q = S["Q"][i]
        c = n / q.shape[0]
        if S["D"][i]:
            T = (Pg * Pg).sum(1 - i)
            ell = float(T.max()) + c
            S["L"][i] = max(o["betaL"] * S["L"][i] + (1 - o["betaL"]) * ell, ell)
            q *= 1 - o["lrp"] / S["L"][i] * (T - c)
            continue
        T = Pg @ Pg.T if i == 0 else Pg.T @ Pg
        ell = _PK.lb_spd(T) + c
        S["L"][i] = max(o["betaL"] * S["L"][i] + (1 - o["betaL"]) * ell, ell)
        q -= o["lrp"] / S["L"][i] * (T @ q - c * q)
        _PK.procrustes_step2(q)
    if rng.random() < 0.01:
        nm = [float(np.abs(q).max()) for q in S["Q"]]
        gm = math.sqrt(nm[0] * nm[1])
        for q, z in zip(S["Q"], nm):
            q *= gm / z
    S["P"] = [q * q if dg else q.T @ q for q, dg in zip(S["Q"], S["D"])]


def run(prob, o, seed, rec):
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
    gfa, gfl = o["gfa"], o["gfl"]
    h = np.zeros_like(w) if gfa > 0 else None
    if h is not None and int(o["gfo"]) in (3, 4):
        lam = np.zeros(w.shape)
        lam[(~flat) if int(o["gfo"]) == 3 else flat] = gfl
    else:
        lam = gfl
    b1 = max(0.9, mom)
    mv = np.zeros(int(flat.sum()))
    ema = o["ema"] > 0
    A = w.copy() if ema else None
    H = max(1.0, o["ema"] * prob.n / b)
    dg = o["dg"] if ema else 0.0
    if dg > 0:
        E2, Y, T1, T2 = w.copy(), np.empty_like(w), 1.0, 1.0
    rec.note_memory((3 if ema else 2) * w.size + (2 * w.size if dg > 0 else 0) + (w.size if h is not None else 0)
                    + sum(2 * (a.shape[0] ** 2 + a.shape[1] ** 2) for a in W))
    rng = np.random.default_rng(np.random.SeedSequence([seed, 7]))
    st = [dict() for _ in W]
    end = o["hor"] + 3 * o["ema"] + 0.5 if o["sched"] in ("lin", "cos", "wsd") else math.inf
    kfit = int(o["kfit"])
    for t, idx in enumerate(_V3.stream(prob, o, seed, rec, b), 1):
        g = prob.grad(w, idx)
        graw = g
        if h is not None:
            h += (1 - gfa) * (g - h)
            g = g + lam * h
        s = _V3.schedule(o, rec.passes())
        Gs = prob.matrices(g)[:len(W)]
        Fs = prob.matrices(graw)[:len(W)] if kfit else Gs
        if t == 1:
            s0 = max(float(np.mean(F ** 4)) for F in Fs) if W else 1.0
            s0 = (s0 + o["damping"] ** 4) ** (-1 / 8)
            for a, S in zip(W, st):
                S["D"] = [d * d > o["skew"] * a.size for d in a.shape]
                S["Q"] = [math.sqrt(s0) * (np.ones(d) if dd else np.eye(d)) for d, dd in zip(a.shape, S["D"])]
                S["L"] = [0.0, 0.0]
                S["P"] = [q * q if dd else q.T @ q for q, dd in zip(S["Q"], S["D"])]
        bc = 1 - mom ** t
        upd = o["pu"] >= 1 or rng.random() < o["pu"]                  # fit the factors at this step (psgd_net2's pu: probability of an update)
        for a, c, gg, F, S in zip(W, M, Gs, Fs, st):
            c += (1 - mom) * (gg - c)
            D = (nu * (c / bc) + (1 - nu) * gg) if nest else c / bc
            if upd:
                _fit(S, F, o, rng)
            pre = _PK.pmul(S, D)
            amp = math.sqrt(float((pre * pre).mean()))
            if amp > o["clipa"]:
                pre *= o["clipa"] / amp
                amp = o["clipa"]
            np.clip(pre, -o["clipe"], o["clipe"], out=pre)
            if clip > 0:
                lim = clip * amp
                np.clip(pre, -lim, lim, out=pre)
            a -= o["lr"] * s * pre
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
        if rec.passes() > end:
            return
