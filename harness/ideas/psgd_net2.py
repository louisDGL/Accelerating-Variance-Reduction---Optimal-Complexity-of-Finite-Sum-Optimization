"""psgd_net2: (psgd_net with the code's diagonal sides, knob skew) two published Kronecker preconditioners on the weight matrices of a network, with the knobs of rivals_muon (muon_v2): Adam part (vectors,
and the last matrix if head = 1) with its own step lra, batch b, step schedule to 0 at `hor` passes, warm-up, EMA of the weights; rows reshuffled once
per pass if rr = 1 (a fresh permutation cut in blocks of b), independent batches if rr = 0.

alg = "kron": PSGD with a Kronecker-factored whitening preconditioner (Li 2015, arXiv 1512.04202; Li 2024, arXiv 2402.11858), as in the class KronWhiten
of Li's psgd_torch/psgd.py (Oct 2025) with its default geometry dQ = Q^.5 E Q^1.5. Per matrix G (p x q), Q = (Q1, Q2), P_i = Q_i' Q_i:
  first step: Q_i = sqrt(s) I, s = (max over matrices of mean |g|^4 + damping^4)^(-1/8)   (the code's initial scale set on the fly); L_i = 0;
  a side i with dim_i^2 > skew x numel takes a DIAGONAL Q_i (the code's rule; its default skew = 1: the longer side of a non-square matrix is diagonal,
  skew = inf: both sides dense); a diagonal side: T = row (or column) sums of Pg^2, ell = max(T) + c, Q_i <- Q_i (1 - lrp / L_i (T - c))
  momentum: beta_t = min(t / (1 + t), mom), t = 0, 1, ...;  m <- beta_t m + (1 - beta_t) G
  with probability pu (update first): Pg = P1 (G + damping randn) P2;  for i = 1, 2 with the same Pg:
      T = Pg Pg' (i = 1) or Pg' Pg (i = 2);  c = numel / dim_i;  ell = lb(T) + c;  L_i = max(betaL L_i + (1 - betaL) ell, ell)
      Q_i <- Q_i - lrp / L_i (T Q_i - c Q_i);  then one online Procrustes rotation (procrustes_step2: keeps Q_i near symmetric positive)
      (with probability .01 the two factors are balanced: same max entry)
  pre = P1 m P2;  if rms(pre) > clipa: pre *= clipa / rms(pre);  entries clipped at clipe;  W <- W - lr s(t) pre
  lb(T): a lower bound of the spectral norm by two power steps from the row of largest diagonal (the code: a 32-vector subspace iteration); same for
  the skew generator of the Procrustes step.  Defaults of the code: lrp .1, betaL .9, damping 1e-9, clip (2, 10), pu 1, whiten the gradient,
  precondition the momentum.
alg = "splus": SPlus (Frans, Levine, Abbeel 2025, arXiv 2506.07254), as in kvfrans/splus torch/splus.py:
  m <- b1 m + (1 - b1) G;  u = QL sign(QL' m QR) QR'  (QL, QR: the current bases; identity at the first step)
  L <- b2 L + (1 - b2) G G';  R <- b2 R + (1 - b2) G' G;  at step 1 and every `every` steps (after the update): QL, QR = eigenvectors of L, R
  W <- W - lr s(t) k u,  k = 2 / (p + q) x (p1 + q1) / 2  (the code's shape factor 2 / (p + q), times a constant of the net so that lr is the step of the
  first matrix: same rms (1) as Muon's update; the ratios between layers are the code's).  The code's weight EMA (.999 per step) is replaced by
  muon_v2's EMA knob; its vectors take sign steps at lr x .001, here Adam with lra (muon_v2's Adam part).
Adam part: beta1 .9, beta2 .999, step lra s(t).  Schedule s(t) and EMA exactly as rivals_muon (p = passes / hor capped at 1):
  const 1;  lin 1 - p;  cos (1 + cos(pi p)) / 2;  wsd 1 until p = .8 then linear to 0;  linear warm-up over `warm` passes.
The run ends at hor + 3 ema + .5 passes when the schedule has reached 0 (the point no longer moves but for the EMA's tail)."""
import math

import numpy as np

KNOBS = {"alg": "kron", "lr": 3e-3, "lra": 3e-3, "head": 0, "b": 128, "sched": "lin", "hor": 50.0, "warm": 0.0, "dropf": 0.1, "ema": 0.0, "rr": 1,
         "mom": 0.9, "lrp": 0.1, "skew": 1.0, "betaL": 0.9, "damping": 1e-9, "clipa": 2.0, "clipe": 10.0, "pu": 1.0,
         "b1": 0.9, "b2": 0.999, "every": 100}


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


def lb_spd(A):
    """lower bound of the spectral norm of a symmetric positive semi-definite A: two power steps from its row of largest diagonal"""
    v = A[int(np.argmax(np.diag(A)))].copy()
    for _ in range(2):
        nv = np.linalg.norm(v)
        if nv == 0:
            return 0.0
        v = A @ (v / nv)
    return float(np.linalg.norm(v))


def lb_skew(R):
    """lower bound of the spectral norm of a skew matrix R (power steps on R'R from its row of largest norm)"""
    v = R[int(np.argmax((R * R).sum(1)))].copy()
    for _ in range(2):
        nv = np.linalg.norm(v)
        if nv == 0:
            return 0.0
        v = R.T @ (R @ (v / nv))
    nv = np.linalg.norm(v)
    return 0.0 if nv == 0 else float(np.linalg.norm(R @ (v / nv)))


def procrustes_step2(Q, amax=0.125):
    R = Q.T - Q
    R = R / (lb_skew(R) + 1e-300)
    RQ = R @ Q
    RRQ = R @ RQ
    tr1, tr2 = float(np.trace(RQ)), float(np.trace(RRQ))
    a = min(-tr1 / tr2, amax) if tr2 < 0 else amax
    Q += a * (RQ + 0.5 * a * RRQ)


def pmul(s, X):
    """P1 X P2 with P_i dense or diagonal"""
    P1, P2 = s["P"]
    X = P1[:, None] * X if s["D"][0] else P1 @ X
    return X * P2[None, :] if s["D"][1] else X @ P2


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
    alg = o["alg"]
    rng = np.random.default_rng(np.random.SeedSequence([seed, 7]))
    st = [dict(M=np.zeros_like(a)) for a in W]
    if alg == "splus":
        p1, q1 = W[0].shape
        for a, s in zip(W, st):
            p, q = a.shape
            s.update(L=np.zeros((p, p)), R=np.zeros((q, q)), QL=np.eye(p), QR=np.eye(q), k=2.0 / (p + q) * (p1 + q1) / 2)
    elif alg != "kron":
        raise ValueError(alg)
    ema = o["ema"] > 0
    A = w.copy() if ema else None
    H = max(1.0, o["ema"] * prob.n / b)
    rec.note_memory((4 if ema else 3) * w.size + sum(2 * (a.shape[0] ** 2 + a.shape[1] ** 2) for a in W))
    mv = np.zeros(int(flat.sum()))
    stream = prob.batches(seed, b, "rr") if int(o["rr"]) else prob.batches(seed, b)
    for t, idx in enumerate(stream, 1):
        g = prob.grad(w, idx)
        sc = schedule(o, rec.passes())
        Gs = prob.matrices(g)[:len(W)]
        if alg == "kron":
            if t == 1:
                s0 = max(float(np.mean(G ** 4)) for G in Gs)
                s0 = (s0 + o["damping"] ** 4) ** (-1 / 8)
                for a, s in zip(W, st):
                    s["D"] = [d * d > o["skew"] * a.size for d in a.shape]          # diagonal side (the code's rule size^2 > max_skew numel)
                    s.update(Q=[math.sqrt(s0) * (np.ones(d) if dg else np.eye(d)) for d, dg in zip(a.shape, s["D"])], L=[0.0, 0.0])
                    s["P"] = [q * q if dg else q.T @ q for q, dg in zip(s["Q"], s["D"])]
            beta = min((t - 1) / t, o["mom"])
            upd = o["pu"] >= 1 or rng.random() < o["pu"]
            for a, G, s in zip(W, Gs, st):
                s["M"] *= beta
                s["M"] += (1 - beta) * G
                if upd:
                    damp = o["damping"] + np.finfo(G.dtype).eps * np.abs(G)
                    Pg = pmul(s, G + damp * rng.standard_normal(G.shape))
                    n = G.size
                    for i in (0, 1):
                        q = s["Q"][i]
                        c = n / q.shape[0]
                        if s["D"][i]:
                            T = (Pg * Pg).sum(1 - i)
                            ell = float(T.max()) + c
                            s["L"][i] = max(o["betaL"] * s["L"][i] + (1 - o["betaL"]) * ell, ell)
                            q *= 1 - o["lrp"] / s["L"][i] * (T - c)
                            continue
                        T = Pg @ Pg.T if i == 0 else Pg.T @ Pg
                        ell = lb_spd(T) + c
                        s["L"][i] = max(o["betaL"] * s["L"][i] + (1 - o["betaL"]) * ell, ell)
                        q -= o["lrp"] / s["L"][i] * (T @ q - c * q)
                        procrustes_step2(q)
                    if rng.random() < 0.01:
                        nm = [float(np.abs(q).max()) for q in s["Q"]]
                        gm = math.sqrt(nm[0] * nm[1])
                        for q, z in zip(s["Q"], nm):
                            q *= gm / z
                    s["P"] = [q * q if dg else q.T @ q for q, dg in zip(s["Q"], s["D"])]
                pre = pmul(s, s["M"])
                amp = math.sqrt(float((pre * pre).mean()))
                if amp > o["clipa"]:
                    pre *= o["clipa"] / amp
                np.clip(pre, -o["clipe"], o["clipe"], out=pre)
                a -= o["lr"] * sc * pre
        else:
            b1, b2 = o["b1"], o["b2"]
            for a, G, s in zip(W, Gs, st):
                s["M"] += (1 - b1) * (G - s["M"])
                u = s["QL"] @ np.sign(s["QL"].T @ s["M"] @ s["QR"]) @ s["QR"].T
                s["L"] += (1 - b2) * (G @ G.T - s["L"])
                s["R"] += (1 - b2) * (G.T @ G - s["R"])
                if t == 1 or t % int(o["every"]) == 0:
                    s["QL"] = np.linalg.eigh(s["L"] + 1e-30 * np.eye(len(s["L"])))[1]
                    s["QR"] = np.linalg.eigh(s["R"] + 1e-30 * np.eye(len(s["R"])))[1]
                a -= o["lr"] * sc * s["k"] * u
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
        if o["sched"] in ("lin", "cos", "wsd") and rec.passes() > o["hor"] + 3 * o["ema"] + 0.5:
            return
