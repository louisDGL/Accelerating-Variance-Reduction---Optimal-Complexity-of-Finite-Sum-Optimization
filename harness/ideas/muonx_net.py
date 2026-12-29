"""muonx_net: published variants of Muon on the networks, on top of the rival structure of rivals_muon (same knobs, same schedules, same Adam part).

Each weight matrix W (out x in) other than the head, gradient g:
  mars > 0 (MARS-approx, Yuan et al. 2024): c = g + mars * mom / (1 - mom) * (g - g_prev), g_prev = the previous batch's gradient (no extra read); else c = g.
  M <- mom M + (1 - mom) c;  D = nu M + (1 - nu) c if nest else M (nu = mom unless the knob nu >= 0: QHM);  D /= 1 - mom^t;  if sgn: D = sign(D)  (AdaMuon's sign-stabilized input).
  O = polar(D) (exact), then by var:
    muon: U = sqrt(max dim) O                                                    (RMS 1; Moonlight's 0.2 sqrt(max dim) up to the step)
    nor : v <- b2n v + (1 - b2n) mean over columns of O*O (one number per output neuron);  O / (sqrt v + 1e-8), rescaled to RMS 1   (NorMuon, 2025)
    ada : V <- b2n V + (1 - b2n) O*O (one number per entry);  O / (sqrt V + 1e-8), rescaled to RMS 1                                   (AdaMuon, 2025)
    pg  : U = sqrt(max dim) O * (nuc(D) / nuc(D_1))^pgp, nuc = sum of singular values, D_1 = this layer's first D                      (PolarGrad/PolarMuon,
          2025: the step times the nuclear norm; divided here by the layer's first nuclear norm so that the step keeps the scale of Muon's)
    sc  : Scion (Pethick et al. 2025) layer norms: first layer max(1, sqrt(out/in)) O, hidden sqrt(out/in) O, both divided by one constant so that the
          geometric mean of their RMS is 1; the last layer (head forced to 0) by rl * sign(D) (last = sign) or rl * sqrt(in) D_i / |D_i| per row (last = row)
  clip > 0: entries of U clipped at clip * rms(U);  W -= lr s(t) U;  wd > 0 (decoupled, Moonlight / AdamW): W -= lra s(t) wd W (matrices only).
Vectors (and the head if head = 1): Adam, beta1 = max(.9, mom), beta2 = .999, step lra s(t).  Schedules and EMA as in rivals_muon.
var = muon, wd = 0, mars = 0, sgn = 0 is rivals_muon exactly."""
import math

import numpy as np

KNOBS = {"lr": 1e-3, "mom": 0.95, "nest": 0, "clip": 0.0, "lra": 1e-3, "head": 0, "b": 128, "sched": "lin", "hor": 50.0, "warm": 0.0, "dropf": 0.1,
         "ema": 0.0, "var": "muon", "b2n": 0.95, "sgn": 0, "wd": 0.0, "pgp": 1.0, "last": "sign", "rl": 1.0, "mars": 0.0, "nu": -1.0}


def polar(M):
    """(U V^T, sum of singular values) of M = U S V^T, by the smaller of its two squares."""
    if M.shape[0] > M.shape[1]:
        P, n = polar(M.T)
        return P.T, n
    e, Q = np.linalg.eigh(M @ M.T)
    e = np.maximum(e, 1e-12 * e[-1] + 1e-300)
    return (Q / np.sqrt(e)) @ (Q.T @ M), float(np.sqrt(e).sum())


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
    var = o["var"]
    head = 0 if var == "sc" else int(o["head"])
    w = prob.start(seed)
    m, v = np.zeros_like(w), np.zeros_like(w)
    W, M = prob.matrices(w), prob.matrices(m)                                     # views: changing a matrix changes w
    flat = np.ones(w.shape, bool)
    mats = prob.matrices(flat)
    for x in (mats[:-1] if head else mats):
        x[...] = False
    if head:
        W, M = W[:-1], M[:-1]
    L = len(W)
    mom, nest, clip, b2n, mars, wd = o["mom"], int(o["nest"]), o["clip"], o["b2n"], o["mars"], o["wd"]
    sc_last = var == "sc"
    if var == "sc":                                                               # Scion scales of the polar layers (all but the last), one common constant
        sh = [a.shape for a in W]
        s = [max(1.0, math.sqrt(q[0] / q[1])) if i == 0 else math.sqrt(q[0] / q[1]) for i, q in enumerate(sh[:-1])]
        rms = [si / math.sqrt(max(q)) for si, q in zip(s, sh[:-1])]
        gm = math.exp(sum(math.log(r) for r in rms) / max(1, len(rms))) if rms else 1.0
        scale = [si / gm for si in s] + [None]
    st = [dict() for _ in W]
    b1 = max(0.9, mom)
    mv = np.zeros(int(flat.sum()))                                                # first moment of the Adam part
    ema = o["ema"] > 0
    A = w.copy() if ema else None
    H = max(1.0, o["ema"] * prob.n / b)
    rec.note_memory((3 if ema else 2) * w.size)
    for t, idx in enumerate(prob.batches(seed, b), 1):
        g = prob.grad(w, idx)
        s_t = schedule(o, rec.passes())
        for li, (a, c, gg) in enumerate(zip(W, M, prob.matrices(g)[:L])):
            z = st[li]
            cg = gg
            if mars > 0:
                if "prev" in z:
                    cg = gg + (mars * mom / (1 - mom)) * (gg - z["prev"])
                z["prev"] = gg.copy()
            c += (1 - mom) * (cg - c)
            nu = mom if o["nu"] < 0 else o["nu"]                                  # nu >= 0: quasi-hyperbolic weight (Ma and Yarats 2019)
            D = (nu * c + (1 - nu) * cg) if nest else c
            D = D / (1 - mom ** t)
            if int(o["sgn"]):
                D = np.sign(D)
            if sc_last and li == L - 1:                                           # Scion's last layer: sign or row normalization
                if o["last"] == "row":
                    U = (o["rl"] * math.sqrt(a.shape[1])) * D / (np.sqrt((D * D).sum(1, keepdims=True)) + 1e-30)
                else:
                    U = o["rl"] * np.sign(D)
            else:
                O, nuc = polar(D)
                if var == "nor":
                    z["v"] = (1 - b2n) * (O * O).mean(1) + (b2n * z["v"] if "v" in z else 0.0)
                    O = O / (np.sqrt(z["v"])[:, None] + 1e-8)
                    U = O * (math.sqrt(O.size) / (np.sqrt((O * O).sum()) + 1e-30))
                elif var == "ada":
                    z["V"] = (1 - b2n) * (O * O) + (b2n * z["V"] if "V" in z else 0.0)
                    O = O / (np.sqrt(z["V"]) + 1e-8)
                    U = O * (math.sqrt(O.size) / (np.sqrt((O * O).sum()) + 1e-30))
                elif var == "sc":
                    U = scale[li] * O                                            # RMS = s / (gm sqrt(max dim)): geometric mean 1 over these layers
                else:
                    U = math.sqrt(max(a.shape)) * O
                    if var == "pg":
                        if "n0" not in z:
                            z["n0"] = max(nuc, 1e-30)
                        U = U * (nuc / z["n0"]) ** o["pgp"]
            if clip > 0:
                lim = clip * math.sqrt(float((U * U).mean()))
                np.clip(U, -lim, lim, out=U)
            a -= o["lr"] * s_t * U
            if wd > 0:
                a *= 1 - o["lra"] * s_t * wd
        gf = g[flat]
        mv += (1 - b1) * (gf - mv)
        v[flat] += 0.001 * (gf * gf - v[flat])
        w[flat] -= o["lra"] * s_t * (mv / (1 - b1 ** t)) / (np.sqrt(v[flat] / (1 - 0.999 ** t)) + 1e-8)
        out = w
        if ema:
            A += max(1.0 / t, 1.0 / H) * (w - A)
            out = A
        if rec(out):
            return
