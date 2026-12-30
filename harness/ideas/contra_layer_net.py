"""contra_layer_net: copy of layer_net.py (agent `layer`) for its contradictor, with two knobs added (defaults leave layer_net unchanged):
  rr  1: rows by random reshuffling (a fresh permutation per pass cut into consecutive blocks of the current batch size; with bend the block
      size follows the ramp), instead of independent batches.
  lm  "" or comma-separated multipliers of the polar step per weight matrix (prob.matrices order), applied after the scale rule.
layer_net: one choice per layer on top of the grid-tuned Muon of agent `rivals` (rivals_muon.py, same knobs, same defaults).

Added knobs:
  mask   '' = the split of rivals_muon (head knob); else one character per weight matrix (prob.matrices order): '1' Muon, '0' Adam (step lra s(t)).
  scale  'rms' (rivals_muon: U = sqrt(max dim) polar(D), entries of rms 1) or 'spec': U = c sqrt(out / in) polar(D), spectral norm proportional to
         sqrt(fan_out / fan_in) (Bernstein et al. 2024, modular norm / Large et al. 2024); c = mean sqrt(max dim) / mean sqrt(out / in) over the Muon
         matrices, so that lr keeps the same range.  'jordan': c sqrt(max(1, out / in)), the factor of the Muon reference code (Jordan et al. 2024), same c rule.
  lrh    > 0: the matrices trained by Adam get this step (absolute, times s(t)) instead of lra (the vectors keep lra).
  lamb   1: trust ratio of LAMB (You et al. 2019) on each matrix trained by Adam: u = Adam's update, step lra s(t) |W| / |u| (vectors: no ratio).
  vp     1 (squared error, dense chain only): variable projection of the last layer (Golub and Pereyra 1973): its matrix and offset are the ridge
         least-squares fit of the targets on the last hidden activations, from statistics S = sum [a,1]^T [a,1], P = sum [a,1]^T t over the rows read,
         forgotten with a half-life of `vpw` passes; solved every `vpk` steps (a 49 x 49 system for auto). The rows come with the gradient of the step
         (vpg > 0: the half-life grows, max(vpw, vpg x passes), so that the head's sampling noise falls as the step decays)
         (prob.factors: one read per row, the gradient is rebuilt from the factors), so the solve costs no read; its arithmetic is O(h^2 (h + d_out)).
"""
import math

import numpy as np

KNOBS = {"lr": 1e-3, "mom": 0.95, "nest": 0, "clip": 0.0, "lra": 1e-3, "head": 0, "b": 128, "sched": "lin", "hor": 50.0, "warm": 0.0, "dropf": 0.1,
         "ema": 0.0, "bend": 0, "rhor": 0.0, "mask": "", "scale": "rms", "lamb": 0, "vp": 0, "vpw": 0.5, "vpk": 1, "lrh": 0.0, "vpg": 0.0, "rr": 0, "lm": ""}


def polar(M):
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
        if int(o["rr"]):
            yield from prob.batches(seed, b, "rr")
        else:
            yield from prob.batches(seed, b)
        return
    draw = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[0])
    e, R = int(o["bend"]), (o["rhor"] or o["hor"])
    perm, at = None, prob.n
    while True:
        bt = min(max(int(round(b * (e / b) ** min(1.0, rec.passes() / R))), 1), prob.n)
        if not int(o["rr"]):
            yield draw.choice(prob.n, bt, replace=False, shuffle=False)
            continue
        if at >= prob.n:
            perm, at = draw.permutation(prob.n), 0
        yield perm[at:at + bt]
        at += bt


def run(prob, o, seed, rec):
    b = int(o["b"]) or prob.b
    w = prob.start(seed)
    m, v = np.zeros_like(w), np.zeros_like(w)
    Wall, Mall = prob.matrices(w), prob.matrices(m)
    nm = len(Wall)
    mask = o["mask"] or ("1" * (nm - 1) + ("0" if int(o["head"]) else "1"))
    assert len(mask) == nm, f"mask needs {nm} characters"
    vp = int(o["vp"])
    if vp:
        mask = mask[:-1] + "0"                                                    # the last layer is solved, not stepped
    flat = np.ones(w.shape, bool)
    fm = prob.matrices(flat)
    mu = [i for i in range(nm) if mask[i] == "1"]
    for i in mu:
        fm[i][...] = False
    # positions of the matrices in w (for the gradient rebuilt from the factors and for LAMB)
    base = w.__array_interface__["data"][0]
    pos = [(x.__array_interface__["data"][0] - base) // w.itemsize for x in Wall]
    if vp:
        Wl = Wall[-1]
        cpos = pos[-1] + Wl.size                                                  # the offset of the last Dense follows its matrix
        flat[pos[-1]:cpos + Wl.shape[0]] = False                                  # neither Muon nor Adam for the last layer
        h1 = Wl.shape[1] + 1
        S, P, wt = np.zeros((h1, h1)), np.zeros((h1, Wl.shape[0])), 0.0
        rho = 0.5 ** (b / (o["vpw"] * prob.n)) if o["vpw"] > 0 else 1.0
    if o["scale"] in ("spec", "jordan") and mu:
        r = {i: Wall[i].shape[0] / Wall[i].shape[1] for i in mu}
        if o["scale"] == "jordan":                                                # Muon reference code: sqrt(max(1, out / in))
            r = {i: max(1.0, x) for i, x in r.items()}
        c = np.mean([math.sqrt(max(Wall[i].shape)) for i in mu]) / np.mean([math.sqrt(r[i]) for i in mu])
        fac = {i: c * math.sqrt(r[i]) for i in mu}
    else:
        fac = {i: math.sqrt(max(Wall[i].shape)) for i in mu}
    if o["lm"]:
        lmv = [float(x) for x in str(o["lm"]).split(",")]
        assert len(lmv) == nm, f"lm needs {nm} numbers"
        fac = {i: f * lmv[i] for i, f in fac.items()}
    lamb = int(o["lamb"])
    adm = [i for i in range(nm) if mask[i] == "0" and not (vp and i == nm - 1)]
    mom, nest, clip = o["mom"], int(o["nest"]), o["clip"]
    b1 = max(0.9, mom)
    mv = np.zeros(int(flat.sum()))
    idxf = np.flatnonzero(flat)
    step = o["lra"]
    if o["lrh"] > 0:                                                              # own Adam step for the matrices trained by Adam
        sv = np.full(w.shape, o["lra"])
        for i in adm:
            sv[pos[i]:pos[i] + Wall[i].size] = o["lrh"]
        step = sv[idxf]
    ema = o["ema"] > 0
    A = w.copy() if ema else None
    H = max(1.0, o["ema"] * prob.n / b)
    rec.note_memory((3 if ema else 2) * w.size)
    for t, idx in enumerate(stream(prob, o, seed, rec, b), 1):
        if vp:
            F = prob.factors(w, idx)[::-1]                                        # first layer first; charges len(idx)
            g = np.zeros_like(w)
            gm = prob.matrices(g)
            for k, (G, Aa) in enumerate(F):
                gm[k][...] = G.T @ Aa / len(idx)
                o0 = pos[k] + Wall[k].size
                g[o0:o0 + Wall[k].shape[0]] = G.sum(axis=0) / len(idx)
            g += prob.lam * w
            G, Aa = F[-1]
            T = Aa @ Wl.T + w[cpos:cpos + Wl.shape[0]] - G                         # the targets of the rows (G = Z - target)
            A1 = np.hstack([Aa, np.ones((len(Aa), 1))])
            if o["vpg"] > 0:                                                      # half-life growing with the passes: max(vpw, vpg x passes)
                rho = 0.5 ** (b / (max(o["vpw"], o["vpg"] * rec.passes()) * prob.n))
            S *= rho
            P *= rho
            wt = rho * wt + len(Aa)
            S += A1.T @ A1
            P += A1.T @ T
        else:
            g = prob.grad(w, idx)
        s = schedule(o, rec.passes())
        for i in mu:
            a, cc, gg = Wall[i], Mall[i], prob.matrices(g)[i]
            cc += (1 - mom) * (gg - cc)
            D = (mom * cc + (1 - mom) * gg) if nest else cc
            U = fac[i] * polar(D / (1 - mom ** t))
            if clip > 0:
                lim = clip * math.sqrt(float((U * U).mean()))
                np.clip(U, -lim, lim, out=U)
            a -= o["lr"] * s * U
        gf = g[idxf]
        mv += (1 - b1) * (gf - mv)
        v[idxf] += 0.001 * (gf * gf - v[idxf])
        u = (mv / (1 - b1 ** t)) / (np.sqrt(v[idxf] / (1 - 0.999 ** t)) + 1e-8)
        if lamb:
            U2 = np.zeros_like(w)
            U2[idxf] = u
            for i in adm:
                ui = U2[pos[i]:pos[i] + Wall[i].size]
                nw, nu = np.linalg.norm(Wall[i]), np.linalg.norm(ui)
                if nw > 0 and nu > 0:
                    ui *= nw / nu
            u = U2[idxf]
        w[idxf] -= (step * s) * u
        if vp and t % int(o["vpk"]) == 0 and wt >= 4 * h1:
            M2 = S / wt
            M2[np.diag_indices(h1)] += prob.lam
            th = np.linalg.solve(M2, P / wt)                                      # (h + 1) x d_out
            Wl[...] = th[:-1].T
            w[cpos:cpos + Wl.shape[0]] = th[-1]
        out = w
        if ema:
            A += max(1.0 / t, 1.0 / H) * (w - A)
            out = A
        if rec(out):
            return
