"""rampnet_net: Adam or Muon on networks, with Ramp's end-of-pass extrapolation and restart (ideas/ramp_v2.py), or with the usual averages (EMA, Lookahead, schedule-free) as rivals.

Base (base=0 Adam, base=1 Muon as in methods/adam.py and methods/muon.py), batch b, step lr decayed linearly to last * lr at the end of the budget.
Add-ons, at the end of each block of `per` passes (per = 1: Ramp's pass), with D_T = W_T - W_{T-1} the displacement of the block and <.,.> the inner product
weighted by Adam's sqrt(v_hat) + eps (the inverse of its diagonal metric; plain for Muon):
  mom > 0: if <D_T, D_{T-1}> > 0, W += mom D_T (no read). The optimizer's moments are left as they are.
  rst = 1: Ramp's restart as a multiplier of the step, f = Te / T: Te and T grow by one per block; if <D_T, D_{T-1}> < 0, Te = max(1, Te / 2, rfloor (T - 1)).
Rival schedule: drop > 0 halves the step once after `drop` passes (what the restart ends up doing, see the agent's notes).
Rivals (avg): 1 EMA of the weights over `ema` passes (weight max(1/t, 1/H)), the EMA is returned; 2 Lookahead (Zhang et al. 2019): every la_k steps
slow += la_a (fast - slow), fast = slow, slow returned; 3 schedule-free Adam (Defazio et al. 2024, base 0 only): gradient at y = (1 - beta1) z + beta1 x,
z moves by Adam's step without momentum, x = average of z with weights lr_t^2, x returned; warm-up of the step over `warm` of the budget."""
import numpy as np

KNOBS = {"base": 0, "lr": 3e-3, "last": 1.0, "b": 128, "beta1": 0.9, "beta2": 0.999, "eps": 1e-8, "momentum": 0.95, "vectors": 1.0,
         "mom": 0.0, "per": 1.0, "rst": 0, "rfloor": 0.5,
         "avg": 0, "ema": 0.5, "la_k": 5, "la_a": 0.5, "warm": 0.0, "drop": 0.0}


def polar(M):
    if M.shape[0] > M.shape[1]:
        return polar(M.T).T
    e, Q = np.linalg.eigh(M @ M.T)
    e = np.maximum(e, 1e-12 * e[-1] + 1e-300)
    return (Q / np.sqrt(e)) @ (Q.T @ M)


def run(prob, o, seed, rec):
    b = int(o["b"]) or prob.b
    n = prob.n
    w = prob.start(seed)
    m, v = np.zeros_like(w), np.zeros_like(w)
    b1, b2, eps = o["beta1"], o["beta2"], o["eps"]
    muon = int(o["base"]) == 1
    avg = int(o["avg"])
    if muon:
        W, M = prob.matrices(w), prob.matrices(m)
        flat = np.ones(w.shape, bool)
        for x in prob.matrices(flat):
            x[...] = False
        b1 = o["momentum"]
    spp = n / b                                                          # steps per pass
    blk = max(1, int(round(o["per"] * spp)))
    T, Te, Wp, Dp = 1, 1.0, w.copy(), None
    A = w.copy()                                                         # EMA, slow weights, or x of schedule-free
    if avg == 3:
        z, sw = w.copy(), 0.0
    rec.note_memory(4 * w.size)
    H = max(1.0, o["ema"] * spp)
    for t, idx in enumerate(prob.batches(seed, b), 1):
        sched = 1 - (1 - o["last"]) * min(1.0, rec.passes() / rec.budget)
        f = Te / T if o["rst"] else 1.0
        if o["drop"] > 0 and rec.passes() >= o["drop"]:                   # rival schedule: the step halved once, after `drop` passes
            f *= 0.5
        lr = o["lr"] * sched * f
        if avg == 3:                                                     # schedule-free Adam
            y = (1 - b1) * z + b1 * A
            g = prob.grad(y, idx)
            v += (1 - b2) * (g * g - v)
            wu = min(1.0, t / max(1.0, o["warm"] * rec.budget * spp)) if o["warm"] > 0 else 1.0
            lt = o["lr"] * wu
            z -= lt * g / (np.sqrt(v / (1 - b2 ** t)) + eps)
            sw += lt * lt
            c = lt * lt / sw
            A += c * (z - A)
            if rec(A):
                return
            continue
        g = prob.grad(w, idx)
        m += (1 - b1) * (g - m)
        if muon:
            v[flat] += 0.001 * (g[flat] ** 2 - v[flat])
            step = lr / (1 - b1 ** t)
            for a, c in zip(W, M):
                a -= step * np.sqrt(max(a.shape)) * polar(c)
            w[flat] -= step * o["vectors"] * m[flat] / (np.sqrt(v[flat] / (1 - 0.999 ** t)) + 1e-8)
        else:
            v += (1 - b2) * (g * g - v)
            w -= lr / (1 - b1 ** t) * m / (np.sqrt(v / (1 - b2 ** t)) + eps)
        if t % blk == 0 and (o["mom"] > 0 or o["rst"]):                 # end of a block: Ramp's two lines
            D = w - Wp
            if Dp is not None:
                q = 1.0 if muon else np.sqrt(v / (1 - b2 ** t)) + eps
                dd = float((D * Dp * q).sum())
                if o["rst"] and dd < 0:
                    Te = max(1.0, Te / 2, o["rfloor"] * (T - 1))
                if o["mom"] > 0 and dd > 0:
                    w += o["mom"] * D
                rec.log(dd=dd, f=f, cos=dd / np.sqrt(float((D * D * q).sum()) * float((Dp * Dp * q).sum()) + 1e-300))
            T += 1
            Te += 1
            Dp, Wp = D, w.copy()
        if avg == 1:
            A += max(1.0 / t, 1.0 / H) * (w - A)
            out = A
        elif avg == 2:
            if t % int(o["la_k"]) == 0:
                A += o["la_a"] * (w - A)
                w[:] = A
            out = A
        else:
            out = w
        if rec(out):
            return
