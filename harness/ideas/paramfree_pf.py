"""paramfree_pf: published tuning-free (or default-step) optimizers, run at their published defaults on the networks, as a baseline that needs no tuning.

alg (one per run; all at batch b, nothing tuned):
  adam     Adam, lr 1e-3, betas (.9, .999), eps 1e-8, constant step (the usual library default).
  sf       schedule-free AdamW (Defazio et al. 2024), lr .0025 (library default), betas (.9, .999), no warm-up, weight_lr_power 2:
           y = (1 - b1) z + b1 x;  g at y;  v <- b2 v + (1 - b2) g^2;  l_t = lr sqrt(1 - b2^t);  z -= l_t g / (sqrt v + eps);
           c = l_t^2 / sum l_i^2;  x <- (1 - c) x + c z;  x is the returned point.
  prodigy  Prodigy, Adam form (Mishchenko and Defazio 2023), lr 1, betas (.9, .999), beta3 = sqrt(b2), d0 1e-6, no bias correction:
           r <- b3 r + (d/d0) d lr <g, w0 - w>;  s <- b3 s + (d/d0) d lr g;  m <- b1 m + (1 - b1) d g;  v <- b2 v + (1 - b2) d^2 g^2;
           d <- max(d, r / |s|_1);  w -= d lr m / (sqrt v + d eps)  (d lr of the step taken before the update of d, as the reference code).
  dadapt   D-Adaptation, Adam form (Defazio and Mishchenko 2023), lr 1, betas (.9, .999), d0 1e-6:
           num <- sqrt(b2) num + (1 - sqrt(b2)) d lr <g, s / (sqrt v + eps)>;  m <- b1 m + (1 - b1) d lr g;  v <- b2 v + (1 - b2) g^2;
           s <- sqrt(b2) s + (1 - sqrt(b2)) d lr g;  d <- max(d, num / ((1 - sqrt(b2)) |s|_1));  w -= m / (sqrt v + eps).
  dog      DoG (Ivgi et al. 2023): w -= eta g, eta = max(r_eps, max_i |w_i - w_0|) / sqrt(sum_i |g_i|^2), r_eps = 1e-6 (1 + |w_0|);
           the returned point is the polynomial average xbar <- (1 - a) xbar + a w, a = (gamma + 1) / (t + gamma), gamma = 8 (as the paper evaluates).
  ldog     L-DoG: the same per group (each weight matrix of prob.matrices is one group, all the vectors together one more group).
  mech     Mechanic (Cutkosky et al. 2023) on Adam's unit-step update u = -m_hat / (sqrt(v_hat) + eps): w = w_ref + s Delta, Delta <- Delta + u;
           h = <Delta, g + lam s |g| w / |w|> (lam .01, s the current scale; Algorithm 1 of the paper, read on arXiv); for each beta_j in (.9, .99, ..., .999999): m_j = max(beta_j m_j, |h|), v_j = beta_j^2 v_j + h^2,
           r_j = max(0, beta_j r_j - s_j h), s_j = (s_init / 6 m_j + r_j) / (sqrt(v_j) + eps); s = sum_j s_j; s_init 1e-8.
  sps      SPS_max (Loizou et al. 2021), f* = 0 (the loss is >= 0): eta = min(f_B(w) / (c |g|^2), 2^(b/n) eta_prev), c = .2 (their deep-learning value), eta_0 1; plain SGD.
  sls      stochastic Armijo line search (Vaswani et al. 2019): eta <- 2^(b/n) eta_prev, then eta <- .9 eta until f_B(w - eta g) <= f_B(w) - .1 eta |g|^2; plain SGD.
           Each trial is one forward pass on the batch: it is charged one read per row (prob.loss).
  pmuon    a trial, not a published method: mN8's direction (Nesterov .8, polar, entries clipped at 2 rms) for each weight matrix, with a step d_W found as in
           Prodigy but in the spectral norm: r <- b3 r + (d/d0) d <G, W0 - W>, S <- b3 S + (d/d0) d G, d_W <- max(d_W, r / |S|_nuclear),
           W -= d_W clip(polar(D)) (|polar|_op = 1, so d_W is a distance per step in the operator norm); the vectors by Prodigy (Adam form) with their own d.
sched: const, or cos (cosine of the step multiplier to 0 at `hor` passes; for prodigy and dadapt as their papers advise). b: batch."""
import math

import numpy as np

KNOBS = {"alg": "prodigy", "b": 128, "sched": "const", "hor": 50.0}


def mult(o, passes):
    if o["sched"] == "cos":
        return 0.5 * (1 + math.cos(math.pi * min(1.0, passes / o["hor"])))
    return 1.0


def groups(prob, w):
    """Group number of each coordinate: one per weight matrix, then one for all the vectors."""
    gid = np.full(w.size, -1, dtype=np.int64)
    base = w.__array_interface__["data"][0]
    for k, M in enumerate(prob.matrices(w)):
        a = (M.__array_interface__["data"][0] - base) // w.itemsize
        gid[a:a + M.size] = k
    gid[gid < 0] = gid.max() + 1
    return gid


def run(prob, o, seed, rec):
    alg, b, n = o["alg"], int(o["b"]) or prob.b, prob.n
    w = prob.start(seed).astype(float).copy()
    rec.note_memory(5 * w.size)
    t = 0
    if alg == "adam":
        m, v = np.zeros_like(w), np.zeros_like(w)
        for idx in prob.batches(seed, b):
            t += 1
            g = prob.grad(w, idx)
            m += 0.1 * (g - m)
            v += 0.001 * (g * g - v)
            w -= 1e-3 * mult(o, rec.passes()) * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
            if rec(w):
                return
    if alg == "sf":
        z, x, v, sw = w.copy(), w.copy(), np.zeros_like(w), 0.0
        for idx in prob.batches(seed, b):
            t += 1
            y = 0.1 * z + 0.9 * x
            g = prob.grad(y, idx)
            v = 0.999 * v + 0.001 * g * g
            lt = 0.0025 * math.sqrt(1 - 0.999 ** t)
            z -= lt * g / (np.sqrt(v) + 1e-8)
            sw += lt * lt
            x += (lt * lt / sw) * (z - x)
            if rec(x):
                return
    if alg == "prodigy":
        w0, s, m, v = w.copy(), np.zeros_like(w), np.zeros_like(w), np.zeros_like(w)
        d, d0, r, b1, b2 = 1e-6, 1e-6, 0.0, 0.9, 0.999
        b3 = math.sqrt(b2)
        for idx in prob.batches(seed, b):
            g = prob.grad(w, idx)
            dlr = d * mult(o, rec.passes())
            r = b3 * r + (d / d0) * dlr * float(g @ (w0 - w))
            m = b1 * m + (1 - b1) * d * g
            v = b2 * v + (1 - b2) * d * d * g * g
            s = b3 * s + (d / d0) * dlr * g
            den = float(np.abs(s).sum())
            if den > 0 and dlr > 0:
                d = max(d, r / den)
            w -= dlr * m / (np.sqrt(v) + d * 1e-8)
            rec.log(d=d)
            if rec(w):
                return
    if alg == "dadapt":
        s, m, v = np.zeros_like(w), np.zeros_like(w), np.zeros_like(w)
        d, num, b1, b2 = 1e-6, 0.0, 0.9, 0.999
        q = math.sqrt(b2)
        for idx in prob.batches(seed, b):
            g = prob.grad(w, idx)
            dlr = d * mult(o, rec.passes())
            m = b1 * m + (1 - b1) * dlr * g
            v = b2 * v + (1 - b2) * g * g
            num = q * num + (1 - q) * dlr * float(g @ (s / (np.sqrt(v) + 1e-8)))     # A from the new v, s before its update (Algorithm 5)
            s = q * s + (1 - q) * dlr * g
            l1 = float(np.abs(s).sum())
            if l1 > 0 and dlr > 0:
                d = max(d, num / ((1 - q) * l1))
            w -= m / (np.sqrt(v) + 1e-8)
            rec.log(d=d)
            if rec(w):
                return
    if alg in ("dog", "ldog"):
        w0 = w.copy()
        gid = groups(prob, w) if alg == "ldog" else np.zeros(w.size, dtype=np.int64)
        K = int(gid.max()) + 1
        r0 = np.array([1e-6 * (1 + math.sqrt(float(np.sum(w0[gid == k] ** 2)))) for k in range(K)])
        rbar, G2, avg = r0.copy(), np.zeros(K), w.copy()
        for idx in prob.batches(seed, b):
            t += 1
            g = prob.grad(w, idx)
            rbar = np.maximum(rbar, np.sqrt(np.bincount(gid, (w - w0) ** 2, minlength=K)))
            G2 += np.bincount(gid, g * g, minlength=K)
            eta = rbar / np.sqrt(G2 + 1e-300)
            w -= eta[gid] * g
            a = 9.0 / (t + 8.0)
            avg += a * (w - avg)
            if rec(avg):
                return
    if alg == "mech":
        ref, D, m, v = w.copy(), np.zeros_like(w), np.zeros_like(w), np.zeros_like(w)
        betas = np.array([0.9, 0.99, 0.999, 0.9999, 0.99999, 0.999999])
        mj, vj, rj, sj = np.zeros(6), np.zeros(6), np.zeros(6), np.zeros(6)
        S = 0.0
        for idx in prob.batches(seed, b):
            t += 1
            g = prob.grad(w, idx)
            nw = math.sqrt(float(w @ w)) + 1e-30
            h = float(D @ g) + 0.01 * S * math.sqrt(float(g @ g)) * float(D @ w) / nw
            m += 0.1 * (g - m)
            v += 0.001 * (g * g - v)
            D -= (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
            mj = np.maximum(betas * mj, abs(h))
            vj = betas ** 2 * vj + h * h
            rj = np.maximum(0.0, betas * rj - sj * h)
            sj = (1e-8 / 6 * mj + rj) / (np.sqrt(vj) + 1e-8)
            S = float(sj.sum())
            w = ref + S * D
            rec.log(s=S)
            if rec(w):
                return
    if alg in ("sps", "sls"):
        eta, grow = 1.0, 2.0 ** (b / n)
        for idx in prob.batches(seed, b):
            f, g = prob.loss_grad(w, idx)
            gg = float(g @ g) + 1e-30
            if alg == "sps":
                eta = min(f / (0.2 * gg), grow * eta)
            else:
                eta *= grow
                for _ in range(100):
                    if rec.room(len(idx)) is False:
                        break
                    if prob.loss(w - eta * g, idx) <= f - 0.1 * eta * gg:
                        break
                    eta *= 0.9
            w -= eta * g
            rec.log(step=eta)
            if rec(w):
                return
    if alg == "pmuon":                                               # Prodigy's distance estimate in the spectral norm, on mN8's direction (a trial, not published)
        Ws, flat = prob.matrices(w), np.ones(w.size, bool)
        for x in prob.matrices(flat):
            x[...] = False
        W0 = [x.copy() for x in Ws]
        S, Mo = [np.zeros_like(x) for x in Ws], [np.zeros_like(x) for x in Ws]
        dj, rj = [1e-6] * len(Ws), [0.0] * len(Ws)
        d0, b3 = 1e-6, math.sqrt(0.999)
        w0v, sv, mv, vv, dv, rv = w[flat].copy(), np.zeros(flat.sum()), np.zeros(flat.sum()), np.zeros(flat.sum()), 1e-6, 0.0
        for idx in prob.batches(seed, b):
            g = prob.grad(w, idx)
            f = mult(o, rec.passes())
            for j, (Wm, G) in enumerate(zip(Ws, prob.matrices(g))):
                d = dj[j]
                rj[j] = b3 * rj[j] + (d / d0) * d * f * float((G * (W0[j] - Wm)).sum())
                S[j] = b3 * S[j] + (d / d0) * d * f * G
                A = S[j] @ S[j].T if S[j].shape[0] <= S[j].shape[1] else S[j].T @ S[j]
                nuc = float(np.sqrt(np.maximum(np.linalg.eigvalsh(A), 0)).sum())
                if nuc > 0 and f > 0:
                    dj[j] = max(d, rj[j] / nuc)
                Mo[j] += 0.2 * (G - Mo[j])
                U = polar(0.8 * Mo[j] + 0.2 * G)
                c = 2 * math.sqrt(float((U * U).mean()))
                Wm -= d * f * np.clip(U, -c, c)
            gv, x = g[flat], w[flat]
            rv = b3 * rv + (dv / d0) * dv * f * float(gv @ (w0v - x))
            mv = 0.9 * mv + 0.1 * dv * gv
            vv = 0.999 * vv + 0.001 * dv * dv * gv * gv
            sv = b3 * sv + (dv / d0) * dv * f * gv
            step, den = dv * f, float(np.abs(sv).sum())
            if den > 0 and f > 0:
                dv = max(dv, rv / den)
            w[flat] = x - step * mv / (np.sqrt(vv) + dv * 1e-8)
            rec.log(d=float(np.median(dj)), dv=dv)
            if rec(w):
                return
    raise ValueError(f"unknown alg {alg}")


def polar(M):
    if M.shape[0] > M.shape[1]:
        return polar(M.T).T
    e, Q = np.linalg.eigh(M @ M.T)
    e = np.maximum(e, 1e-12 * e[-1] + 1e-300)
    return (Q / np.sqrt(e)) @ (Q.T @ M)
