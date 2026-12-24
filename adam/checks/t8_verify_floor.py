#!/usr/bin/env python3
"""Review of note T8, Theorems 1 and 2 (agent vf_curvature; written without the author's code). eps = 0, constant eta.
  A  Theorem 1 (a) on NON-quadratic strongly convex functions F(w) = w^T H w / 2 + sum_j c_j log cosh(a_j^T w), d = 1 to 3:
     mu = lmin(H), L = lmax(H + sum c_j a_j a_j^T) (valid constants). Random (b1, b2), random start (w_1, m_0, v_0) with
     v_0 > 0 or the usual one, bias corrections or not: smallest (largest distance over the last half)/a_eta.
  B  the same quantity minimized by random local search over (b1, b2, kappa, angle, start) on quadratics, d = 1, 2.
  C  the identity behind the proof, inequality (3) of the note, at every update of the runs of A: largest left/right ratio.
  D  Theorem 2 on ridge softmax (n = 6, d = 2, K = 3, lam = 0.5, b = 1, 2, 6, independent batches, random initial table).
Usage: python3 adam/checks/t8_verify_floor.py
"""
import numpy as np

ETA = 0.01


def norm(w):
    """Euclidean norm of the rows without underflow of the squares."""
    s = np.abs(w).max(1) + 1e-300
    return s * np.sqrt(((w / s[:, None]) ** 2).sum(1))


def part_ac(C=6000, T=12000):
    rng = np.random.default_rng(101)
    worst, lhs, where = np.inf, 0.0, ""
    for d in (1, 2, 3):
        H, S, a = np.zeros((C, d, d)), rng.uniform(0, 2, (C, 3)), rng.normal(size=(C, 3, d))
        O = np.linalg.qr(rng.normal(size=(C, d, d)))[0]
        ev = np.exp(rng.uniform(0, np.log(20), (C, d)))
        H = np.einsum("cij,cj,ckj->cik", O, ev, O)
        mu = ev.min(1)
        L = np.linalg.eigvalsh(H + np.einsum("cj,cji,cjk->cik", S, a, a))[:, -1]
        b1 = rng.choice([0.0, 0.3, 0.6, 0.9, 0.97], C)[:, None]
        b2 = rng.choice([0.1, 0.5, 0.8, 0.95, 0.99], C)[:, None]
        bias = rng.random(C) < 0.5
        usual = rng.random(C) < 0.5
        w = 0.05 * rng.normal(size=(C, d))
        m = np.where(usual[:, None], 0, 0.1 * rng.normal(size=(C, d)))
        v = np.where(usual[:, None], 0, (0.1 * rng.normal(size=(C, d))) ** 2)
        big, prev = np.zeros(C), None
        for t in range(1, T + 1):
            u = np.einsum("cji,ci->cj", a, w)
            g = np.einsum("cij,cj->ci", H, w) + np.einsum("cj,cji->ci", S * np.tanh(u), a)
            m = b1 * m + (1 - b1) * g
            v = b2 * v + (1 - b2) * g * g
            c = np.where(bias, np.sqrt(1 - b2[:, 0] ** t) / (1 - b1[:, 0] ** t), 1.0)
            wn = w - ETA * c[:, None] * m / np.sqrt(np.maximum(v, 1e-300))
            e0, e1, sg = norm(w), norm(wn), np.sqrt(v.max(1))
            if prev is not None:
                pe, ps, pc = prev
                rhs = sg / (ETA * c) * (e0 + e1) + b1[:, 0] * ps / (ETA * pc) * (pe + e0)
                ok = v.min(1) > 1e-290                         # below: v is subnormal or clipped, the recursion is no longer Adam's
                q = np.where(ok, (1 - b1[:, 0]) * mu * e0 / np.maximum(rhs, 1e-300), 0)
                i = int(q.argmax())
                if q[i] > lhs:
                    lhs, where = float(q[i]), f"d {d}, t {t}, b1 {b1[i, 0]}, b2 {b2[i, 0]}, |w_t| {e0[i]:.1e}, smallest v {v[i].min():.1e}"
            prev = (e0, sg, c)
            w = wn
            if t > T // 2:
                big = np.maximum(big, e1)
        a_eta = (1 - b1[:, 0]) / (2 * (1 + b1[:, 0])) * mu / L * ETA
        r = big / a_eta
        print(f"A. d = {d}: {C} chains, {T} steps, smallest ratio {r.min():.4f}, median {np.median(r):.3g}; chains below 1: {(r < 1).sum()}", flush=True)
        worst = min(worst, r.min())
    print(f"A. smallest ratio {worst:.4f}. C. largest left/right of (3): {lhs:.6f} (must be <= 1; at {where})")


def ratio(p, T=4000):
    """p: rows (logit b1, logit b2, log kappa, angle, log|w|, angle of w, m/g, log v); d = 2 (kappa = 1: d = 1 embedded)."""
    b1 = 0.98 / (1 + np.exp(-p[:, 0]))
    b2 = 0.995 / (1 + np.exp(-p[:, 1]))
    k = np.exp(np.abs(p[:, 2]))
    co, si = np.cos(p[:, 3]), np.sin(p[:, 3])
    h11, h22, h12 = co ** 2 + k * si ** 2, si ** 2 + k * co ** 2, (1 - k) * co * si
    r0 = ETA * np.exp(p[:, 4])
    w = np.stack([r0 * np.cos(p[:, 5]), r0 * np.sin(p[:, 5])], 1)
    m = p[:, 6:7] * w
    v = (w * np.exp(p[:, 7:8])) ** 2 + 1e-30
    big = np.zeros(len(p))
    b1c, b2c = b1[:, None], b2[:, None]
    for t in range(T):
        g = np.stack([h11 * w[:, 0] + h12 * w[:, 1], h12 * w[:, 0] + h22 * w[:, 1]], 1)
        m = b1c * m + (1 - b1c) * g
        v = b2c * v + (1 - b2c) * g * g
        w = w - ETA * m / np.sqrt(np.maximum(v, 1e-300))
        if t >= T // 2:
            big = np.maximum(big, np.sqrt((w * w).sum(1)))
    return big / ((1 - b1) / (2 * (1 + b1)) / k * ETA)


def part_b():
    rng = np.random.default_rng(102)
    C = 1500
    s = np.array([2, 2, 1, 1, 1, 1, 1, 1.0])
    p = rng.normal(size=(C, 8)) * s
    f = ratio(p)
    for it in range(14):
        q = p + rng.normal(size=p.shape) * s * 0.5 * 0.8 ** it
        fq = ratio(q)
        better = fq < f
        p[better], f[better] = q[better], fq[better]
    i = np.argsort(f)[:3]
    print(f"B. local search, 15 x {C} runs: smallest ratio {f.min():.6f}; three best (b1, b2, kappa): "
          + "; ".join(f"{0.98 / (1 + np.exp(-p[j, 0])):.3f} {0.995 / (1 + np.exp(-p[j, 1])):.3f} {np.exp(abs(p[j, 2])):.3f}" for j in i), flush=True)
    keep = np.exp(np.abs(p[:, 2])) > 1.5
    print(f"   smallest ratio among kappa > 1.5: {f[keep].min():.4f}")


def part_d():
    rng = np.random.default_rng(103)
    n, d, K, lam = 6, 2, 3, 0.5
    X = rng.normal(size=(n, d))
    Y = np.eye(K)[rng.integers(0, K, n)]

    def pr(Z):
        E = np.exp(Z - Z.max(-1, keepdims=True))
        return E / E.sum(-1, keepdims=True)
    W = np.zeros((K, d))
    for _ in range(4000):
        W -= 0.3 * ((pr(X @ W.T) - Y).T @ X / n + lam * W)
    L = 0.5 * (X * X).sum(1)
    Cc = lam + L.mean() + 2 * L.max()
    for b1, b2, b in ((0.0, 0.5, 1), (0.9, 0.99, 1), (0.5, 0.9, 2), (0.9, 0.999, 2), (0.9, 0.9, 6), (0.0, 0.9, 6)):
        C, T = 64, 20000
        w = rng.normal(size=(C, K, d))
        R = rng.normal(size=(C, n, K))
        m, v, big = np.zeros_like(w), np.zeros_like(w), np.zeros(C)
        for t in range(T):
            idx = np.argsort(rng.random((C, n)), 1)[:, :b]
            Xb = X[idx]
            new = pr(np.einsum("cbd,ckd->cbk", Xb, w)) - Y[idx]
            old = np.take_along_axis(R, idx[:, :, None], 1)
            g = np.einsum("cnk,nd->ckd", R, X) / n + lam * w + np.einsum("cbk,cbd->ckd", new - old, Xb) / b
            np.put_along_axis(R, idx[:, :, None], new, 1)
            m = b1 * m + (1 - b1) * g
            v = b2 * v + (1 - b2) * g * g
            w = w - ETA * m / np.sqrt(np.maximum(v, 1e-300))
            if t >= T // 2:
                big = np.maximum(big, np.sqrt(((w - W) ** 2).sum((1, 2))))
        bd = (1 - b1) * lam / (2 * (1 + b1) * Cc) * ETA
        print(f"D. softmax table b1={b1} b2={b2} b={b}: smallest ratio to the bound {big.min() / bd:.3g} ({C} chains, {T} steps)", flush=True)


if __name__ == "__main__":
    import os
    pids = []
    for f in (part_ac, part_b, part_d):
        pid = os.fork()
        if pid == 0:
            f()
            os._exit(0) if not __import__("sys").stdout.flush() else None
        pids.append(pid)
    for q in pids:
        os.waitpid(q, 0)
