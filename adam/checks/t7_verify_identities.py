"""Independent check (agent vf_estimator) of the mean, variance, mixture, dual identity and first-pass statements of
paper/adam/notes/t7_visit_table.tex, with a softmax problem of three classes, a short last block, extra rewritten rows and an
explicit gauge direction. Exact enumeration (no sampling) except (A), a simulation of the constant-speed model.

Usage: python3 adam/checks/t7_verify_identities.py      (seconds)
"""
import itertools
import math

import numpy as np

r = np.random.default_rng(2)
n, d, K = 7, 3, 3
X = r.normal(size=(n, d)) * np.exp(r.normal(size=(n, 1)))
y = r.integers(0, K, n)
lam = 0.2


def G(W):
    M = X @ W
    P = np.exp(M - M.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    P[np.arange(n), y] -= 1
    return np.einsum("ni,nk->nik", X, P)


sq = lambda M: float((M ** 2).sum())
dev = np.zeros(6)
for trial in range(30):
    J = r.normal(size=(n, d, K)) * r.choice([0, 1, 10])              # any table, empty included
    W = r.normal(size=(d, K))
    D = G(W) - J
    gF = G(W).mean(0) + lam * W
    b = 3
    for nv in (0, 3, 6):                                             # u = 7, 4, 1: the last block has one row
        V, U = list(range(nv)), list(range(nv, n))
        u = len(U)
        bb = min(b, u)
        for wt, col in ((u / n, 0), (1.0, 2)):
            gs = [J.mean(0) + lam * W + wt * D[list(B)].mean(0) for B in itertools.combinations(U, bb)]
            mean = sum(gs) / len(gs)
            var = sum(sq(g - mean) for g in gs) / len(gs)
            mU = D[U].mean(0)
            sU = sum(sq(D[i] - mU) for i in U) / u
            f = (u - bb) / (u - 1) if u > 1 else 0.0
            th = gF - D[V].sum(0) / n + (wt - u / n) * mU
            dev[col] = max(dev[col], np.abs(mean - th).max())
            dev[col + 1] = max(dev[col + 1], abs(var - wt ** 2 * f / bb * sU))
        # mixture: b1 rows of U, two independent draws
        b1, b2 = min(2, u), 2
        p = r.random(n) * (r.random(n) < 0.7)
        p[V] += 0.05                                                 # p_i > 0 needed on V only
        p = p / p.sum() if p.sum() > 0 else np.ones(n) / n
        Q = np.array([(b1 / (b1 + b2) / u if i in U else 0) + b2 / (b1 + b2) * p[i] for i in range(n)])
        Yv = D / (n * np.where(Q > 0, Q, 1))[:, None, None]
        m1 = m2 = 0.0
        sup = [i for i in range(n) if p[i] > 0]
        C = list(itertools.combinations(U, b1))
        for B in C:
            for i in sup:
                for l in sup:
                    g = J.mean(0) + lam * W + (Yv[list(B)].sum(0) + Yv[i] + Yv[l]) / (b1 + b2)
                    pr = p[i] * p[l] / len(C)
                    m1 = m1 + pr * g
                    m2 += pr * sq(g - gF)
        mU = Yv[U].mean(0)
        sU = sum(sq(Yv[i] - mU) for i in U) / u
        mY = sum(p[i] * Yv[i] for i in range(n))
        th = b1 / (b1 + b2) ** 2 * ((u - b1) / (u - 1) if u > 1 else 0) * sU + b2 / (b1 + b2) ** 2 * (sum(p[i] * sq(Yv[i]) for i in range(n)) - sq(mY))
        dev[4] = max(dev[4], np.abs(m1 - gF).max())
        dev[5] = max(dev[5], abs(m2 - th) / max(th, 1))
print("largest deviations: visit mean %.1e var %.1e; weight one mean %.1e var %.1e; mixture mean %.1e var (relative) %.1e" % tuple(dev))

# (d) dual identity: step b/(lam u) with the ACTUAL block size, short last block, partial moves s
for s in (1.0, 0.3):
    W, J = np.zeros((d, K)), np.zeros((n, d, K))
    A = np.zeros((n, d, K))
    w = np.zeros((d, K))
    mx = 0.0
    for k in range(5):
        pi = r.permutation(n)
        for j in range(0, n, 3):
            B = pi[j:j + 3]
            u, bb = n - j, len(B)
            Dl = s * (G(W)[B] - J[B])
            g = J.mean(0) + lam * W + u / n * Dl.mean(0)
            W = W - bb / (lam * u) * g
            J[B] += Dl
            old = G(w)[B] + A[B]                                     # dual-free SDCA in a block, eta lam n = s
            A[B] -= s * old
            w = w - s / (lam * n) * old.sum(0)
            mx = max(mx, np.abs(W - w).max(), np.abs(lam * W + J.mean(0)).max(), np.abs(W.sum(1)).max())
    print(f"dual-free SDCA at damping {s}: largest of |W - w|, |lam W + Jbar|, gauge part of W over 5 passes: {mx:.1e}, |W| = "
          f"{np.abs(W).max():.2f}")

# constant-speed model with a large n: averages over a pass, b = 1 equivalent (variance factor without the finite-population term)
n2, N = 200000, 400
h = np.array([1.0, 0.5]) + r.normal(size=(n2, 2)) * [0.7, 1.5]
hb = h.mean(0)
sh = ((h - hb) ** 2).sum(1).mean()
hb2 = hb @ hb
o = {k: [] for k in ("v1", "v2", "o1", "o2")}
last, pos = r.random(n2) - 1, r.random(n2)
for t in (np.arange(N) + 0.5) / N:
    vis = pos < t
    Dd = (t - np.where(vis, pos, last))[:, None] * h
    mU = Dd[~vis].mean(0)
    s2 = ((Dd[~vis] - mU) ** 2).sum(1).mean()
    bi = -Dd[vis].sum(0) / n2
    fr = 1 - vis.mean()
    o["v1"].append(bi @ bi)
    o["v2"].append(fr ** 2 * s2)
    bo = bi + (1 - fr) * mU
    o["o1"].append(bo @ bo)
    o["o2"].append(s2)
print("(A) simulated / closed form: visit bias^2 %.3f, var %.3f; weight one bias^2 %.3f, var %.3f; indep var %.3f" % (
    np.mean(o["v1"]) / (hb2 / 20), np.mean(o["v2"]) / (41 / 180 * sh + hb2 / 36), np.mean(o["o1"]) / (31 / 120 * hb2),
    np.mean(o["o2"]) / (7 / 6 * sh + hb2 / 12),
    (lambda a: (((a[:, None] * h) - (a[:, None] * h).mean(0)) ** 2).sum(1).mean())(r.exponential(size=n2)) / (2 * sh + hb2)))
print(f"ratios: independent / visit {360 / 41:.4f} (sigma part), {36} (mean part); one / visit {210 / 41:.4f}, 3, bias {31 / 6:.4f}")
