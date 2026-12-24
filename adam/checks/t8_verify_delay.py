#!/usr/bin/env python3
"""Review of note T8, Theorem 4 (agent vf_curvature): table with momentum and an ADVERSARIAL bounded metric.
Problem: n = 3 rows, d = 2, g_i(w) = (x_i^T w - y_i) x_i, ridge lam (L_i = |x_i|^2), block size 1, visit weights u/n. The orders
alternate i_1 i_2 i_3 | i_3 i_2 i_1 with a random i per two passes, or are the worst of 6 for the next pass start (ages up to 2n - 1 = A).
At every update P_t is the element of {isotropic p-, p+; 12 directions with p- one way, p+ the other} that maximizes F(W_{t+1}).
Printed: for b1 = 0, 0.5, 0.9 and eta = f * eta_bar, the measured log-slope of F(W_t) - F* over the second half, divided by
log(theta) of the theorem (must be >= 1 at f <= 1), and the smallest f at which a chain does not converge.
Usage: python3 adam/checks/t8_verify_delay.py
"""
import os
from multiprocessing import Pool

import numpy as np

FS = np.array([1.0, 3, 10, 30, 100, 300, 1000, 3000])


def job(a):
    b1, pm, seed = a
    pp = 1.0
    rng = np.random.default_rng(seed)
    n = 3
    X = rng.normal(size=(n, 2))
    X /= np.linalg.norm(X, axis=1).max()
    y = rng.normal(size=n)
    lam = 0.3
    H = X.T @ X / n + lam * np.eye(2)
    ws = np.linalg.solve(H, X.T @ y / n)
    mu = np.linalg.eigvalsh(H)[0]
    L = (X * X).sum(1)
    C, A = lam + L.mean() + 2 * L.max(), 2 * n - 1
    bar = (1 - b1) * mu / (8 * A * C * C * pp) * np.sqrt(pm / pp)
    th = np.linspace(0, np.pi, 12, endpoint=False)
    u = np.stack([np.cos(th), np.sin(th)], 1)
    Ps = np.concatenate([pp * np.eye(2)[None], pm * np.eye(2)[None], pp * np.eye(2) + (pm - pp) * np.einsum("ki,kj->kij", u, u)])
    eta = FS * bar
    M = len(FS)
    w, m, R = np.zeros((M, 2)), np.zeros((M, 2)), np.zeros((M, n))
    T = int(min(60000, max(9000, 40 / (bar * pm * mu))))
    T -= T % (2 * n)
    logs, scale, D0, Dh = np.zeros(M), 0, None, None
    alive = np.ones(M, bool)
    # homogeneous coordinates: x = w - ws, z = R - R*; rescaled when small, so that slopes stay measurable
    x, z = w - ws, np.tile(-y - (X @ ws - y), (M, 1))
    order = None
    for t in range(T):
        k = t % (2 * n)
        if k == 0:
            pi = rng.permutation(n)
            order = np.concatenate([pi, pi[::-1]])
        i, vis = order[k], (n - k % n) / n
        cur = x @ X[i]
        g = z @ X / n + lam * x + vis * (cur - z[:, i])[:, None] * X[i]
        z[:, i] = cur
        m = b1 * m + (1 - b1) * g
        cand = x[:, None] - eta[:, None, None] * np.einsum("kij,mj->mki", Ps, m)
        val = 0.5 * np.einsum("mki,ij,mkj->mk", cand, H, cand)
        x = cand[np.arange(M), val.argmax(1)]
        if t % 50 == 0 or t in (T // 2, T - 1):
            q = np.maximum(np.abs(x).max(1), np.maximum(np.abs(z).max(1), np.abs(m).max(1))) + 1e-300
            x, z, m = x / q[:, None], z / q[:, None], m / q[:, None]
            logs += np.log(q)
        if t in (T // 2, T - 1):
            D = 2 * logs + np.log(0.5 * np.einsum("mi,ij,mj->m", x, H, x) + 1e-300)
            Dh, D0 = (D, None) if t == T // 2 else (Dh, D)
    slope = (D0 - Dh) / (T - 1 - T // 2)
    lt = np.log(1 - eta * pm * mu / 2)
    return b1, pm, bar, slope, slope / lt


if __name__ == "__main__":
    jobs = [(b1, pm, s) for b1 in (0.0, 0.5, 0.9) for pm in (0.2, 0.5) for s in range(4)]
    with Pool(len(os.sched_getaffinity(0))) as pool:
        res = pool.map(job, jobs, chunksize=1)
    print("eta / eta_bar:            " + " ".join(f"{f:8.0f}" for f in FS))
    for b1 in (0.0, 0.5, 0.9):
        for pm in (0.2, 0.5):
            r = [q for q in res if q[0] == b1 and q[1] == pm]
            q = np.array([x[4] for x in r])
            sl = np.array([x[3] for x in r])
            print(f"b1 {b1} p-/p+ {pm}, eta_bar {min(x[2] for x in r):.1e}: smallest slope ratio over 4 problems " + " ".join(f"{v:8.3g}" for v in q.min(0))
                  + f" | diverging problems of 4 per eta: " + " ".join(str(int(v)) for v in (sl > 0).sum(0)))
