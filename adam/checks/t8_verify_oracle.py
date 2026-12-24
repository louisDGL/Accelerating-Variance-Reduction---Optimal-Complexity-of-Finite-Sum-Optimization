#!/usr/bin/env python3
"""Review of note T8, Section 6 (agent vf_curvature): the test that the note proposes for its explanation of the exponent.
Hypothesis of the note: "a preference for p = 1/2 can only come from the error of the sampled V"; so with the EXACT Hessian in the metric p = 1/2
should no longer win on w8a and sensorless. Two parts.
  toy      an attempt to find a quadratic with exact metric, one direction carried by one row, where p = 1/2 is faster although its
           certificate is worse (Proposition 9). It does not find one: the two exponents tie.
  <data>   an analysis run, not a method (it reads the data matrix): the table estimator of the note (empty table, fresh permutation per
           pass, visit weight, momentum 0.9 with bias correction), curvature rows (max(1024, 8 D) draws, law 1/(2n) + a_i/(2 sum a)) and
           round(b psi/2) importance rows per update, both refreshed in the table, charged; metric (V + lam I)^(-p), V fed at updates 0, 8,
           16, 32, ... then every half pass. Arm "exact": V = Hessian of the data term at the current iterate. Arm "sampled": average
           beta2 = 1/2 of the sampled curvature of the same rows (whole rows, no edge form), diagonal floor 0.5. The two arms draw the same
           rows from the same streams. Count: passes of component gradients (no matrix passes) to a relative gap of 1e-6, looked at every
           quarter pass, at most 60 passes. eta = 2^k tuned on seeds 0 and 1 (sum of the passes), then seeds 2 to 6.
"fine:<data>": the same with eta on a grid of ratio 2^(1/4) around the best value of the coarse grid (the passes go like 1/eta, so
the coarse grid of ratio 2 alone does not separate two arms by less than a factor 2). 10 to 40 minutes on 8 cores per dataset.
Usage: python3 adam/checks/t8_verify_oracle.py toy | [fine:]w8a | [fine:]sensorless | [fine:]shuttle | [fine:]protein ...
"""
import os
import sys
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench"))
B, B1, CAP = 128, 0.9, 60
G = {}


def toy():
    N, b, n = 300, 8, 2400
    rng = np.random.default_rng(3)
    X = np.zeros((n, 4))
    X[:, :3] = rng.normal(size=(n, 3))
    for h4 in (0.004, 0.04):
        X[:, 3] = 0
        X[0, 3] = np.sqrt(h4 * n)                              # one row carries the fourth direction alone
        lam = 1.0 / n
        H = X.T @ X / n + lam * np.eye(4)
        ws = np.linalg.solve(H, X.T @ (X @ np.array([1.0, 1, 1, 0.01])) / n)
        y = X @ np.array([1.0, 1, 1, 0.01])
        h, E = np.linalg.eigh(H)
        res = []
        for p in (0.5, 1.0):
            P = (E * h ** -p) @ E.T
            S = (E * h ** (-p / 2)) @ E.T
            lm = max(np.linalg.eigvalsh(S @ np.outer(x, x) @ S)[-1] for x in X)
            best = (np.inf, None)
            for eta in 2.0 ** np.arange(-9, 1.1, 0.5):
                r = []
                for seed in range(5):
                    g = np.random.default_rng(seed)
                    w, m, R, t, done = np.zeros(4), np.zeros(4), np.zeros(n), 0, 200.0
                    e0 = ws @ H @ ws
                    for ps in range(200):
                        pm = g.permutation(n)
                        for j in range(N):
                            i = pm[j * b:(j + 1) * b]
                            c = X[i] @ w - y[i]
                            gr = R @ X / n + lam * w + (n - j * b) / n * (c - R[i]) @ X[i] / b
                            R[i] = c
                            t += 1
                            m = B1 * m + (1 - B1) * gr
                            w = w - eta * P @ m / (1 - B1 ** t)
                        e = (w - ws) @ H @ (w - ws)
                        if e <= 1e-6 * e0 or not e < 1e6 * e0:
                            done = ps + 1 if e <= 1e-6 * e0 else 200
                            break
                    r.append(done)
                if np.median(r) < best[0]:
                    best = (np.median(r), eta)
            res.append(f"p = {p}: certificate k = {lm / (h.min() ** (1 - p)):.0f} (rows), median passes at the best eta {best[0]:.0f} (eta {best[1]:.3g})")
        print(f"toy, exact metric, heavy direction of eigenvalue {h4}: " + "; ".join(res), flush=True)


def load(ds):
    import core
    pr = core.load_problem(ds)
    X, y = np.asarray(pr._X), np.asarray(pr._y)
    n, d, K, lam = pr.n, pr.d, pr.K, pr.lam
    W = np.load(os.path.join(ROOT, "adam", "results", "bench", "ref", f"{ds}__scaled__main.npz"))["W"]
    G.update(X=X, y=y, n=n, d=d, K=K, lam=lam, Q=core.gauge_basis(K), r2=(X * X).sum(1))
    G["psi"] = 1 - G["r2"].mean() ** 2 / (G["r2"] ** 2).mean()
    G["f"] = obj(W)
    G["f0"] = obj(0 * W)


def soft(Z):
    E = np.exp(Z - Z.max(1, keepdims=True))
    return E / E.sum(1, keepdims=True)


def obj(W):
    Z = G["X"] @ W.T
    m = Z.max(1)
    return float((m + np.log(np.exp(Z - m[:, None]).sum(1)) - Z[np.arange(G["n"]), G["y"]]).mean() + G["lam"] / 2 * (W * W).sum())


def curv(rows, P, w):
    X, Q = (G["X"] if rows is None else G["X"][rows]), G["Q"]
    K1, d = Q.shape[1], G["d"]
    PQ = P @ Q
    H = np.empty((K1, d, K1, d))
    for a in range(K1):
        for c in range(a, K1):
            H[a, :, c, :] = X.T @ (X * ((P @ (Q[:, a] * Q[:, c]) - PQ[:, a] * PQ[:, c]) * w)[:, None])
            H[c, :, a, :] = H[a, :, c, :].T
    return H.reshape(K1 * d, K1 * d)


def run(a):
    arm, p, eta, seed = a
    X, y, n, d, K, lam, Q, r2 = (G[k] for k in ("X", "y", "n", "d", "K", "lam", "Q", "r2"))
    D = (K - 1) * d
    r1, r3 = (np.random.default_rng([seed, k]) for k in (1, 2))
    W, m, R, bar = np.zeros((K, d)), np.zeros((K, d)), np.zeros((n, K)), np.zeros((K, d))
    kap = np.full(n, 1 - 1 / K)
    bi = int(round(B * G["psi"] / 2))
    bp = B - bi
    s = int(min(n, max(1024, 8 * D)))
    V, kf, nxt, gap, op = np.zeros((D, D)), 0, 0, 8, None
    half, quarter = round(n / B / 2), n / 4
    cnt, look, t = 0.0, quarter, 0

    def refresh(i):
        nonlocal cnt
        P = soft(X[i] @ W.T)
        cur = P.copy()
        cur[np.arange(len(i)), y[i]] -= 1
        dl = (cur - R[i]).T @ X[i]
        R[i] = cur
        kap[i] = 1 - (P * P).sum(1)
        cnt += len(i)
        return P, dl

    def law(c):
        q = (kap + kap.mean()) * r2
        return (1 - c) / n + c * q / q.sum()
    while True:
        perm = r1.permutation(n)
        for j in range(0, n, bp):
            if t >= nxt:
                q = law(0.5)
                rows, c = np.unique(r3.choice(n, s, p=q / q.sum()), return_counts=True)
                P, dl = refresh(rows)
                bar = bar + dl / n
                if arm == "exact":
                    Vh = curv(None, soft(X @ W.T), np.full(n, 1 / n))
                else:
                    V = 0.5 * V + 0.5 * curv(rows, P, c / (s * n * q[rows]))
                    kf += 1
                    Vh = V / (1 - 0.5 ** kf)
                    Pf = soft(X @ W.T)
                    dg = np.concatenate([(X * X).T @ (Pf @ Q[:, k] ** 2 - (Pf @ Q[:, k]) ** 2) / n for k in range(K - 1)])
                    di = np.arange(D)
                    Vh[di, di] = np.maximum(Vh[di, di], 0.5 * dg)
                h, E = np.linalg.eigh(Vh)
                op = (E * (np.maximum(h, 0) + lam) ** -p) @ E.T
                nxt = t + gap
                gap = min(half, 2 * gap)
            if bi:
                if t % 20 == 0:
                    qi = np.cumsum(law(0.9))
                i = np.unique(np.minimum(np.searchsorted(qi, r3.random(bi) * qi[-1]), n - 1))
                bar = bar + refresh(i)[1] / n
            i = perm[j:j + bp]
            g = bar + lam * W
            dl = refresh(i)[1]
            g += dl * ((n - j) / n / len(i))
            bar = bar + dl / n
            t += 1
            m = B1 * m + (1 - B1) * g
            W = W - eta / (1 - B1 ** t) * (Q @ (op @ (Q.T @ m).ravel()).reshape(K - 1, d))
            if cnt >= look:
                look += quarter
                r = (obj(W) - G["f"]) / (G["f0"] - G["f"])
                if r <= 1e-6:
                    return cnt / n
                if not r < 1e3 or cnt >= CAP * n:
                    return np.inf


# exponents k of the best eta = 2^k of the coarse grid, arms (exact, 1/2), (exact, 1), (sampled, 1/2), (sampled, 1)
BEST = {"w8a": (-5, -9, -4, -9), "sensorless": (-3, -8, -2, -8), "shuttle": (-1, -8, -1, -5), "protein": (-2, -6, -2, -5)}


def data(ds, fine=False):
    load(ds)
    arms = [(v, p) for v in ("exact", "sampled") for p in (0.5, 1.0)]
    grid = {0.5: 2.0 ** np.arange(-8, 1.1), 1.0: 2.0 ** np.arange(-11, -1.9)}
    gr = {a: 2.0 ** (BEST[ds][i] + np.array([-0.5, -0.25, 0, 0.25, 0.5, 0.75])) if fine else grid[a[1]] for i, a in enumerate(arms)}
    with Pool(len(os.sched_getaffinity(0))) as pool:
        jobs = [(v, p, e, s) for v, p in arms for e in gr[v, p] for s in (0, 1)]
        res = dict(zip(jobs, pool.map(run, jobs, chunksize=1)))
        for v, p in arms:
            g = gr[v, p]
            tot = [res[v, p, e, 0] + res[v, p, e, 1] for e in g]
            k = int(np.argmin(tot))
            fin = pool.map(run, [(v, p, g[k], s) for s in range(2, 7)], chunksize=1)
            print(f"{ds:10s} V {v:7s} p = {p}: eta 2^{np.log2(g[k]):g}{' (edge of the grid)' if k in (0, len(tot) - 1) else ''}, tuning seeds {res[v, p, g[k], 0]:.2f} {res[v, p, g[k], 1]:.2f}; "
                  f"seeds 2 to 6: median {np.median(fin):.2f} [{min(fin):.2f}, {max(fin):.2f}] | over eta (mean of the tuning seeds): " + " ".join(f"{x / 2:.1f}" for x in tot), flush=True)


if __name__ == "__main__":
    for a in sys.argv[1:] or ["toy"]:
        toy() if a == "toy" else data(a.replace("fine:", ""), a.startswith("fine:"))
