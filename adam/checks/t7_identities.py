"""T7 of the Adam study (note paper/adam/notes/t7_visit_table.tex): exact checks of the identities on the
visit-weighted table estimator, by enumeration of every batch on tiny instances (no sampling error).

(A) Proposition 1: conditional mean and variance of the visit-weighted estimator, of the weight-one estimator under
    reshuffling and of the estimator with independent batches, for an ARBITRARY table J.
(B) Corollary 2: the average over a pass of (u/n)^2 (u-b)/(u-1), against its bounds.
(C) Proposition 4: the mixture with importance draws ("balance" weights): mean and variance by enumeration.
(D) Proposition 5: visit-weighted table with step b/(lam u) = mini-batch dual coordinate ascent with explicit residuals;
    the recursion of the defect z = lam W + Jbar for a general metric.
(E) The sampling error of the empty table in the first pass (unconditional second moment).

Usage (from the repository root, on the cluster): python3 adam/checks/t7_identities.py      (a few seconds)
"""
import itertools
import math

import numpy as np

rng = np.random.default_rng(7)


def rel(a, b):
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))) / max(1e-300, np.max(np.abs(np.asarray(b)))))


# ---------------------------------------------------------------- (A)
n, b, D = 9, 2, 3
worst = np.zeros(6)
for trial in range(20):
    G, J, reg = rng.normal(size=(n, D)), rng.normal(size=(n, D)), rng.normal(size=D)
    d = G - J
    grad = G.mean(0) + reg
    for v in range(0, n - b + 1):
        perm = rng.permutation(n)
        V, U = perm[:v], perm[v:]
        u = len(U)
        subs = list(itertools.combinations(U, b))
        vis = np.array([J.mean(0) + reg + (u / n) * d[list(B)].mean(0) for B in subs])
        one = np.array([J.mean(0) + reg + d[list(B)].mean(0) for B in subs])
        ind = np.array([J.mean(0) + reg + d[list(B)].mean(0) for B in itertools.combinations(range(n), b)])
        sU = ((d[U] - d[U].mean(0)) ** 2).sum(1).mean()
        sA = ((d - d.mean(0)) ** 2).sum(1).mean()
        fpc = (u - b) / (u - 1)
        worst = np.maximum(worst, [
            rel(vis.mean(0), grad - d[V].sum(0) / n),
            abs(((vis - vis.mean(0)) ** 2).sum(1).mean() - (u / n) ** 2 * fpc * sU / b),
            rel(one.mean(0), grad - d[V].sum(0) / n + (1 - u / n) * d[U].mean(0)),
            abs(((one - one.mean(0)) ** 2).sum(1).mean() - fpc * sU / b),
            rel(ind.mean(0), grad),
            abs(((ind - ind.mean(0)) ** 2).sum(1).mean() - (n - b) / (n - 1) * sA / b)])
print("(A) largest deviation from the formulas over 20 random tables x all positions (visit mean, visit var, "
      "weight-one mean, var, independent mean, var):", " ".join(f"{x:.1e}" for x in worst))

# ---------------------------------------------------------------- (B)
print("(B) average over a pass of (u/n)^2 (u-b)/(u-1); lower bound (1-1/N^2)/3, upper bound 2b/(2b-1) times it")
for N, bb in ((4, 2), (10, 8), (87, 128), (465, 128), (100, 1)):
    nn = N * bb
    A = sum(((nn - j * bb) / nn) ** 2 * ((nn - j * bb - bb) / max(nn - j * bb - 1, 1) if bb > 1 else 1.0)
            for j in range(N)) / N
    lo = (1 - 1 / N ** 2) / 3
    print(f"    N={N:4d} b={bb:4d}: {A:.5f}   lower {lo:.5f}  upper {2 * bb / (2 * bb - 1) * lo:.5f}"
          + ("  (b = 1: exact value (N+1)(2N+1)/(6N^2) = %.5f)" % ((N + 1) * (2 * N + 1) / (6 * N * N)) if bb == 1 else ""))

# ---------------------------------------------------------------- (C)
n, b1, b2 = 6, 2, 1
b = b1 + b2
wm = wv = 0.0
for trial in range(20):
    G, J = rng.normal(size=(n, D)), rng.normal(size=(n, D))
    d = G - J
    p = rng.dirichlet(np.ones(n)) * 0.9 + 0.1 / n
    for v in range(0, n - b1 + 1):
        perm = rng.permutation(n)
        U = perm[v:]
        u = len(U)
        inU = np.isin(np.arange(n), U)
        Q = (b1 / b) * inU / u + (b2 / b) * p
        w = 1.0 / (n * Q)
        vals, prob = [], []
        subs = list(itertools.combinations(U, b1))
        for B in subs:
            for draw in itertools.product(range(n), repeat=b2):
                rows = list(B) + list(draw)
                vals.append(J.mean(0) + (w[rows, None] * d[rows]).sum(0) / b)
                prob.append(np.prod(p[list(draw)]) / len(subs))
        vals, prob = np.array(vals), np.array(prob)
        mean = (prob[:, None] * vals).sum(0)
        var = float((prob * ((vals - mean) ** 2).sum(1)).sum())
        Y = w[:, None] * d
        VU = ((Y[U] - Y[U].mean(0)) ** 2).sum(1).mean()
        mp = (p[:, None] * Y).sum(0)
        Vp = float((p * ((Y - mp) ** 2).sum(1)).sum())
        formula = (b1 / b ** 2) * (u - b1) / max(u - 1, 1) * VU + (b2 / b ** 2) * Vp
        wm, wv = max(wm, rel(mean, G.mean(0))), max(wv, abs(var - formula))
print(f"(C) balance weights, every outcome enumerated: deviation of the mean {wm:.1e}, of the variance {wv:.1e}")

# ---------------------------------------------------------------- (D)
n, dd, K, b = 60, 5, 3, 7
X, y = rng.normal(size=(n, dd)), rng.integers(0, K, n)
lam = 0.5
Y = np.eye(K)[y]


def resid(W, idx):
    Z = X[idx] @ W.T
    E = np.exp(Z - Z.max(1, keepdims=True))
    return E / E.sum(1, keepdims=True) - Y[idx]


W, R = np.zeros((K, dd)), np.zeros((n, K))
alpha = np.zeros((n, K))                                  # dual variables, W(alpha) = alpha^T X / (lam n)
wid = wdual = 0.0
for k in range(6):
    perm = rng.permutation(n)
    for s in range(0, n, b):
        B = perm[s:s + b]
        u = n - s
        r = resid(W, B)
        g = R.T @ X / n + lam * W + (u / n) * (r - R[B]).T @ X[B] / len(B)
        W = W - len(B) / (lam * u) * g
        R[B] = r
        Wa = alpha.T @ X / (lam * n)
        alpha[B] = -resid(Wa, B)                          # explicit dual coordinate update of the block
        Wa = alpha.T @ X / (lam * n)
        wid = max(wid, np.abs(lam * W + R.T @ X / n).max())
        wdual = max(wdual, np.abs(W - Wa).max())
print(f"(D) step b/(lam u): largest |lam W + Jbar| {wid:.1e}, largest |W - W(alpha)| {wdual:.1e} over 6 passes, "
      f"|W| = {np.abs(W).max():.2f}")
W, R, wz = np.zeros((K, dd)), np.zeros((n, K)), 0.0
M = rng.normal(size=(dd, dd))
P = 0.05 * (M @ M.T / dd + 0.1 * np.eye(dd))
for k in range(6):
    perm = rng.permutation(n)
    for s in range(0, n, b):
        B, u = perm[s:s + b], n - s
        r = resid(W, B)
        z = lam * W + R.T @ X / n
        q = (r - R[B]).T @ X[B] / n
        g = z + (u / len(B)) * q
        W = W - g @ P
        R[B] = r
        z1 = lam * W + R.T @ X / n
        wz = max(wz, np.abs(z1 - (z @ (np.eye(dd) - lam * P) + q @ (np.eye(dd) - lam * u / len(B) * P))).max())
print(f"    metric step: largest deviation from z+ = (I - lam P) z + (I - (lam u/b) P) q: {wz:.1e}")

# ---------------------------------------------------------------- (E)
n, b, D = 6, 2, 3
G = rng.normal(size=(n, D))
S2 = ((G - G.mean(0)) ** 2).sum() / (n - 1)
tot = np.zeros(n // b)
cnt = 0
for perm in itertools.permutations(range(n)):
    for j in range(n // b):
        B, U = list(perm[j * b:j * b + b]), list(perm[j * b:])
        tot[j] += ((len(U) / n) * (G[B].mean(0) - G[U].mean(0)) @ ((len(U) / n) * (G[B].mean(0) - G[U].mean(0))))
    cnt += 1
tot /= cnt
N = n // b
form = np.array([(1 - j / N) ** 2 * (1 / b - 1 / (n - j * b)) * S2 for j in range(N)])
print(f"(E) E|xi_j|^2 over all {cnt} orders, deviation from (u/n)^2 (1/b - 1/u) S^2: {np.abs(tot - form).max():.1e}; "
      f"pass mean {tot.mean():.6f} against S^2 (1 - 1/N^2)/(3b) = {S2 * (1 - 1 / N ** 2) / (3 * b):.6f}")
