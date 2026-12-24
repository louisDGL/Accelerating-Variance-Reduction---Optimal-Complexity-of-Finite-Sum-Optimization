"""T7 of the Adam study (note paper/adam/notes/t7_visit_table.tex): checks of the worst-case linear convergence of the
visit-weighted table with a first moment (Theorem 8) and a search for the largest stable step.

(A) The delay kernel K of the proof: largest row sum and largest exponentially weighted column sum, against S - 1 and
    e (S - 1), S = N + beta/(1 - beta), at the largest contraction 1 - rho allowed by the theorem.
(B) The inequality of the theorem on random ridge least squares and logistic problems, from an empty table, at the
    step of the theorem, orders: cyclic, sorted by norm, a fresh permutation per pass, greedy adversarial (the unvisited
    block that gives the largest objective after its step); constant metrics (identity, Newton) and metrics redrawn
    at every update; in every other run two random extra rows are rewritten before each update. Printed: the largest
    value over T of D_T / bound(T).
(C) Largest stable step, cyclic order, least squares, no momentum: theta = gamma N L_B at which the spectral radius of the
    map of one pass first exceeds 1; the smallest value found by a random search with local improvement, for the
    visit weight and for the weight one.
(D) Identical rows (one direction, curvature 1, so L_B = 1) in the SAME order at every pass: spectral radius of the map of
    one pass at a fixed step per pass theta = gamma N and at a fixed step per update x = gamma, N growing; root of the
    characteristic equation of the limit delay equation for the weight one.

Usage (from the repository root, on the cluster): python3 adam/checks/t7_linear.py [--part abcd]   (under a minute each)
"""
import argparse
import math
import multiprocessing as mp
import os

import numpy as np

E = math.e
A1, A2 = 2 / (4 - E), E / (4 - E)                      # constants of the theorem


# ---------------------------------------------------------------- (A)
def kernel(N, beta, y):
    """Row sums of K at late times and columns sums weighted by rho^-(t-r), rho = 1 - y."""
    T = 6 * N + int(60 / (1 - beta))
    w = np.zeros((T, T))
    for t in range(T):
        k, j = divmod(t, N)
        for r in range(max(0, (k - 1) * N), t):
            w[t, r] = 1 - (t - r) / N if r >= k * N else 1 - (j + 1) / N
    K, acc = np.zeros((T, T)), np.zeros(T)
    # K_t = beta K_{t-1} + (1 - beta) w_t + beta 1[r = t-1] (sum_k (1-beta) beta^k 1[t-k <= r < t])
    late = np.array([[beta ** (t - r) if r < t else 0.0 for r in range(T)] for t in range(T)])
    for t in range(T):
        acc = beta * acc + (1 - beta) * w[t]
        K[t] = acc + late[t]
    rho = 1 - y
    row = K.sum(1).max()
    R = np.arange(T)
    col = 0.0
    for r in range(N, 3 * N):
        col = max(col, float((K[:, r] * np.where(R > r, rho ** -(R - r).astype(float), 0.0)).sum()))
    return row, col


def part_a():
    print("(A)  N  beta     S-1   largest row sum   weighted column sum / (S-1)   (must be <= e = 2.718)")
    for N in (2, 5, 20, 60):
        for beta in (0.0, 0.5, 0.9):
            S = N + beta / (1 - beta)
            row, col = kernel(N, beta, 1 / (2 * S))
            print(f"    {N:3d} {beta:4.1f} {S - 1:8.2f} {row:12.4f} {col / (S - 1):20.4f}")
            assert row <= S - 1 + 1e-9 and col <= E * (S - 1) + 1e-9


# ---------------------------------------------------------------- (B)
def instance(kind, rng, N, b, D, spread):
    n = N * b
    scale = np.exp(rng.normal(size=n) * spread)[:, None]
    X = rng.normal(size=(n, D)) @ np.diag(np.logspace(0, -1.0, D)) @ np.linalg.qr(rng.normal(size=(D, D)))[0] * scale
    lam = 10.0 ** rng.uniform(-3, 0)
    y = rng.normal(size=n) if kind == "ls" else np.sign(rng.normal(size=n) + X[:, 0])
    return X, y, lam


def oracle(kind, X, y, lam):
    if kind == "ls":
        g = lambda W, i: X[i] * (X[i] @ W - y[i])[:, None]
        F = lambda W: 0.5 * np.mean((X @ W - y) ** 2) + 0.5 * lam * W @ W
        H = lambda W, i: np.ones(len(i))
    else:
        s = lambda z: 1 / (1 + np.exp(np.clip(z, -500, 500)))
        g = lambda W, i: -(y[i] * s(y[i] * (X[i] @ W)))[:, None] * X[i]
        F = lambda W: np.mean(np.logaddexp(0, -y * (X @ W))) + 0.5 * lam * W @ W
        H = lambda W, i: (lambda p: p * (1 - p))(s(y[i] * (X[i] @ W)))
    W = np.zeros(X.shape[1])
    al = np.arange(len(X))
    for _ in range(200):
        G = g(W, al).mean(0) + lam * W
        Hm = (X * H(W, al)[:, None]).T @ X / len(X) + lam * np.eye(len(W))
        st = np.linalg.solve(Hm, G)
        a = 1.0
        while F(W - a * st) > F(W) and a > 1e-12:
            a /= 2
        W = W - a * st
        if np.abs(st).max() < 1e-13:
            break
    return g, F, H, W


def one_b(args):
    kind, order, metric, beta, seed = args
    rng = np.random.default_rng([seed, 77])
    N, b, D = int(rng.integers(2, 9)), int(rng.integers(1, 4)), 3
    X, y, lam = instance(kind, rng, N, b, D, 0.8)
    g, F, H, Ws = oracle(kind, X, y, lam)
    n = N * b
    al = np.arange(n)
    Fs = F(Ws)
    # for the logistic loss the Hessian weights are at most 1/4 everywhere and the convexity is at least lam: global
    # constants; for least squares the weights are 1
    cmax = 1.0 if kind == "ls" else 0.25
    I = np.eye(D)
    fixed = None
    if order in ("cyclic", "sorted"):
        fixed = al if order == "cyclic" else np.argsort((X ** 2).sum(1))
    Hl = (X.T @ X / n + lam * I) if kind == "ls" else lam * I        # lower bound of the Hessian of F
    Hn = X.T @ X / n * cmax + lam * I
    base = I if metric == "identity" else np.linalg.inv(Hn)
    fam = [base]
    if metric == "moving":
        for _ in range(6):
            M = np.linalg.qr(rng.normal(size=(D, D)))[0]
            fam.append(np.linalg.cholesky(base) @ M @ np.diag(rng.uniform(0.6, 1.6, D)) @ M.T @ np.linalg.cholesky(base).T)
    fam = [0.5 * (P + P.T) for P in fam]
    c = 2 if metric == "moving" else 1
    # constants valid for every block that can be met: every b-subset when the order is free
    if fixed is not None:
        blocks = [fixed[s:s + b] for s in range(0, n, b)]
    else:
        import itertools
        blocks = [list(B) for B in itertools.combinations(range(n), b)] if n <= 24 else None
    mu, LB = np.inf, 0.0
    for P in fam:
        C = np.linalg.cholesky(P)
        mu = min(mu, np.linalg.eigvalsh(C.T @ Hl @ C)[0])
        for B in blocks:
            LB = max(LB, np.linalg.eigvalsh(C.T @ (X[B].T @ X[B] / b * cmax + lam * I) @ C)[-1])
    S = N + beta / (1 - beta)
    gam = 1 / (2 * c * LB * S)
    # ---- the method
    W0 = rng.normal(size=D) * rng.choice([0.0, 1.0, 5.0])
    W, m = W0.copy(), np.zeros(D)
    J, G0, empty = np.zeros((n, D)), g(W0, al), np.ones(n)
    refresh = seed % 2 == 1                            # every other instance: two random extra rows per update
    star = lambda v: max(float(v @ P @ v) for P in fam)
    Ds, xi = [F(W0) - Fs], []
    # number of updates: enough for a factor e^-3 of the theorem, at most 3000
    T = int(min(3000, 3 / (gam * mu))) + 2 * N
    t = 0
    while t < T:
        perm = fixed if fixed is not None else rng.permutation(n)
        left = [perm[s:s + b] for s in range(0, n, b)]
        for j in range(N):
            P = fam[int(rng.integers(len(fam)))]
            u = n - j * b
            if refresh:                                # extra rows rewritten at the current iterate before the estimator
                ex = rng.integers(0, n, 2)
                J[ex], empty[ex] = g(W, ex), 0.0
            pick = 0
            if order == "greedy":
                vals = []
                for B in left:
                    gg = J.mean(0) + lam * W + (u / n) * (g(W, B) - J[B]).mean(0)
                    vals.append(F(W - gam * P @ (beta * m + (1 - beta) * gg)))
                pick = int(np.argmax(vals))
            B = left.pop(pick)
            if t < N:                                  # sum of c_i G_i(W_0) / n over the rows whose entry is still empty
                U = np.concatenate([B] + left)
                ci = np.zeros(n)
                ci[U] = -1.0
                ci[B] += u / b
                xi.append(star((ci * empty) @ G0 / n))
            G = g(W, B)
            gg = J.mean(0) + lam * W + (u / n) * (G - J[B]).mean(0)
            J[B], empty[B] = G, 0.0
            m = beta * m + (1 - beta) * gg
            W = W - gam * P @ m
            Ds.append(F(W) - Fs)
            t += 1
    C0 = Ds[0] + (A1 / (c * LB) * beta / ((1 - beta) * S) * star(G0.mean(0) + lam * W0) + A2 / (c * LB) * np.mean(xi))
    Ds = np.array(Ds)
    bound = (1 - gam * mu) ** np.arange(len(Ds)) * C0
    ok = Ds > 1e-12 * max(1.0, abs(Fs))
    late = ok & (np.arange(len(Ds)) >= 2 * N)
    return kind, order, metric, beta, float((Ds / bound)[ok].max()), float((Ds / bound)[late].max()) if late.any() else 0.0


def part_b(pool):
    jobs = [(k, o, m, be, s) for k in ("ls", "logistic") for o in ("cyclic", "sorted", "fresh", "greedy")
            for m in ("identity", "newton", "moving") for be in (0.0, 0.9) for s in range(20)]
    res = pool.map(one_b, jobs, chunksize=4)
    print(f"(B) {len(jobs)} runs: largest D_T / bound(T) over all T (must be <= 1; T = 0 included, where it is D_0/C_0) / over "
          "T >= 2N, and over the runs of a line")
    for k in ("ls", "logistic"):
        for o in ("cyclic", "sorted", "fresh", "greedy"):
            print(f"    {k:9s} {o:7s} " + "  ".join(
                f"{m} b1={be}: {max(r[4] for r in res if r[:4] == (k, o, m, be)):.3f}/"
                f"{max(r[5] for r in res if r[:4] == (k, o, m, be)):.3f}"
                for m in ("identity", "newton", "moving") for be in (0.0, 0.9)))
    assert max(r[4] for r in res) <= 1 + 1e-9


# ---------------------------------------------------------------- (C)
def rad(A, theta, weight):
    """Spectral radius of one pass, rows a_i (rank-one Hessians), b = 1, cyclic, P = I, no ridge, step theta/(N L_B)."""
    N, D = A.shape
    L = (A ** 2).sum(1).max()
    gam = theta / (N * L)
    M = np.eye(D + N)                                  # state (W, r), J_i = r_i a_i
    for j in range(N):
        w = (1 - j / N) if weight == "visit" else 1.0
        # g = A^T r / N + w a_j (a_j.W - r_j)
        row = A[j] @ M[:D] - M[D + j]                  # a_j.W - r_j as a function of the state at the start of the pass
        g = A.T @ M[D:] / N + w * np.outer(A[j], row)
        new = A[j] @ M[:D]
        M[:D] = M[:D] - gam * g
        M[D + j] = new
    return float(np.abs(np.linalg.eigvals(M)).max())


def crit(A, weight, grid):
    for i, th in enumerate(grid):
        if rad(A, th, weight) > 1 + 1e-9:
            lo, hi = (grid[i - 1] if i else 0.0), th
            for _ in range(12):
                mid = 0.5 * (lo + hi)
                lo, hi = (lo, mid) if rad(A, mid, weight) > 1 + 1e-9 else (mid, hi)
            return hi
    return np.inf


def one_c(args):
    N, D, weight, seed, iters = args
    rng = np.random.default_rng([seed, N, D, 5])
    grid = np.exp(np.linspace(math.log(0.5), math.log(6.0 * N), 26))
    best, bA = np.inf, None
    for _ in range(iters // 3):
        A = rng.normal(size=(N, D)) * np.exp(rng.normal(size=(N, 1)) * rng.choice([0.0, 0.7]))
        if rng.random() < 0.4:                         # rows sorted along a direction: slow drift of the row law
            A = A[np.argsort(np.arctan2(A[:, 1], A[:, 0]))]
        v = crit(A, weight, grid)
        if v < best:
            best, bA = v, A
    if bA is None:
        return N, D, weight, np.inf
    sig = 0.5
    for _ in range(2 * iters // 3):
        A = bA + sig * rng.normal(size=bA.shape) * (rng.random(size=(N, 1)) < 0.5)
        v = crit(A, weight, grid[grid < 1.3 * best])
        if v < best:
            best, bA = v, A
        else:
            sig = max(0.02, sig * 0.97)
    return N, D, weight, best


def part_c(pool, w):
    Ns = (2, 4, 8, 16, 32)
    jobs = [(N, 2, wt, s, 150 if N <= 16 else 60) for wt in ("visit", "one") for N in Ns for s in range(8)]
    res = pool.map(one_c, jobs, chunksize=1)
    print("(C) smallest theta = gamma N L_B found at which one cyclic pass is unstable (8 searches, D = 2, rank-one rows; "
          "the theorem allows theta <= 1/2)")
    for wt in ("visit", "one"):
        print(f"    {wt:6s} " + "  ".join(f"N={N}: {min(r[3] for r in res if r[0] == N and r[2] == wt):7.2f}" for N in Ns))
    print("    identical rows (D = 1): " + "  ".join(
        f"N={N}: visit {crit(np.ones((N, 1)), 'visit', np.linspace(0.2, 4 * N, 400)) / N:.3f} N, one "
        f"{crit(np.ones((N, 1)), 'one', np.linspace(0.2, 4 * N, 400)) / N:.3f} N" for N in (4, 16, 64)))


# ---------------------------------------------------------------- (D)
def rad_same(N, gam, weight):
    """Identical rows, one direction, curvature 1, b = 1, cyclic order; state (W, J_1, ..., J_N)."""
    M = np.eye(N + 1)
    Jbar = M[1:].sum(0) / N
    for j in range(N):
        d = M[0] - M[1 + j]
        g = Jbar + (1 - j / N if weight == "visit" else 1.0) * d
        Jbar = Jbar + d / N
        M[1 + j] = M[0].copy()
        M[0] = M[0] - gam * g
    return float(np.abs(np.linalg.eigvals(M)).max())


def part_d(pool):
    from scipy.optimize import brentq
    print("(D) identical rows, same order at every pass: spectral radius of one pass")
    ths, xs, Ns = (1, 2, 4, 8, 16, 20, 32, 64), (0.05, 0.1, 0.25, 0.5, 1.0), (16, 64, 128, 256, 512)
    for wt in ("visit", "one"):
        print(f"    {wt}, fixed step per pass theta = gamma N L_B:   " + " ".join(f"{t:>6}" for t in ths))
        r = pool.starmap(rad_same, [(N, t / N, wt) for N in Ns for t in ths], chunksize=1)
        for i, N in enumerate(Ns):
            print(f"        N = {N:4d}                                      " + " ".join(f"{v:6.3f}" for v in r[i * len(ths):(i + 1) * len(ths)]))
        print(f"    {wt}, fixed step per update x = gamma L_B:       " + " ".join(f"{x:>6}" for x in xs))
        r = pool.starmap(rad_same, [(N, x, wt) for N in Ns for x in xs], chunksize=1)
        for i, N in enumerate(Ns):
            print(f"        N = {N:4d}                                      " + " ".join(f"{v:6.3f}" for v in r[i * len(xs):(i + 1) * len(xs)]))
        lo, hi = 10.0, 30.0
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            lo, hi = (lo, mid) if rad_same(512, mid / 512, wt) > 1 else (mid, hi)
        print(f"        critical theta at N = 512: {hi:.2f}")
    om = brentq(lambda w: w - math.pi - 2 * math.atan(w), 4, 6.2)
    print(f"    weight one, limit N -> infinity: s^2 + c (1 + s)(1 - e^-s) = 0 has the root i omega, omega = {om:.4f}, at "
          f"c = {om ** 2 / (2 * math.sin(om / 2) * math.sqrt(1 + om ** 2)):.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="abcd")
    a = ap.parse_args()
    nw = len(os.sched_getaffinity(0))
    if "a" in a.part:
        part_a()
    with mp.Pool(nw) as pool:
        if "b" in a.part:
            part_b(pool)
        if "c" in a.part:
            part_c(pool, nw)
        if "d" in a.part:
            part_d(pool)
