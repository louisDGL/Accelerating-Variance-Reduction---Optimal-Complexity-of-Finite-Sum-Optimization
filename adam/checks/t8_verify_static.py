#!/usr/bin/env python3
"""Review of note T8, Sections 3 to 7 (agent vf_curvature; written without the author's code).
  1  Theorem 6: Jacobian by complex-free central differences of the full map (W, m, V) of a softmax problem at (W*, 0, H*), its
     eigenvalues against {roots of the quadratic, b2}; the thresholds (a) and (b) against a direct scan of eta.
  2  Proposition 7 on random softmax problems with heavy rows: l <= n, L_B <= n/b, mean of L_B >= max(1, deff/(b(K-1))), and the
     frequency of L_B >= 1 + delta over 4000 uniform blocks against the Chernoff bound (largest frequency/bound).
  3  Corollary 8: exact one-step expectation of the Lyapunov function of SAGA over N quadratic blocks in the metric A^{-1}, step
     1/(4N): largest contraction factor against 1 - 3/(16N), heavy blocks included (Bach's delta = 3 gamma^2).
  4  Proposition 9 on random (A, C_k, V): largest increase of k(A^{-p}) between grid points of p; largest left/right ratio of (b).
  5  Proposition 10: frequencies of the two failures of one feed against the bounds; the edge form: exact expectation.
  6  Proposition 11: exact probability of a missed direction by inclusion-exclusion against E/(1+E); a rotated (Hadamard) copy, where the
     diagonal floor of the method, 0.5 diag(H), is inactive: smallest eigenvalue of V in the runs that miss a direction.
  7  Section 5: exact stability limit of one block out of N (product of the N update matrices) against 2/(1 + 2 theta).
Usage: python3 adam/checks/t8_verify_static.py
"""
from fractions import Fraction
from itertools import combinations
from math import comb, log, exp

import numpy as np

rng = np.random.default_rng(77)


def soft(Z):
    E = np.exp(Z - Z.max(-1, keepdims=True))
    return E / E.sum(-1, keepdims=True)


def gauge(K):
    return np.linalg.svd(np.eye(K) - 1.0 / K)[0][:, :K - 1]


def problem(n, d, K, heavy, lam):
    X = rng.normal(size=(n, d))
    X[:heavy] *= 15
    if heavy:
        X[:heavy, 1:] = 0
        X[heavy:, 0] *= 0.02
    Y = np.eye(K)[rng.integers(0, K, n)]
    return X, Y, gauge(K), lam


def curvs(X, Y, Q, w):
    """per-row curvature matrices on the gauge subspace at w (vector of side D = (K-1) d)."""
    P = soft(X @ (Q @ w.reshape(Q.shape[1], -1)).T)
    out = []
    for x, p in zip(X, P):
        S = Q.T @ (np.diag(p) - np.outer(p, p)) @ Q
        out.append(np.kron(S, np.outer(x, x)))
    return np.array(out), P


def grad(X, Y, Q, w, lam):
    P = soft(X @ (Q @ w.reshape(Q.shape[1], -1)).T)
    return (Q.T @ ((P - Y).T @ X) / len(X)).ravel() + lam * w


def minimizer(X, Y, Q, lam):
    w = np.zeros(Q.shape[1] * X.shape[1])
    for _ in range(200):
        g = grad(X, Y, Q, w, lam)
        H = curvs(X, Y, Q, w)[0].mean(0) + lam * np.eye(len(w))
        s = np.linalg.solve(H, g)
        w = w - s / max(1.0, 0.5 * np.sqrt(g @ s) * 10)
        if np.abs(g).max() < 1e-15:
            break
    return w


def mpow(A, p):
    h, E = np.linalg.eigh(A)
    return (E * h ** p) @ E.T


def part1():
    X, Y, Q, lam = problem(12, 2, 3, 0, 0.05)
    ws = minimizer(X, Y, Q, lam)
    D = len(ws)
    Hs = curvs(X, Y, Q, ws)[0].mean(0)
    h = np.linalg.eigvalsh(Hs) + lam
    iu = np.triu_indices(D)
    worst = 0.0
    for p in (0.0, 0.3, 0.5, 1.0):
        for b1, b2 in ((0.0, 0.5), (0.5, 0.0), (0.9, 0.7), (0.9, 0.99)):
            for f in (0.05, 0.6, 1.05):
                eta = f * 2 * (1 + b1) / (1 - b1) / (h ** (1 - p)).max()

                def step(s):
                    w, m = s[:D], s[D:2 * D]
                    V = np.zeros((D, D))
                    V[iu] = s[2 * D:]
                    V = V + V.T - np.diag(np.diag(V))
                    m = b1 * m + (1 - b1) * grad(X, Y, Q, w, lam)
                    V = b2 * V + (1 - b2) * curvs(X, Y, Q, w)[0].mean(0)
                    w = w - eta * mpow(V + lam * np.eye(D), -p) @ m
                    return np.concatenate([w, m, V[iu]])
                s0 = np.concatenate([ws, np.zeros(D), Hs[iu]])
                e = 1e-5
                J = np.array([(step(s0 + e * u) - step(s0 - e * u)) / (2 * e) for u in np.eye(len(s0))]).T
                k = h ** (1 - p)
                tr = 1 + b1 - (1 - b1) * eta * k
                dd = np.sqrt((tr * tr - 4 * b1).astype(complex))
                rho = max(np.abs((tr + dd) / 2).max(), np.abs((tr - dd) / 2).max())
                meas = np.abs(np.linalg.eigvals(J)).max()
                worst = max(worst, abs(meas - max(rho, b2)))
                assert (rho < 1) == (f < 1)
    print(f"1. spectral radius of the full Jacobian against max(rho, b2), 48 cases: largest difference {worst:.1e} (double roots amplify rounding)")
    bad = 0
    for _ in range(300):
        b1 = rng.uniform(0.05, 0.97)
        rm = (1 - b1 ** .5) / (1 + b1 ** .5)
        c = np.exp(rng.uniform(0, 3 * log(1 / rm)))            # ratio max/min of kappa_j
        et = np.geomspace(rm * 0.5, 2 / rm, 20001) / np.sqrt(c)
        best = np.inf
        for k in (1.0, c):
            tr = (1 + b1 - (1 - b1) * et * k).astype(complex)
            q = np.sqrt(tr * tr - 4 * b1)
            r = np.maximum(abs(tr + q), abs(tr - q)) / 2
            best = r if k == 1.0 else np.maximum(best, r)
        reach = best.min() <= b1 ** .5 * (1 + 1e-9)
        if abs(log(c * rm * rm)) > 1e-2 and reach != (c <= rm ** -2):
            bad += 1
    print(f"   (b) existence of eta with rho = sqrt(b1) iff ratio <= r_-^-2: {bad} disagreements in 300 random cases")


def part2():
    v, fr = [np.inf, np.inf, np.inf], 0.0
    for tr in range(12):
        K = 2 + tr % 3
        n, b = 48, (4, 8, 16)[tr % 3]
        X, Y, Q, lam = problem(n, 2, K, tr % 4, 1.0 / n)
        w = rng.normal(size=(K - 1) * 2) * 0.3
        C = curvs(X, Y, Q, w)[0]
        A = C.mean(0) + lam * np.eye(len(w))
        S = mpow(A, -0.5)
        M = S @ C @ S
        l = np.linalg.eigvalsh(M)[:, -1].max()
        deff = np.trace(M.mean(0))
        R = lam * S @ S
        idx = np.argsort(rng.random((4000, n)), 1)[:, :b]
        LB = np.linalg.eigvalsh(M[idx].mean(1) + R)[:, -1]
        part = rng.permutation(n).reshape(-1, b)
        Lp = np.linalg.eigvalsh(M[part].mean(1) + R)[:, -1]
        v[0], v[1], v[2] = min(v[0], n / l), min(v[1], n / b / LB.max()), min(v[2], Lp.mean() / max(1, deff / (b * (K - 1))))
        for de in (0.1, 0.3, 0.6, 1, 2, 4):
            bd = len(w) * exp(-b * ((1 + de) * log(1 + de) - de) / (l + 1))
            if bd < 1:
                fr = max(fr, (LB >= 1 + de).mean() / bd)
        # the worst block: all the heavy rows and the largest leverages together
        o = np.argsort(-np.linalg.eigvalsh(M)[:, -1])[:b]
        v[1] = min(v[1], n / b / np.linalg.eigvalsh(M[o].mean(0) + R)[-1])
    print(f"2. smallest n/l {v[0]:.3f}, smallest (n/b)/L_B {v[1]:.3f}, smallest mean L_B/lower bound {v[2]:.3f} (all >= 1); largest frequency/Chernoff bound {fr:.3f} (<= 1)")


def part3():
    out = []
    for N, D, spread in ((3, 1, 0), (4, 2, 0), (6, 3, 3), (8, 2, 6), (12, 3, 6)):
        for rep in range(4):
            F = rng.normal(size=(N, D, D)) * np.exp(rng.normal(size=(N, 1, 1)) * spread / 2)
            lam = 0.01
            C = np.einsum("kij,klj->kil", F, F) + lam * np.eye(D)
            S = mpow(C.mean(0), -0.5)
            C = S @ C @ S                                     # component Hessians in the metric, mean I
            g = 1 / (4 * N)
            de = 3 * g * g
            n = D * (N + 1)                                    # state (theta - theta*, z_1 - z_1*, ..., z_N - z_N*)
            Ly = np.eye(n) * de
            Ly[:D, :D] = np.eye(D)
            E = np.zeros((n, n))
            zb = np.zeros((D, n))
            for k in range(N):
                zb[:, D * (k + 1):D * (k + 2)] = np.eye(D) / N
            for k in range(N):
                T = np.eye(n)
                est = zb.copy()
                est[:, :D] += C[k]
                est[:, D * (k + 1):D * (k + 2)] -= np.eye(D)
                T[:D] -= g * est
                T[D * (k + 1):D * (k + 2)] = 0
                T[D * (k + 1):D * (k + 2), :D] = C[k]
                E += T.T @ Ly @ T / N
            q = np.linalg.eigvalsh(np.diag(np.diag(Ly) ** -.5) @ E @ np.diag(np.diag(Ly) ** -.5))[-1]
            out.append((1 - q) / (3 / (16 * N)))
    print(f"3. SAGA blocks in the exact metric, 20 problems: (1 - measured factor)/(3/(16N)) smallest {min(out):.3f} (>= 1), median {np.median(out):.2f}")


def part4():
    inc, rat, ps = 0.0, 0.0, np.linspace(0, 1, 21)
    for _ in range(400):
        D = int(rng.integers(1, 6))
        O = np.linalg.qr(rng.normal(size=(D, D)))[0]
        A = (O * np.exp(rng.uniform(-5, 5, D))) @ O.T
        Cs = [np.outer(x, x) for x in rng.normal(size=(5, D)) * np.exp(rng.normal(size=(5, 1)))]
        G = mpow(A, .5)
        E = np.linalg.qr(rng.normal(size=(D, D)))[0]
        r = np.exp(rng.uniform(-2, 2, D))
        V = G @ ((E * r) @ E.T) @ G

        def k(P):
            s = mpow((P + P.T) / 2, .5)
            return max(np.linalg.eigvalsh(s @ C @ s)[-1] for C in Cs) / np.linalg.eigvalsh(s @ A @ s)[0]
        ke = np.array([k(mpow(A, -p)) for p in ps])
        inc = max(inc, (ke[1:] / ke[:-1]).max())
        kv = np.array([k(mpow((V + V.T) / 2, -p)) for p in ps])
        rat = max(rat, (kv / ((r.max() / r.min()) ** ps * ke)).max())
    print(f"4. k(A^-p): largest ratio of successive values on a grid of p {inc:.9f} (<= 1); (b): largest left/right {rat:.6f} (<= 1); 400 random cases")


def part5():
    X, Y, Q, lam = problem(60, 3, 3, 2, 1 / 60)
    w = rng.normal(size=6) * 0.2
    C, P = curvs(X, Y, Q, w)
    n, D = 60, 6
    A = C.mean(0) + lam * np.eye(D)
    S = mpow(A, -.5)
    M = S @ C @ S
    tau, lm = np.trace(M, axis1=1, axis2=2), np.linalg.eigvalsh(M)[:, -1]
    deff = tau.mean()
    q = .5 / n + .5 * tau / tau.sum()
    Bq = (lm / (n * q)).max()
    R = lam * S @ S
    line, big = [], 0.0
    for s in (40, 80, 160):
        idx = rng.choice(n, (4000, s), p=q)
        ev = np.linalg.eigvalsh((M[idx] / (n * q[idx])[:, :, None, None]).mean(1) + R)
        for de in (.3, .5, .7):
            lo = D * exp(-s * ((1 - de) * log(1 - de) + de) / (Bq + 1))
            up = D * exp(-s * ((1 + de) * log(1 + de) - de) / (Bq + 1))
            a, c = (ev[:, 0] < 1 - de).mean(), (ev[:, -1] > 1 + de).mean()
            for f, bd in ((a, lo), (c, up)):
                if bd < 1:
                    big = max(big, f / bd)
    # edge form: exact expectation and the budget
    p = np.array([.6, .25, .1, .04, .01])
    prs = list(combinations(range(5), 2))
    u = np.array([p[a] * p[c] for a, c in prs])
    th = u.sum() / 2
    pi, wt = np.minimum(1, u / th), np.maximum(u, th)
    e = np.eye(5)
    ed = [np.outer(e[a] - e[c], e[a] - e[c]) for a, c in prs]
    err = np.abs(sum(x * y * z for x, y, z in zip(pi, wt, ed)) - (np.diag(p) - np.outer(p, p))).max()
    print(f"5. B_q {Bq:.2f} <= 2 deff {2 * deff:.2f}; largest frequency/Chernoff bound {big:.3f} (<= 1); edge form: error of the expectation {err:.1e}, expected pairs {pi.sum():.3f} (<= 2), "
          f"largest possible count {len(prs)}; largest kept weight / u {(wt / u).max():.0f}")


def part6():
    for D in (8, 64, 512):
        s = 8 * D
        # P(no direction missed) = sum_j (-1)^j C(D,j) (1 - j/D)^s, exact rational for small j terms
        p0 = float(sum((-1) ** j * comb(D, j) * Fraction(D - j, D) ** s for j in range(0, min(D, 60) + 1)))
        E = D * (1 - 1 / D) ** s
        print(f"6. D = {D}: exact probability of a missed direction {1 - p0:.4f}, lower bound E/(1+E) {E / (1 + E):.4f}, E {E:.4f}")
    D = 64
    H = np.array([[1.0]])
    while len(H) < D:
        H = np.block([[H, H], [H, -H]])
    U = H / np.sqrt(D)                                         # rows of X: sqrt(D) u_j, every feature has mean square 1
    miss, mn, fl = 0, [], 0
    for _ in range(4000):
        c = np.bincount(rng.integers(0, D, 8 * D), minlength=D) / (8 * D)
        if c.min() == 0:
            miss += 1
            V = (U.T * (c * D)) @ U * 0.25                     # logistic curvature 1/4, |x|^2 = D, H = I/4
            fl += int((np.diag(V) < 0.5 * 0.25).any())
            mn.append(np.linalg.eigvalsh(V)[0])
    print(f"   Hadamard copy, D = 64: {miss} of 4000 feeds miss a direction; floor active in {fl}; largest of their smallest eigenvalues {max(mn):.1e} (H = I/4)")


def part7():
    line = []
    for th in (0.0, 0.25, 0.5, 1.0):
        for N in (200, 5000):
            def rad(a):
                e = a / N
                F = np.array([[1 - e * th * N, -e * (1 - th * N)], [1, 0]])     # block visited: x+ = x - e(z + th N (x - z)), z+ = x
                G = np.array([[1, -e * (N - 1)], [0, 1]])
                return np.abs(np.linalg.eigvals(G @ F)).max()
            lo, hi = 1e-3, 5.0
            for _ in range(50):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if rad(mid) < 1 else (lo, mid)
            line.append(f"theta {th} N {N}: {lo:.4f}/{2 / (1 + 2 * th):.4f}")
    print("7. one block, b1 = 0, exact limit of eta L_B / formula: " + "; ".join(line))


for f in (part1, part2, part3, part4, part5, part6, part7):
    f()
