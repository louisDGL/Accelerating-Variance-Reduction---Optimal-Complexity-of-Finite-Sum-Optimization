"""Attempt (agent vf_estimator) to refute the open conjecture of paper/adam/notes/t7_visit_table.tex: quadratics, a fresh uniform
permutation per pass, step gamma <= 1/(2 L_B) per update, visit weight: at least min(c1, c2 N gamma mu) nats per pass in mean
square with absolute constants.

(E) Exact mean-square factor: with rank-one rows, b = 1, no ridge, the state (W, a_i.W at the last visit) is mapped linearly by a
    pass; the spectral radius R of E[M x M] over all N! permutations gives the rate -log(R)/2. A search over the rows (random
    starts, then local moves) minimizes rate / min(1, N gamma mu), N = 2 to 6, at gamma L_B = 1/2 and at 1/3, 1.
(M) Larger N by simulation (root mean square of 200 runs, passes 6 to 25): families made to be hard: few long rows among many
    short ones, at an angle; every family printed with rate / min(1, N gamma mu).

Usage: python3 adam/checks/t7_verify_conj.py      (about a minute or two on 8 cores)
"""
import itertools
import math
import multiprocessing as mp
import os

import numpy as np


def exact(A, x):
    N, D = A.shape
    gam = x / (A ** 2).sum(1).max()
    S = np.zeros(((D + N) ** 2, (D + N) ** 2))
    cnt = 0
    for pi in itertools.permutations(range(N)):
        M = np.eye(D + N)
        for j, i in enumerate(pi):
            v = A[i] @ M[:D]
            g = A.T @ M[D:] / N + (1 - j / N) * np.outer(A[i], v - M[D + i])
            M[D + i] = v
            M[:D] = M[:D] - gam * g
        S += np.kron(M, M)
        cnt += 1
    # the components of W outside the span of the rows do not exist when A has rank D
    R = np.abs(np.linalg.eigvals(S / cnt)).max()
    mu = np.linalg.eigvalsh(A.T @ A / N)[0]
    return -0.5 * math.log(R), N * gam * mu


def score(A, x):
    r, y = exact(A, x)
    if y < 0.3:                                                      # below, the rate is N gamma mu to first order (ratio 1)
        return np.inf
    return r / min(1.0, y)


def search(a):
    N, D, x, seed, it = a
    r = np.random.default_rng([seed, N, D, 1])
    best, bA = np.inf, None
    for _ in range(it // 3):
        A = r.normal(size=(N, D)) * np.exp(r.normal(size=(N, 1)) * r.choice([0, 0.5, 1.5]))
        if r.random() < 0.5:                                        # near groups of rows on orthogonal axes
            A = np.eye(D)[r.integers(0, D, N)] * np.exp(0.3 * r.normal(size=(N, 1))) + 0.05 * r.normal(size=(N, D))
        v = score(A, x)
        if v < best:
            best, bA = v, A
    if bA is None:
        return N, D, x, np.inf, (np.nan, np.nan)
    sg = 0.4
    for _ in range(it):
        A = bA + sg * np.abs(bA).max() * r.normal(size=bA.shape) * (r.random(size=(N, 1)) < 0.5)
        v = score(A, x)
        if v < best:
            best, bA = v, A
        else:
            sg = max(1e-3, sg * 0.97)
    return N, D, x, best, exact(bA, x)


def fam(name, N):
    k = max(1, N // 16)
    if name == "one long":                                          # one long row, the others short on the other axis
        A = np.tile([0.0, 1.0], (N, 1))
        A[0] = [math.sqrt(N), 0]
        return A
    if name == "one long 45":
        A = np.tile([0.0, 1.0], (N, 1))
        A[0] = [math.sqrt(N), math.sqrt(N)]
        return A
    if name == "1/16 long":
        A = np.tile([0.0, 1.0], (N, 1))
        A[:k] = [4.0, 0.0]
        return A
    if name == "1/16 long 45":
        A = np.tile([0.0, 1.0], (N, 1))
        A[:k] = [4.0, 4.0]
        return A
    if name == "fan":                                               # directions spread over a small angle
        t = np.linspace(-0.3, 0.3, N)
        return np.c_[np.cos(t), np.sin(t)]
    if name == "two rows an axis":
        return np.eye(N // 2)[np.arange(N) % (N // 2)]
    if name == "simplex":                                           # e_i - mean + small common part
        return np.eye(N)[:, :N] - 1.0 / N + 1.0 / math.sqrt(N) / 3
    raise ValueError(name)


def simul(a):
    name, N, x, seed = a
    A = fam(name, N)
    r = np.random.default_rng([seed, N, 7])
    gam = x / (A ** 2).sum(1).max()
    W = r.normal(size=A.shape[1])
    s = np.zeros(N)
    out, sc = [], 0.0
    for k in range(26):
        Jb = A.T @ s / N
        for j, i in enumerate(r.permutation(N)):
            v = A[i] @ W
            d = (v - s[i]) * A[i]
            W = W - gam * (Jb + (1 - j / N) * d)
            Jb = Jb + d / N
            s[i] = v
        m = math.sqrt(W @ W + s @ s / N) + 1e-300
        W, s, sc = W / m, s / m, sc + math.log(m)
        out.append(sc)
    return out


if __name__ == "__main__":
    with mp.Pool(len(os.sched_getaffinity(0))) as pool:
        jobs = [(N, D, x, s, {2: 300, 3: 300, 4: 150, 5: 40, 6: 0}[N]) for N in (5, 4, 3, 2) for D in (1, 2, 3) if D <= N
                for x in (1 / 3, 0.5, 1.0) for s in range(4)]
        res = pool.map(search, jobs, chunksize=1)
        print("(E) smallest exact rate / min(1, N gamma mu) found, over 4 searches [rate, N gamma mu of that instance]")
        for x in (1 / 3, 0.5, 1.0):
            for D in (1, 2, 3):
                line = []
                for N in (2, 3, 4, 5):
                    c = [r for r in res if r[:3] == (N, D, x)]
                    if c:
                        b = min(c, key=lambda r: r[3])
                        line.append(f"N={N}: {b[3]:.3f} [{b[4][0]:.4f}, {b[4][1]:.4f}]")
                print(f"    gamma L_B = {x:.3f}, D = {D}:  " + "  ".join(line))
        names = ("one long", "one long 45", "1/16 long", "1/16 long 45", "fan", "two rows an axis", "simplex")
        Ns, runs, xs = (32, 128, 512), 200, (0.5, 1.0)
        jobs = [(f, N, x, s) for N in Ns[::-1] for f in names for x in xs for s in range(runs if N < 512 else 64)
                if not (N == 512 and f in ("two rows an axis", "simplex"))]
        o = pool.map(simul, jobs, chunksize=4)
        L = {}
        for j, v in zip(jobs, o):
            L.setdefault(j[:3], []).append(v)
        print("(M) nats per pass, rms over runs (passes 6 to 25), and the ratio to min(1, N gamma mu)")
        for f in names:
            for x in xs:
                line = []
                for N in Ns:
                    if (f, N, x) not in L:
                        continue
                    v = np.array(L[(f, N, x)])
                    lm = lambda k: 0.5 * (np.logaddexp.reduce(2 * v[:, k]) - math.log(len(v)))
                    A = fam(f, N)
                    y = N * x / (A ** 2).sum(1).max() * np.linalg.eigvalsh(A.T @ A / N)[0]
                    rt = (lm(5) - lm(24)) / 19
                    line.append(f"N={N}: {rt:+.3f} ({rt / min(1, y):.2f})")
                print(f"    {f:17s} gamma L_B = {x}:  " + "  ".join(line))
