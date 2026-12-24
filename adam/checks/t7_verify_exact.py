"""Exact mean-square rate of the visit-weighted table under fresh uniform permutations for IDENTICAL rows (dimension one,
curvature 1, b = 1, L_B = mu = 1), any number N of blocks (agent vf_estimator; note paper/adam/notes/t7_visit_table.tex,
open conjecture and corollary on fresh permutations). No sampling.

State: the iterate W and the table s_1..s_N (values of W at the last visits). Given the past, the next row is uniform among the
unvisited ones, so the expectations of the products of (W, T = sum of all s, A = sum of the unvisited s) and of
B = sum of s^2 over the unvisited, C = sum of s^2 over the visited rows, obey a closed linear recursion of size 8. Its product
over a pass, with A = T, B = B + C, C = 0 at the start, has a spectral radius R; the rate of the root mean square is
-log(R)/2 nats per pass. Compared with the estimate from the root mean square of 24 and 2000 simulated runs, and with the
enumeration of all orders for N <= 6.

Second part: ONE ROW PER AXIS (rows sqrt(N) e_i, H = I, L_B = N, mu = 1). The coordinates decouple; with sigma = 1 - j/N the
fraction of the pass left when the row is visited (uniform on {1/N,...,1}), a pass maps (W, s) linearly; the 3 x 3 matrix of the second
moments is averaged exactly, for finite N and for N -> infinity (sigma uniform on [0, 1]); at x = 1 its limit has the
spectral radius 1/3 + sqrt(7/15) = 1.0165 > 1.

Usage: python3 adam/checks/t7_verify_exact.py      (under a minute on 4 cores)
"""
import itertools
import math
import multiprocessing as mp
import os

import numpy as np
from scipy.special import dawsn

PAIRS = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]           # products of (W, T, A); then B, C at 6, 7


def rate(N, g):
    M = np.eye(8)
    M[2], M[4], M[5] = M[1], M[3], M[3]                             # start of the pass: A = T
    M[6] = np.eye(8)[6] + np.eye(8)[7]
    M[7] = 0
    for j in range(N):
        u = N - j
        # new (W, T, A) = L (W, T, A) + v s_i
        L = np.array([[1 - g * u / N, -g / N, 0], [1.0, 1.0, 0], [0, 0, 1.0]])
        v = np.array([g * u / N, -1.0, -1.0])
        S = np.zeros((8, 8))
        for a, (p, q) in enumerate(PAIRS):
            for x in range(3):
                for y in range(3):
                    S[a, PAIRS.index((min(x, y), max(x, y)))] += L[p, x] * L[q, y]
                # cross terms with s_i: E[z s_i] = E[z A] / u
                S[a, PAIRS.index((min(x, 2), max(x, 2)))] += (L[p, x] * v[q] + L[q, x] * v[p]) / u
            S[a, 6] += v[p] * v[q] / u
        S[6, 6] = 1 - 1 / u
        S[7, 7] = 1
        S[7, 0] = 1
        M = S @ M
    return -0.5 * math.log(np.abs(np.linalg.eigvals(M)).max())


def enum(N, g):
    S = 0
    for pi in itertools.permutations(range(N)):
        M = np.eye(N + 1)
        for j, i in enumerate(pi):
            d = M[0] - M[1 + i]
            G = M[1:].mean(0) + (1 - j / N) * d
            M[1 + i] = M[0].copy()
            M[0] = M[0] - g * G
        S = S + np.kron(M, M)
    return -0.5 * math.log(np.abs(np.linalg.eigvals(S / math.factorial(N))).max())


def sim(a):
    N, g, runs = a
    r = np.random.default_rng([N, runs])
    W, s = np.ones(runs), np.zeros((runs, N))
    a, out = np.arange(runs), []
    for k in range(30):
        pi = np.argsort(r.random((runs, N)), axis=1)
        T = s.sum(1)
        for j in range(N):
            d = W - s[a, pi[:, j]]
            G = T / N + (1 - j / N) * d
            T = T + d
            s[a, pi[:, j]] = W
            W = W - g * G
        out.append(0.5 * math.log((W ** 2).mean() + 1e-300))
    return (out[5] - out[29]) / 24


def axis_factor(x, N=None):
    """spectral radius of the second-moment matrix of one pass, one row per axis; N = None: the limit"""
    if N is None:
        z, w = np.polynomial.legendre.leggauss(12)                   # exact for the polynomials of degree 4 met here
        sg, w = (z + 1) / 2, w / 2
    else:
        sg, w = np.arange(1, N + 1) / N, np.full(N, 1.0 / N)
    S = np.zeros((3, 3))
    for q, p in zip(sg, w):
        if N is None:
            sn = np.array([1.0, -x * (1 - q)])                       # W at the visit
            Wn = (1 - 2 * x * q) * sn + np.array([0, x * q])
        else:
            sn = np.array([1.0, -x * (1 - q)])
            Wn = sn - x / N * np.array([0, 1.0]) - x * q * (sn - np.array([0, 1.0])) - x * (q - 1 / N) * sn
        a, b, c, d = Wn[0], Wn[1], sn[0], sn[1]
        S += p * np.array([[a * a, 2 * a * b, b * b], [a * c, a * d + b * c, b * d], [c * c, 2 * c * d, d * d]])
    return np.abs(np.linalg.eigvals(S)).max()


def row(a):
    return [rate(*x) for x in a]


if __name__ == "__main__":
    print("closed recursion against the enumeration of all orders, largest difference:",
          max(abs(rate(N, g) - enum(N, g)) for N in (2, 3, 4, 5, 6) for g in (0.2, 0.5, 1.0, 1.4)))
    Ns, xs = (2, 5, 8, 16, 32, 64, 256, 1024, 4096), (0.1, 1 / 3, 0.5, 0.6, 0.75, 0.9, 1.0, 1.1, 1.5)
    with mp.Pool(len(os.sched_getaffinity(0))) as pool:
        T = pool.map(row, [[(N, x) for x in xs] for N in Ns], chunksize=1)
        print("exact nats per pass (root mean square) at a step x per UPDATE, x = " + ", ".join(f"{x:.3g}" for x in xs))
        for N, t in zip(Ns, T):
            print(f"   N = {N:5d}: " + "  ".join(f"{v:+.4f}" for v in t))
        print("same, times N, at x = 1: " + "  ".join(f"{N * t[6]:.4f}" for N, t in zip(Ns, T)))
        cs = (1, 4, 8, 16, 32, 64)
        T = pool.map(row, [[(N, c / N) for c in cs] for N in Ns[3:]], chunksize=1)
        print("exact nats per pass at a step c per PASS, c = " + ", ".join(map(str, cs)) + "; limits "
              + " ".join(f"{-math.log(abs(1 - 2 * math.sqrt(c / 2) * dawsn(math.sqrt(c / 2)))):.4f}" for c in cs))
        for N, t in zip(Ns[3:], T):
            print(f"   N = {N:5d}: " + "  ".join(f"{v:+.4f}" for v in t))
        J = [(N, x, runs) for N in (16, 64, 256) for x in (0.5, 1.0) for runs in (24, 2000)]
        for j, v in zip(J, pool.map(sim, J, chunksize=1)):
            print(f"simulation N = {j[0]}, x = {j[1]}, {j[2]} runs, passes 6 to 30: {v:+.4f}   exact {rate(j[0], j[1]):+.4f}")
    from scipy.optimize import brentq
    print("one row per axis: factor per pass of the second moment, N = 2, 4, 5, 16, 256, 4096 and the limit")
    for x in (1 / 3, 0.5, 0.75, 0.9, 1.0, 1.5):
        v = [axis_factor(x, N) for N in (2, 4, 5, 16, 256, 4096)] + [axis_factor(x)]
        print(f"   x = {x:.3f}: " + "  ".join(f"{u:.5f}" for u in v) + f"   (limit in nats of the root mean square {-0.5 * math.log(v[-1]):+.4f})")
    print(f"   1/3 + sqrt(7/15) = {1 / 3 + math.sqrt(7 / 15):.6f}; the limit factor is 1 at x = {brentq(lambda x: axis_factor(x) - 1, 0.6, 1.0):.5f}; "
          f"largest limit factor on x in [0.001, 0.5] times e^x: {max(axis_factor(x) * math.exp(x) for x in np.linspace(0.001, 0.5, 500)):.5f}")
