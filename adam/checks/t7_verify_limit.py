"""Independent check (agent vf_estimator) of the limit of many blocks (paper/adam/notes/t7_visit_table.tex, limit theorem and
corollary on fresh permutations). Written from the statements, not from t7_meanfield.py.

(Q) q(c) from a power series of the closed form and from Dawson's function; zero, minimum, threshold; the bracket of the closed
    form is monotone along the pass; rate ratios visit / weight one and independent at small c; spectral radius of weight one.
(L) E max_t |W_t - w(t/N)|^2 against C (1/n + 1/N^2): general positive semi-definite rows, metric P, ridge lam > 0, empty
    table; the limit equation integrated by a second-order scheme of my own, whole path (not only the ends of the passes).
    First with b fixed and n growing, then n fixed and b growing: the error must follow 1/n until 1/N^2 takes over.
(C) fresh permutations, heterogeneous rows, repeated for 40 passes: root mean square factor per pass against max |q(c h)|.

Usage: python3 adam/checks/t7_verify_limit.py      (under a minute on 8 cores)
"""
import math
import multiprocessing as mp
import os

import numpy as np
from scipy.special import dawsn


def q(c):
    x = np.sqrt(np.asarray(c, float) / 2)
    return 1 - 2 * x * dawsn(x)


def bracket(c, zeta, m=4000):
    s = np.linspace(zeta, 1, m + 1)
    f = np.exp(c * (s * s - 1) / 2)
    return 1 - c * np.trapz(f, s)


def one_map(c, m=4000):
    """weight one: x' = -c (x + Y - t a), Y' = x; the pair (x, a) after a pass, midpoint exponential of a linear system"""
    from scipy.linalg import expm
    # state (x, Y, t, a, 1): linear with constant coefficients once t is a state
    A = np.zeros((5, 5))
    A[0, 0] = A[0, 1] = -c
    # the product t a is a state p with p' = a
    A = np.zeros((4, 4))                                             # (x, Y, p, a)
    A[0, 0] = A[0, 1] = -c
    A[0, 2] = c
    A[1, 0] = 1
    A[2, 3] = 1
    M = expm(A)
    return np.array([[M[0, 0], M[0, 3]], [M[1, 0], M[1, 3]]])


def rad(c):
    return float(np.abs(np.linalg.eigvals(one_map(c))).max())


def part_Q():
    cs = np.array([0.1, 0.5, 1.0, 1.70807, 4.512, 10, 40])
    ser = [1 - c * sum(math.exp(-c / 2 + k * math.log(c / 2) - math.lgamma(k + 1)) / (2 * k + 1) for k in range(400)) for c in cs]
    print("(Q) largest |series - Dawson| ", np.abs(np.array(ser) - q(cs)).max())
    g = np.exp(np.linspace(math.log(1e-3), math.log(1e6), 2000001))
    v = q(g)
    i = v.argmin()
    print(f"    minimum {v[i]:.6f} at {g[i]:.4f}; max |q| on [1e-3, 1e6] {np.abs(v).max():.6f}; first c with |q| <= -min: "
          f"{g[np.abs(v) <= -v[i] + 1e-12][0]:.5f}; max |q| beyond 0.98107: {np.abs(v[g >= 0.98107]).max():.6f}; "
          f"zero between {g[v > 0][-1]:.5f} and {g[v < 0][0]:.5f}")
    mono = max(max(np.diff([bracket(c, z) for z in np.linspace(1, 0, 60)])) for c in cs)
    print(f"    largest increase of the bracket along the pass: {mono:.2e} (<= 0: decreasing)")
    for c in (0.25, 0.5, 1.0):
        r = -math.log(abs(float(q(c))))
        print(f"    c = {c}: rates visit {r:.4f}, one {-math.log(rad(c)):.4f}, indep {c:.4f}; visit/one "
              f"{r / -math.log(rad(c)):.3f}, visit/indep {r / c:.3f}")
    gg = np.exp(np.linspace(math.log(0.05), math.log(600), 3000))
    rr = np.array([rad(c) for c in gg])
    print(f"    weight one: smallest radius on [0.05, 600] minus 1/e: {rr.min() - math.exp(-1):.5f} at c = {gg[rr.argmin()]:.1f}")


def rows(n, r, D=3):
    M = r.normal(size=(n, D, 2)) * np.array([1.3, 0.8, 0.4])[:, None]
    H = M @ M.transpose(0, 2, 1) / 2
    return H, r.normal(size=(n, D))


def path(a):
    n, b, c, lam, K, seed = a
    r = np.random.default_rng([seed, n, b])
    D = 3
    H, ci = rows(n, r)
    P = np.array([[1.0, 0.3, 0], [0.3, 1.5, 0.2], [0, 0.2, 2.0]])
    HF, cF = H.mean(0), ci.mean(0)
    N = n // b
    W = np.array([1.0, -1.0, 2.0])
    w = W.copy()
    J, Jb = np.zeros((n, D)), np.zeros(D)
    err = 0.0
    sub = max(1, 256 // N)                                           # sub-steps of the limit equation (Heun)
    h = 1.0 / (N * sub)
    f = lambda t, w, y: -c * P @ (HF @ ((1 - t) * w + y) - cF + lam * w)
    for k in range(K):
        perm = r.permutation(n)
        y, t = np.zeros(D), 0.0
        for j in range(N):
            B = perm[j * b:(j + 1) * b]
            G = H[B] @ W - ci[B]
            d = (G - J[B]).sum(0)
            W = W - c / N * P @ (Jb + lam * W + (1 - j / N) / b * d)
            Jb = Jb + d / n
            J[B] = G
            for _ in range(sub):
                k1 = f(t, w, y)
                w1 = w + h * k1
                k2 = f(t + h, w1, y + h * w)
                y = y + h / 2 * (w + w1)
                w = w + h / 2 * (k1 + k2)
                t += h
            err = max(err, float(np.linalg.norm(W - w)))
    return err


def contraction(a):
    n, b, c, seed = a
    r = np.random.default_rng([seed, n, 4])
    H, ci = rows(n, np.random.default_rng([n, 8]))
    ws = np.linalg.solve(H.mean(0), ci.mean(0))
    N = n // b
    W = ws + r.normal(size=3)
    J, Jb = np.zeros((n, 3)), np.zeros(3)
    out = []
    for k in range(26):
        perm = r.permutation(n)
        for j in range(N):
            B = perm[j * b:(j + 1) * b]
            G = H[B] @ W - ci[B]
            d = (G - J[B]).sum(0)
            W = W - c / N * (Jb + (1 - j / N) / b * d)
            Jb = Jb + d / n
            J[B] = G
        out.append(np.linalg.norm(W - ws))
    return out


if __name__ == "__main__":
    part_Q()
    rms = lambda v: math.sqrt(np.mean(np.square(v)))
    with mp.Pool(len(os.sched_getaffinity(0))) as pool:
        for c in (1.0, 6.0):
            ns = (512, 2048, 8192, 32768)
            e = [rms(pool.map(path, [(n, 8, c, 0.3, 3, s) for s in range(16)], chunksize=1)) for n in ns]
            print(f"(L) c = {c}, b = 8, rms of the largest error over 3 passes: " + ", ".join(f"n={n}: {x:.4f}" for n, x in zip(ns, e))
                  + f"; slope {np.polyfit(np.log(ns), np.log(e), 1)[0]:.3f} (bound -0.5)")
            bs = (1, 4, 16, 64, 256, 1024)
            e = [rms(pool.map(path, [(8192, b, c, 0.3, 3, s) for s in range(16)], chunksize=1)) for b in bs]
            print(f"    n = 8192: " + ", ".join(f"b={b} (N={8192 // b}): {x:.4f}" for b, x in zip(bs, e)))
        for c in (1.0, 4.0, 16.0):
            for n, b in ((1024, 8), (8192, 8), (32768, 8)):
                h = np.linalg.eigvalsh(rows(n, np.random.default_rng([n, 8]))[0].mean(0))
                o = np.array(pool.map(contraction, [(n, b, c, s) for s in range(16)], chunksize=1))
                m = np.sqrt((o ** 2).mean(0))
                k1 = 4
                k2 = int(np.where(m > 1e-11 * m[0])[0].max())
                print(f"(C) c = {c}, n = {n}, N = {n // b}: factor per pass, rms over 16 runs, passes {k1} to {k2}: "
                      f"{(m[k2] / m[k1]) ** (1 / (k2 - k1)):.4f}; limit max |q| = {np.abs(q(c * h)).max():.4f}")
