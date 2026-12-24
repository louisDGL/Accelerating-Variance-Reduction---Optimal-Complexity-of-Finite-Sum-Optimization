"""T7 of the Adam study (note paper/adam/notes/t7_visit_table.tex), open question of Section 8: visit-weighted table, a
fresh permutation per pass, step x / L_B per UPDATE with x fixed while the number N of blocks grows. Least squares,
b = 1 (L_B = largest |a_i|^2), no momentum, P = I, no ridge, optimum 0.

Families of rows: "same" (identical rows, dimension 1), "gauss" (Gaussian rows, dimension 8), "ortho" (N/4 rows of each of
the 4 axes), "single" (dimension N: each axis is seen by one row, L_B / mu = N), "heavy" (Gaussian rows of dimension 8 with
log-normal lengths).
Printed: nats per pass of the root mean square (over 24 runs) of |W|, passes 6 to 30 (negative: divergence), and the same
for SAGA with independent draws (table filled at W_0) at the same step.

Usage (from the repository root, on the cluster): python3 adam/checks/t7_peritem.py      (about a minute on 8 cores)
"""
import math
import multiprocessing as mp
import os

import numpy as np


def rows(fam, N, r):
    if fam == "same":
        return np.ones((N, 1))
    if fam == "ortho":
        return np.eye(4)[np.arange(N) % 4]
    if fam == "single":
        return np.eye(N)
    A = r.normal(size=(N, 8))
    return A * np.exp(r.normal(size=(N, 1))) if fam == "heavy" else A


def one(args):
    fam, N, x, est, seed = args
    r = np.random.default_rng([seed, N, 91])
    A = rows(fam, N, np.random.default_rng([N, 17]))
    g = x / (A ** 2).sum(1).max()
    W = r.normal(size=A.shape[1])
    W /= np.linalg.norm(W)
    s = A @ W                                                       # table of the scalars a_i . W, filled at W_0
    Jb = A.T @ s / N
    logs, sc = [], 0.0
    for k in range(30):
        perm = r.permutation(N) if est == "visit" else r.integers(0, N, N)
        for j, i in enumerate(perm):
            v = A[i] @ W
            d = (v - s[i]) * A[i]
            W = W - g * (Jb + (1 - j / N if est == "visit" else 1.0) * d)
            Jb = Jb + d / N
            s[i] = v
        m = max(np.linalg.norm(W), np.abs(s).max(), 1e-300)          # rescaling: the recursion is linear
        logs.append(sc + math.log(max(np.linalg.norm(W), 1e-300)))
        W, s, sc = W / m, s / m, sc + math.log(m)
        Jb = A.T @ s / N
        if sc > 300:
            logs += [sc] * (30 - len(logs))
            break
    return logs


if __name__ == "__main__":
    xs, Ns, runs = (0.1, 1 / 3, 0.5, 1.0, 1.5), (16, 64, 256, 1024), 24
    fams = ("same", "gauss", "ortho", "single", "heavy")
    jobs = [(f, N, x, e, s) for f in fams for e in ("visit", "saga") for N in Ns for x in xs for s in range(runs)
            if not (f == "single" and N > 256)]
    order = sorted(range(len(jobs)), key=lambda i: -jobs[i][1])
    with mp.Pool(len(os.sched_getaffinity(0))) as pool:
        res = pool.map(one, [jobs[i] for i in order], chunksize=2)
    L = {}
    for i, o in zip(order, res):
        L.setdefault(jobs[i][:4], []).append(o)
    print("nats per pass (root mean square over runs), step x / L_B per update; columns x = " + ", ".join(f"{x:.3g}" for x in xs))
    for f in fams:
        for e in ("visit", "saga"):
            for N in Ns:
                if (f, N, xs[0], e) not in L:
                    continue
                out = []
                for x in xs:
                    o = np.array(L[(f, N, x, e)])
                    lm = lambda k: 0.5 * (np.logaddexp.reduce(2 * o[:, k]) - math.log(len(o)))
                    out.append((lm(5) - lm(29)) / 24)
                print(f"  {f:7s} {e:6s} N = {N:5d}:  " + "  ".join(f"{v:8.3f}" for v in out))
