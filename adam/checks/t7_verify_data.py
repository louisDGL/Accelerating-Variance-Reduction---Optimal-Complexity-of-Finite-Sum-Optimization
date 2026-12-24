"""Independent check (agent vf_estimator) of Tables 1 and 2 of paper/adam/notes/t7_visit_table.tex on codrna and ijcnn1: the
estimators in the full two-class softmax coordinates W (d x 2), residual table n x 2, no gauge reduction, own Newton solver,
own code. Step W <- W - lr P m, first moment 0.9 with bias correction, P = (H_* + lam I)^-p on the 2d x 2d space, frozen at the
optimum. c = lr n / b, b = 128, seeds 100 to 102 (none of the seeds of the note). Development data.

Printed: nats per pass of |W - W_*|_H between squared relative distances 1e-8 and 1e-21 at the ends of the passes, passes to a
relative gap of 1e-6 (checked at the ends of quarter passes, log-interpolated), and the limits -log|q(c h)| of the note.

Usage: python3 adam/checks/t7_verify_data.py      (a few minutes on 8 cores)
"""
import math
import multiprocessing as mp
import os
import sys

import numpy as np
from scipy.special import dawsn

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench"))
import core  # noqa: E402

b = 128
PR = {}


def soft(M):
    M = M - M.max(1, keepdims=True)
    E = np.exp(M)
    return E / E.sum(1, keepdims=True)


def load(ds):
    p = core.load_problem(ds, need_ref=False)
    X, y, n, d, lam = p._X, p._y.astype(int), p.n, p.d, p.lam
    Y = np.eye(2)[y]

    def F(W):
        M = X @ W
        m = M.max(1)
        return float((m + np.log(np.exp(M - m[:, None]).sum(1)) - M[np.arange(n), y]).mean() + lam / 2 * (W * W).sum())

    def hess(W):
        p_ = soft(X @ W)
        H = np.zeros((2 * d, 2 * d))
        for a in range(2):
            for c in range(2):
                w = p_[:, a] * ((a == c) - p_[:, c])
                H[a * d:(a + 1) * d, c * d:(c + 1) * d] = (X * w[:, None]).T @ X / n
        return H

    W = np.zeros((d, 2))
    for _ in range(60):
        g = X.T @ (soft(X @ W) - Y) / n + lam * W
        st = np.linalg.solve(hess(W) + lam * np.eye(2 * d), g.T.ravel()).reshape(2, d).T
        a = 1.0
        while F(W - a * st) > F(W) and a > 1e-9:
            a /= 2
        W = W - a * st
        if (st * g).sum() < 1e-28:
            break
    h, E = np.linalg.eigh(hess(W))
    return dict(X=X, Y=Y, n=n, d=d, lam=lam, F=F, W=W, h=np.maximum(h, 0), E=E, F0=F(np.zeros((d, 2))), Fs=F(W))


def run(a):
    ds, est, p, c, seed = a
    q = PR[ds]
    X, Y, n, d, lam, Ws = q["X"], q["Y"], q["n"], q["d"], q["lam"], q["W"]
    vec = lambda M: M.T.ravel()
    P = (q["E"] * (q["h"] + lam) ** -p) @ q["E"].T
    HH = (q["E"] * (q["h"] + lam)) @ q["E"].T
    dist = lambda W: float(vec(W - Ws) @ HH @ vec(W - Ws))
    r = np.random.default_rng(seed)
    W, m, R, Gb = np.zeros((d, 2)), np.zeros((d, 2)), np.zeros((n, 2)), np.zeros((d, 2))
    N, t, d0 = math.ceil(n / b), 0, dist(np.zeros((d, 2)))
    lr, ends, gaps = c * b / n, [], [(0.0, 1.0)]
    for k in range(40):
        pi = r.permutation(n)
        for j in range(N):
            B = pi[j * b:(j + 1) * b]
            u = n - j * b
            new = soft(X[B] @ W) - Y[B]
            D = X[B].T @ (new - R[B])
            g = Gb + lam * W + (u / n if est == "visit" else 1.0) / len(B) * D
            Gb = Gb + D / n
            R[B] = new
            m = 0.9 * m + 0.1 * g
            t += 1
            W = W - lr / (1 - 0.9 ** t) * (P @ vec(m)).reshape(2, d).T
            if gaps[-1][1] > 1e-7 and (j + 1) % (N // 4) == 0:
                gaps.append((k + (j + 1) * b / n, max((q["F"](W) - q["Fs"]) / (q["F0"] - q["Fs"]), 1e-300)))
        ends.append((k + 1, dist(W) / d0))
        if not ends[-1][1] < 1e6 or ends[-1][1] < 1e-21:
            break
    x = np.inf
    for (t0, g0), (t1, g1) in zip(gaps, gaps[1:]):
        if g1 <= 1e-6:
            x = t0 + (t1 - t0) * math.log(g0 / 1e-6) / math.log(g0 / g1)
            break
    s = np.array([e for e in ends if 1e-21 < e[1] < 1e-8])
    return ds, est, p, c, (-0.5 * np.polyfit(s[:, 0], np.log(s[:, 1]), 1)[0] if len(s) > 1 else np.nan), x


if __name__ == "__main__":
    for ds in ("codrna", "ijcnn1"):
        PR[ds] = load(ds)
    cs = {1.0: (1, 2, 4, 8, 16), 0.5: (64, 256, 1024)}
    jobs = [(ds, e, p, c, s) for ds in PR for e in ("visit", "one") for p in cs for c in cs[p] for s in (100, 101, 102)]
    with mp.Pool(len(os.sched_getaffinity(0))) as pool:
        res = pool.map(run, jobs, chunksize=1)
    qf = lambda c: np.abs(1 - 2 * np.sqrt(c / 2) * dawsn(np.sqrt(c / 2)))
    for ds in PR:
        h = PR[ds]["h"]
        h = h[h > 1e-9 * h.max()]                                    # without the gauge directions
        for p in cs:
            for e in ("visit", "one"):
                line = []
                for c in cs[p]:
                    v = [r for r in res if r[:4] == (ds, e, p, c)]
                    lim = -math.log(qf(c * h * (h + PR[ds]["lam"]) ** -p).max()) if e == "visit" else float("nan")
                    line.append(f"c={c}: {np.median([x[4] for x in v]):.3f} [{lim:.3f}] {np.median([x[5] for x in v]):.2f}")
                print(f"{ds:7s} exponent {p} {e:6s}  rate [limit, ridge left out] passes:  " + "   ".join(line))
