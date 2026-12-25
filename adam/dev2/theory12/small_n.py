"""Note T10, part (f): batch and step for small n, in the quadratic model of note T9 (a table that keeps the gradient of every row and a
curvature weight wrong by a relative amount `th`), after the first pass.

Rows a_i Gaussian, least squares, n rows, D unknowns, r = D/n. Row i keeps U_i = 1 + th or 1 - th (th = 1: its curvature is kept twice or not
at all; th = 0.3: the tolerance of the engine). Estimator with the visit weight, fresh order at each pass, step lr (H_kept + lam)^-1 mh, first
moment beta1 with its bias correction. Start: table filled at a point at distance 1.
Printed: factor of the gap per pass (geometric mean over passes 3 to 12, median of 5 data sets); `mean`: the factor without noise, the larger root
of z^2 - (1 + b1 - lr(1 - b1)) z + b1 to the power 2n/b; `law`: artanh(sqrt(a))/sqrt(a) - 1 with a = lr N r th^2/(2 - lr) (long steps, note T9) and
c rN/12 + sqrt((c rN/12)^2 + rN/(8 c^2)), c = lr n/b, rN = th^2 r (many updates per pass). The engine takes lr = min(1/2, 5 b/n).
Usage: python3 small_n.py        (under two minutes on one core)
"""
import numpy as np


def run(n, D, b, lr, th, beta1, seed, passes=12, exact_metric=False):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, D))
    y = A @ rng.standard_normal(D) + rng.standard_normal(n)
    lam = 1.0 / n
    H = A.T @ A / n + lam * np.eye(D)
    ws = np.linalg.solve(H, A.T @ y / n)
    U = 1.0 + th * np.where(rng.random(n) < 0.5, 1.0, -1.0)
    Hk = (A * U[:, None]).T @ A / n + lam * np.eye(D)
    Minv = np.linalg.inv(H if exact_metric else Hk)
    W = ws + rng.standard_normal(D) / np.sqrt(D)
    z_tab = A @ W
    r_tab = z_tab - y
    J = A.T @ (r_tab - U * z_tab) / n                                  # table: J + (Hk - lam) W predicts the gradient of the data term
    m, t, gaps = np.zeros(D), 0, []
    gap = lambda w: 0.5 * (w - ws) @ H @ (w - ws)
    for k in range(passes):
        order = rng.permutation(n)
        for s in range(0, n, b):
            B = order[s:s + b]
            u = n - s
            z = A[B] @ W
            r = z - y[B]
            e = r - r_tab[B] - U[B] * (z - z_tab[B])
            corr = A[B].T @ e
            g = J + Hk @ W + (u / (n * len(B))) * corr                 # Hk contains the ridge
            J += corr / n
            r_tab[B], z_tab[B] = r, z
            t += 1
            m = beta1 * m + (1 - beta1) * g
            W = W - lr * (Minv @ (m / (1 - beta1 ** t)))
            if not np.isfinite(W).all() or gap(W) > 1e12:
                return np.inf
        gaps.append(gap(W))
    return float(np.exp(np.mean(np.diff(np.log(gaps[2:])))))


def law(n, D, b, lr, th):
    N, rN = n / b, th * th * D / n
    a = lr * N * rN / (2 - lr)
    c = lr * N
    long = np.arctanh(np.sqrt(a)) / np.sqrt(a) - 1 if a < 1 else np.inf
    mid = c * rN / 12 + np.sqrt((c * rN / 12) ** 2 + rN / (8 * c * c))
    return long, mid


if __name__ == "__main__":
    n = 1000
    for D in (20, 200):
        for th in (0.3, 1.0):
            print("n = %d, D = %d, relative error of the kept curvature %.1f (rN = %.4f; best c of the law for many updates: %.1f)" % (n, D, th, th * th * D / n, (6 / (th * th * D / n)) ** 0.25))
            print("     b   updates/pass     lr      c    mean(b1=0.3)    law: long   mid     measured: b1=0   b1=0.3   b1=0.3, exact metric")
            for b, lr in ((16, None), (32, None), (64, None), (128, None), (250, None), (500, None), (128, 0.25), (250, 0.25), (64, 0.16), (32, 0.32)):
                eng = lr is None
                lr = min(0.5, 5.0 * b / n) if eng else lr
                root = np.abs(np.roots([1.0, -(1 + 0.3 - lr * (1 - 0.3)), 0.3])).max()
                lg, md = law(n, D, b, lr, th)
                f0 = np.median([run(n, D, b, lr, th, 0.0, s) for s in range(5)])
                f3 = np.median([run(n, D, b, lr, th, 0.3, s) for s in range(5)])
                fx = np.median([run(n, D, b, lr, th, 0.3, s, exact_metric=True) for s in range(5)])
                print("  %4d   %8.1f     %5.3f  %5.2f    %9.1e      %8.3g  %8.3g     %9.2e  %9.2e  %9.2e   %s" % (b, n / b, lr, lr * n / b, root ** (2 * n / b), lg, md, f0, f3, fx, "engine's step" if eng else "other step"), flush=True)
