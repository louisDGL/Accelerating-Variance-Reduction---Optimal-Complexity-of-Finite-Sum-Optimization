"""T7 of the Adam study (note paper/adam/notes/t7_visit_table.tex): the three table estimators on binary datasets of the
benchmark (ridge logistic regression, features divided by their root mean square, lam = 1/n, b = 128), with everything
but the estimator held fixed: step W - lr P m, first moment 0.9 with bias correction, P = (H_* + lam I)^-p FROZEN at the
optimum (a laboratory metric: it needs the solution, it is not a method), table empty at the start, W_0 = 0.
Every figure is a development result.

Estimators: visit (weight u/n, fresh permutation per pass), one (weight 1, fresh permutation), indep (weight 1,
independent batches), cyclic (weight u/n, the SAME permutation at every pass).

(A) Passes to a relative gap of 1e-6 (median over the seeds, crossing interpolated in log between checkpoints an eighth of a
    pass apart; "-" if a seed does not reach within 30 passes) against c = lr n/b, next to the prediction of the limit
    of many blocks (Theorem 6: quadratic model at the optimum, no sampling noise).
(B) Along the trajectory of "visit": exact conditional squared bias and variance (in the norm |g|_P^2) of the visit weight
    and of the weight one computed from the SAME table and iterate, by position in the pass, passes 2 to 4.
(C) The step of the theorem against the steps selected by the registered tuning (evaluator's cells of msi_half_v2, exponent
    1/2, and adam_curv_psi, exponent 1 - psi/2).

Usage (from the repository root, on the cluster): python3 adam/checks/t7_data.py --part abc --data phishing,codrna,ijcnn1
"""
import argparse
import math
import multiprocessing as mp
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench"))
import core  # noqa: E402

b, BETA = 128, 0.9
SELECTED = {  # tuned lr of the evaluator's cells, read on 24 Dec 2026 (tuned -> selected -> lr)
    "msi_half_v2": {"phishing": 0.5187, "codrna": 3.4896, "ijcnn1": 0.3084},
    "adam_curv_psi": {"phishing": 0.0917, "codrna": 0.0459, "ijcnn1": 0.0545}}
PR = {}


def load(ds):
    """Coordinates on the gauge subspace: W = z q^T with q = (1, -1)/sqrt 2, so that the loss is log(1 + exp(-s_i a_i.z)),
    a_i = sqrt(2) x_i, and the ridge is lam/2 |z|^2."""
    p = core.load_problem(ds, need_ref=False)
    A = math.sqrt(2.0) * p._X
    s = np.where(p._y == 0, 1.0, -1.0)
    n, d, lam = p.n, p.d, p.lam
    z = np.zeros(d)
    F = lambda z: float(np.logaddexp(0, -s * (A @ z)).mean() + 0.5 * lam * z @ z)
    for _ in range(100):
        q = 1 / (1 + np.exp(s * (A @ z)))
        g = -(A.T @ (s * q)) / n + lam * z
        H = (A * (q * (1 - q))[:, None]).T @ A / n
        st = np.linalg.solve(H + lam * np.eye(d), g)
        a = 1.0
        while F(z - a * st) > F(z) and a > 1e-10:
            a /= 2
        z = z - a * st
        if np.sqrt(st @ g) < 1e-13:
            break
    q = 1 / (1 + np.exp(s * (A @ z)))
    H = (A * (q * (1 - q))[:, None]).T @ A / n
    h, E = np.linalg.eigh(H)
    r2 = (p._X ** 2).sum(1)
    psi = 1 - r2.mean() ** 2 / (r2 ** 2).mean()
    return dict(name=ds, A=A, s=s, n=n, d=d, lam=lam, zs=z, F=F, Fs=F(z), F0=F(np.zeros(d)), h=np.maximum(h, 0), E=E,
                w=q * (1 - q), psi=psi)


def metric(pr, p):
    return (pr["E"] * (pr["h"] + pr["lam"]) ** -p) @ pr["E"].T


def run(args):
    ds, est, c, p, seed, passes, probe = args
    pr = PR[ds]
    A, s, n, d, lam = pr["A"], pr["s"], pr["n"], pr["d"], pr["lam"]
    P = metric(pr, p)
    lr = c * b / n
    rng = np.random.default_rng([seed, 3])
    z, m = np.zeros(d), np.zeros(d)
    r, Jb = np.zeros(n), np.zeros(d)                                  # J_i = r_i a_i, empty
    scale = pr["F0"] - pr["Fs"]
    N = math.ceil(n / b)
    every = max(1, N // 8)
    pts, t, out = [(0.0, 1.0)], 0, []
    fixed = rng.permutation(n)
    L = np.linalg.cholesky(P)
    for k in range(passes):
        perm = fixed if est == "cyclic" else rng.permutation(n)
        for j in range(N):
            B = rng.choice(n, b, replace=False) if est == "indep" else perm[j * b:(j + 1) * b]
            u = n - j * b
            if probe and 1 <= k <= 3 and j % max(1, N // 24) == 0 and len(B) == b:
                q = -s / (1 + np.exp(s * (A @ z)))
                dv = (q - r)
                U, V = perm[j * b:], perm[:j * b]
                AL = A @ L
                bias = -(dv[V] @ AL[V]) / n
                mU = dv[U] @ AL[U] / u
                sU = float((dv[U] ** 2 * (AL[U] ** 2).sum(1)).mean() - mU @ mU) * (u - b) / max(u - 1, 1) / b
                gr = L.T @ (A.T @ q / n + lam * z)
                b1 = bias + (1 - u / n) * mU
                out.append((j / N, bias @ bias, (u / n) ** 2 * sU, b1 @ b1, sU, gr @ gr))
            q = -s[B] / (1 + np.exp(s[B] * (A[B] @ z)))
            dl = (q - r[B]) @ A[B]
            wt = 1.0 if est in ("one", "indep") else u / n
            g = Jb + lam * z + wt / len(B) * dl
            Jb = Jb + dl / n
            r[B] = q
            m = BETA * m + (1 - BETA) * g
            t += 1
            z = z - lr / (1 - BETA ** t) * (P @ m)
            if t % every == 0 or j == N - 1:
                gap = (pr["F"](z) - pr["Fs"]) / scale
                pts.append((k + min(1.0, (j + 1) * b / n), gap))
                if not np.isfinite(gap) or gap > 1e6:
                    return ds, est, c, seed, np.inf, out
        if pts[-1][1] < 1e-8 and not probe:
            break
    x = np.inf
    for (t0, g0), (t1, g1) in zip(pts, pts[1:]):
        if g1 <= 1e-6:
            x = t0 + (t1 - t0) * (math.log(g0) - math.log(1e-6)) / (math.log(g0) - math.log(max(g1, 1e-300)))
            break
    return ds, est, c, seed, x, out


def limit_passes(pr, p, c, est, m=400):
    """Passes to 1e-6 of the limit equations, direction by direction of the quadratic model at the optimum started at
    z_0 = 0; ridge included (it carries no staleness). Runge-Kutta, m steps per pass."""
    cu = pr["h"] * (pr["h"] + pr["lam"]) ** -p * c                    # curvature of the data term per pass
    cl = pr["lam"] * (pr["h"] + pr["lam"]) ** -p * c
    m = max(m, int(20 * (cu + cl).max()))
    x = pr["E"].T @ (0 - pr["zs"])
    # the stationary point includes the ridge: mean of the data gradients at the optimum is -lam z_*; an empty table
    # is off by that amount, O(lam), neglected here
    H = pr["h"] + pr["lam"]
    g0 = float(H @ x ** 2)
    a = np.zeros_like(x)                                              # mean of the iterate over the previous pass (0: empty)
    st = 1.0 / m
    if est == "indep":
        f = lambda t, w, y: (-(cu + cl) * w, w)
    elif est == "visit":
        f = lambda t, w, y: (-cu * ((1 - t) * w + y) - cl * w, w)
    else:
        f = lambda t, w, y: (-cu * (w + y - t * a) - cl * w, w)
    last = g0
    for k in range(60):
        y = np.zeros_like(x)
        for i in range(m):
            t = i * st
            k1 = f(t, x, y)
            k2 = f(t + st / 2, x + st / 2 * k1[0], y + st / 2 * k1[1])
            k3 = f(t + st / 2, x + st / 2 * k2[0], y + st / 2 * k2[1])
            k4 = f(t + st, x + st * k3[0], y + st * k3[1])
            x = x + st / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            y = y + st / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
            gp = float(H @ x ** 2)
            if gp <= 1e-6 * g0:
                return k + (i + 1) * st
            last = gp
        a = y
    return np.inf


def fmt(x):
    return f"{x:6.2f}" if np.isfinite(x) else "     -"


def part_a(pool, data, seeds, p=1.0):
    cs = (0.5, 1, 2, 4, 8, 16, 32, 64)
    ests = ("visit", "one", "indep", "cyclic")
    jobs = [(ds, e, c, p, s, 30, False) for ds in data for e in ests for c in cs for s in range(seeds)]
    jobs.sort(key=lambda j: -PR[j[0]]["n"])
    res = pool.map(run, jobs, chunksize=1)
    print(f"(A) exponent {p}: passes to 1e-6, median of {seeds} seeds [prediction of the limit of many blocks]")
    for ds in data:
        pr = PR[ds]
        print(f"  {ds}: n = {pr['n']}, d = {pr['d']}, blocks per pass {math.ceil(pr['n'] / b)}, psi = {pr['psi']:.3f}")
        print("      c = lr n/b   " + " ".join(f"{c:>15}" for c in cs) + "    best")
        for e in ests:
            row, bst = [], np.inf
            for c in cs:
                v = [r[4] for r in res if r[:3] == (ds, e, c)]
                md = float(np.median(v)) if np.all(np.isfinite(v)) else np.inf
                bst = min(bst, md)
                lim = limit_passes(pr, p, c, e) if e != "cyclic" else np.nan
                row.append(fmt(md) + " " + (f"[{lim:6.2f}]" if np.isfinite(lim) else "        "))
            print(f"      {e:10s}   " + " ".join(f"{x:>15}" for x in row) + f"   {fmt(bst)}")


def part_b(pool, data, seeds, p=1.0):
    print(f"(B) exponent {p}: squared bias and variance of the two weights from the same table and iterate, passes 2 to 4, "
          "in units of |grad F|_P^2 at the same point")
    for ds in data:
        for c in (2, 8):
            res = pool.map(run, [(ds, "visit", c, p, s, 4, True) for s in range(seeds)], chunksize=1)
            M = np.array([o for r in res for o in r[5]])
            t = M[:, 0]
            R = M[:, 1:5] / M[:, 5:6]
            tot_v, tot_o = R[:, 0] + R[:, 1], R[:, 2] + R[:, 3]
            print(f"  {ds}, c = {c}: medians over {len(M)} points   bias^2 visit {np.median(R[:, 0]):.3g}, one "
                  f"{np.median(R[:, 2]):.3g}; variance visit {np.median(R[:, 1]):.3g}, one {np.median(R[:, 3]):.3g}")
            print("      ratio one/visit of bias^2 + variance, geometric mean over the pass: "
                  f"{math.exp(np.log(tot_o / tot_v).mean()):.2f};  by quarter of the pass: "
                  + " ".join(f"{math.exp(np.log(tot_o / tot_v)[(t >= q / 4) & (t < (q + 1) / 4)].mean()):.2f}"
                             for q in range(4)))


def model_ratio():
    t = np.linspace(0, 1, 400, endpoint=False)
    va, vv = (1 - t) ** 2 * (t ** 2 + t + 1 / 3), t ** 2 + t + 1 / 3
    print("    model, variance part only: ratio one/visit = (n/u)^2; geometric mean over the pass e^2 = "
          f"{math.exp(np.log(vv / va).mean()):.2f}; ratio of the averages {vv.mean() / va.mean():.2f}")


def part_c(data):
    print("(C) step of the theorem (constant metric, beta1 = 0.9) against the selected steps; constants at the optimum, L_B = "
          "largest over the blocks of 20 permutations")
    for ds in data:
        pr = PR[ds]
        N = math.ceil(pr["n"] / b)
        S = N + BETA / (1 - BETA)
        rng = np.random.default_rng(0)
        perms = [rng.permutation(pr["n"]) for _ in range(20)]
        for meth, p in (("msi_half_v2", 0.5), ("adam_curv_psi", 1 - pr["psi"] / 2)):
            h = pr["h"] + pr["lam"]
            R = (pr["E"] * h ** (-p / 2)) @ pr["E"].T
            AR = pr["A"] @ R
            LB = 0.0
            for perm in perms:
                for j in range(pr["n"] // b):
                    B = perm[j * b:(j + 1) * b]
                    LB = max(LB, float(np.linalg.eigvalsh((AR[B] * pr["w"][B, None]).T @ AR[B] / b
                                                         + pr["lam"] * R @ R)[-1]))
            mu, LP = float((h ** (1 - p)).min()), float((h ** (1 - p)).max())
            th, sel = 1 / (2 * LB * S), SELECTED[meth][ds]
            print(f"    {ds:9s} {meth:14s} p = {p:.3f}: mu_P {mu:.3g}, L_P {LP:.3g}, L_B {LB:.3g}; theorem step {th:.3g}, "
                  f"selected {sel:.4g}, ratio {sel / th:.0f}; selected x L_B = {sel * LB:.3g} per update; "
                  f"theorem: {2 * LB / mu * S / N * math.log(1e6):.3g} passes per factor 1e6")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="abc")
    ap.add_argument("--data", default="phishing,codrna,ijcnn1")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--expo", type=float, default=1.0)
    a = ap.parse_args()
    data = a.data.split(",")
    for ds in data:
        PR[ds] = load(ds)
    if "c" in a.part:
        part_c(data)
    with mp.Pool(len(os.sched_getaffinity(0))) as pool:
        if "b" in a.part:
            part_b(pool, data, a.seeds, a.expo)
            model_ratio()
        if "a" in a.part:
            part_a(pool, data, a.seeds, a.expo)
