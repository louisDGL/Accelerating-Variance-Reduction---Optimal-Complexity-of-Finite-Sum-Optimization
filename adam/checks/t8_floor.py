#!/usr/bin/env python3
"""Note T8 (paper/adam/notes/t8_curvature_moment.tex), Section 2: Adam with the squared gradient and exact or table
gradients, eps = 0, constant learning rate eta: the floor. Parts (all run by default):
  A  the lower bound limsup |w_t - w*| >= (1-b1)/(2(1+b1)) (mu/L) eta of Theorem 1 on random strongly convex quadratics
     in dimension 1 to 6 (rotated axes), for 24 pairs (b1, b2): smallest ratio measured / bound over the instances of
     the pair, largest distance over the second half of the run; the quiet phases of (0.9, 0.999); and the 2-cycle of
     Bock and Weiss (d = 1): ratio 1.
  B  dimension 1: the exceptional starts. For fixed (w_1, v_0) the unique m_0 of Theorem 1 (b) is found by bisection in
     500-digit arithmetic; printed: log10 |w_t| along this orbit and w_{t+1}/w_t over -b1 s_t/((1-b1) h eta)
     (the leading term); random starts and usual starts (m_0 = v_0 = 0): smallest ratio to the bound.
  C  eps > 0: relative distance after 200000 steps at eps = f * eps_c, eps_c = eta L (1-b1)/(2(1+b1)), f = 1.1 and 0.9, from a
     start at distance 1e-3 eta.
  D  the table version (Theorem 2): least squares, SAGA estimator, independent uniform batches: smallest ratio measured
     / bound over 24 chains per setting.
Usage: python3 adam/checks/t8_floor.py [A] [B] [C] [D]
"""
import numpy as np
from mpmath import mp, mpf, sqrt as msqrt, log10 as mlog10


def adam_quadratic(H, w, b1, b2, eta, T, eps=0.0, m=None, v=None, bias=False):
    """w: (chains, N), minimizer 0; H: (N, N) or one matrix per chain. Largest |w_t| over the second half, per chain."""
    m = np.zeros_like(w) if m is None else m
    v = np.zeros_like(w) if v is None else v
    big = np.zeros(len(w))
    for t in range(T):
        g = np.einsum("cij,cj->ci", H, w) if H.ndim == 3 else w @ H
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        den = np.sqrt(v) + eps
        st = np.where(den > 0, m / np.where(den > 0, den, 1), 0.0)
        if bias:
            st = st * np.sqrt(1 - b2 ** (t + 1)) / (1 - b1 ** (t + 1))
        w = w - eta * st
        if t >= T // 2:
            big = np.maximum(big, np.sqrt((w * w).sum(1)))
    return big


def part_a():
    rng = np.random.default_rng(1)
    print("A. smallest ratio (largest distance over the second half)/(bound), 240 random quadratics per pair (dimension 1 to 6,")
    print("   kappa up to 100, bias corrections on one half), eta = 0.01; steps: 6000, and 80000 for b2 = 0.999")
    I, N = 240, 6
    H = np.zeros((I, N, N))
    w0 = np.zeros((I, N))
    ratio = np.zeros(I)
    for k in range(I):
        nn = 1 + k % 6
        O = np.linalg.qr(rng.normal(size=(nn, nn)))[0]
        ev = np.exp(rng.uniform(0, np.log(100), nn))
        H[k, :nn, :nn] = (O * ev) @ O.T
        w0[k, :nn] = 0.05 * rng.normal(size=nn)
        ratio[k] = ev.min() / ev.max()
    allmin = np.inf
    for b1 in (0.0, 0.5, 0.9, 0.95):
        row = []
        for b2 in (0.0, 0.5, 0.81, 0.9, 0.99, 0.999):
            T = 80000 if b2 == 0.999 else 6000
            r, under = np.inf, 0
            for half in (0, 1):
                sel = np.arange(half * I // 2, (half + 1) * I // 2)
                if b2 == 0.999:
                    sel = sel[::4]
                big = adam_quadratic(H[sel], w0[sel].copy(), b1, b2, 0.01, T, bias=bool(half) and b2 > 0)
                q = big / ((1 - b1) / (2 * (1 + b1)) * ratio[sel] * 0.01)
                r = min(r, float(q[big >= 1e-290].min()) if (big >= 1e-290).any() else np.inf)
                under += int((big < 1e-290).sum())
            row.append(f"b2={b2}: {r:.4g}" + (f" ({under} underflows left out)" if under else ""))
            allmin = min(allmin, r)
        print(f"   b1={b1}: " + ", ".join(row), flush=True)
    print(f"   smallest ratio of all: {allmin:.6f}")
    # the underflows (double precision reaches exactly 0 during a quiet phase): the same recursion with 30 digits and an
    # unbounded exponent range
    mp.dps = 30
    for b1s, hs in (("0", "1"), ("0", "7"), ("0.5", "1"), ("0.5", "7")):
        b1, b2, h, eta = mpf(b1s), mpf("0.999"), mpf(hs), mpf("0.01")
        w, m, v, a = mpf("0.05"), mpf(0), mpf(0), eta * (1 - b1) / (2 * (1 + b1))
        small, last, T = mpf(1), mpf(0), 60000
        for t in range(T):
            g = h * w
            m = b1 * m + (1 - b1) * g
            v = b2 * v + (1 - b2) * g * g
            w -= eta * m / msqrt(v)
            small = min(small, abs(w))
            if t >= T // 2:
                last = max(last, abs(w))
        print(f"   30 digits, b1={b1s}, b2=0.999, h={hs}: smallest |w_t| 1e{float(mlog10(small)):.0f}, largest over the second half / bound = {float(last / a):.3f}", flush=True)
    # quiet phases for b2 = 0.999
    w, m, v, eta, b1, b2 = 0.05, 0.0, 0.0, 0.01, 0.9, 0.999
    a = eta * (1 - b1) / (2 * (1 + b1))
    ab = []
    for t in range(60000):
        m = b1 * m + (1 - b1) * w
        v = b2 * v + (1 - b2) * w * w
        w -= eta * m / np.sqrt(v)
        ab.append(abs(w))
    ab = np.array(ab)
    up = np.flatnonzero((ab[1:] >= a) & (ab[:-1] < a))
    quiet = np.diff(up)
    print(f"   d = 1, h = 1, (0.9, 0.999): over 60000 steps |w_t| is above the bound at a share {float((ab >= a).mean()):.4f} of the steps; smallest "
          f"|w_t| {ab.min():.1e}, largest after step 20000 {ab[20000:].max() / eta:.2f} eta; longest time below the bound {int(quiet.max())} steps")
    # 2-cycle, d = 1: w = +-a, a = eta (1-b1)/(2(1+b1))
    for b1, b2, c in ((0.9, 0.999, 1.0), (0.5, 0.9, 3.0)):
        a = eta * (1 - b1) / (2 * (1 + b1))
        w, v = a, (c * a) ** 2
        m = -(1 - b1) / (1 + b1) * c * a                       # m_{t-1} of the cycle
        ws = []
        for t in range(4):
            g = c * w
            m = b1 * m + (1 - b1) * g
            v = b2 * v + (1 - b2) * g * g
            w = w - eta * m / np.sqrt(v)
            ws.append(w)
        print(f"   2-cycle, b1={b1} b2={b2} c={c}: |w|/bound over 4 steps " + " ".join(f"{abs(x) / a:.12f}" for x in ws))


def orbit(m0, w0, v0, h, b1, b2, eta, T):
    w, m, v, ws, ss = w0, m0, v0, [w0], []
    for _ in range(T):
        g = h * w
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        s = msqrt(v)
        w = w - eta * m / s
        ws.append(w)
        ss.append(s)
    return ws, ss


def part_b():
    mp.dps = 500
    for b1s, b2s in (("0.9", "0.999"), ("0.9", "0.99"), ("0.5", "0.9"), ("0.9", "0.5")):
        b1, b2, h, eta = mpf(b1s), mpf(b2s), mpf(1), mpf("0.01")
        w0, v0 = mpf("1e-7"), mpf("1e-12")                      # sqrt(v0) = 1e-6: far below the scale h eta of Theorem 1
        # the exit side is monotone in m0: bisection on the sign of the first |w| > 10 |w0|
        T = 40

        def side(m0):
            ws, _ = orbit(m0, w0, v0, h, b1, b2, eta, T)
            for t, x in enumerate(ws):
                if abs(x) > 4 * abs(w0):
                    return (1 if x > 0 else -1) * (-1) ** t, t
            return 0, T
        lo, hi = mpf(-1), mpf(1)
        sl, sh = side(lo)[0], side(hi)[0]
        for _ in range(1600):
            mid = (lo + hi) / 2
            s, _t = side(mid)
            if s == 0:
                break
            if s == sl:
                lo = mid
            else:
                hi = mid
        m0 = (lo + hi) / 2
        ws, ss = orbit(m0, w0, v0, h, b1, b2, eta, T)
        lg = [float(mlog10(abs(x))) if x != 0 else -999 for x in ws]
        k = int(np.argmin(lg))
        rat = [float(ws[t + 1] / ws[t] / (-b1 * ss[t] / ((1 - b1) * h * eta))) for t in range(1, max(2, min(k - 1, 8)))]
        print(f"B. b1={b1s} b2={b2s}: end signs {sl} {sh}, m0 = {float(m0):.12g}; log10|w_t|: " + " ".join(f"{x:.1f}" for x in lg[:min(k, 14) + 1])
              + " | ratio to the leading term: " + " ".join(f"{x:.4f}" for x in rat))
    rng = np.random.default_rng(2)
    for b1, b2, T, C in ((0.9, 0.999, 60000, 4000), (0.9, 0.99, 4000, 20000), (0.5, 0.9, 4000, 20000)):
        H = np.eye(1)
        eta = 0.01
        bound = eta * (1 - b1) / (2 * (1 + b1))
        w = 0.05 * rng.normal(size=(C, 1))
        a = adam_quadratic(H, w, b1, b2, eta, T)
        c = adam_quadratic(H, w, b1, b2, eta, T, m=0.05 * rng.normal(size=(C, 1)), v=(0.05 * rng.normal(size=(C, 1))) ** 2)
        print(f"   b1={b1} b2={b2}, {T} steps: {C} usual starts, smallest ratio to the bound {float(a.min() / bound):.4f}, median {float(np.median(a) / bound):.3g}; "
              f"{C} random (w, m, v): {float(c.min() / bound):.4f}, median {float(np.median(c) / bound):.3g}")


def part_c():
    rng = np.random.default_rng(3)
    print("C. eps > 0, quadratic with eigenvalues 1, 3, 10 (rotated), eta = 0.01, start at distance 1e-3 eta")
    O = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    H = (O * np.array([1.0, 3.0, 10.0])) @ O.T
    w0 = rng.normal(size=(1, 3))
    w0 *= 1e-5 / np.sqrt((w0 * w0).sum())
    for b1, b2 in ((0.9, 0.999), (0.5, 0.9), (0.0, 0.99)):
        ec = 0.01 * 10.0 * (1 - b1) / (2 * (1 + b1))
        r = []
        for f in (1.1, 1.02, 0.98, 0.9):
            big = adam_quadratic(H, w0.copy(), b1, b2, 0.01, 200000, eps=f * ec)
            r.append(f"{f}: {float(big[0]) / 0.01:.2e}")
        print(f"   b1={b1} b2={b2} eps_c={ec:.4g}; eps/eps_c: largest distance/eta over the second half: " + ", ".join(r))


def part_d():
    rng = np.random.default_rng(4)
    print("D. table (SAGA estimator, independent batches), least squares n = 40, d = 5, lam = 1/n, eta = 0.01, 24 chains")
    n, d = 40, 5
    X = rng.normal(size=(n, d)) * np.array([3, 2, 1, 1, 0.5])
    y = X @ rng.normal(size=d) + rng.normal(size=n)
    lam = 1.0 / n
    H = X.T @ X / n + lam * np.eye(d)
    ws = np.linalg.solve(H, X.T @ y / n)
    mu = np.linalg.eigvalsh(H)[0]
    Li = (X * X).sum(1)
    Cw = lam + Li.mean() + 2 * Li.max()
    for b1, b2, b in ((0.9, 0.99, 1), (0.9, 0.999, 4), (0.5, 0.9, 4), (0.0, 0.99, 8)):
        C = 24
        w = np.zeros((C, d))
        R = np.tile(-y, (C, 1))
        m, v, big = np.zeros((C, d)), np.zeros((C, d)), np.zeros(C)
        T = 40000
        for t in range(T):
            idx = np.argsort(rng.random((C, n)), axis=1)[:, :b]
            Xb = X[idx]
            new = np.einsum("cbd,cd->cb", Xb, w) - y[idx]
            old = np.take_along_axis(R, idx, 1)
            g = R @ X / n + lam * w + np.einsum("cb,cbd->cd", new - old, Xb) / b
            np.put_along_axis(R, idx, new, 1)
            m = b1 * m + (1 - b1) * g
            v = b2 * v + (1 - b2) * g * g
            w = w - 0.01 * m / np.sqrt(v)
            if t >= T // 2:
                big = np.maximum(big, np.sqrt(((w - ws) ** 2).sum(1)))
        bound = (1 - b1) * mu / (2 * (1 + b1) * Cw) * 0.01
        print(f"   b1={b1} b2={b2} b={b}: largest distance/eta over the second half, median {np.median(big) / 0.01:.3g}, smallest {big.min() / 0.01:.3g}; "
              f"bound/eta {bound / 0.01:.3g}; smallest ratio {big.min() / bound:.3g}")


if __name__ == "__main__":
    import os
    import sys
    parts = {"A": part_a, "B": part_b, "C": part_c, "D": part_d}
    want = sys.argv[1:] or list(parts)
    pids = []
    for k in want:                                             # one process per part
        pid = os.fork()
        if pid == 0:
            parts[k]()
            sys.stdout.flush()
            os._exit(0)
        pids.append(pid)
    for p in pids:
        os.waitpid(p, 0)
