"""Independent check (agent vf_estimator) of the worst-case theorem of paper/adam/notes/t7_visit_table.tex, written from the
statements and not from t7_linear.py. Quadratics in the plane, exact constants, blocks of b rows with a SHORT last block.

(K) The delay kernel, exact delays of blocks of unequal size: row sums and weighted column sums against S-1 and e(S-1).
(T) F(W_T) - F_* <= (1 - gamma mu)^T C_0 along adversarial runs: at every update the adversary picks, among all the
    unvisited full blocks, all the metrics of a family and an optional refresh of one row, what makes a random mixture of
    F(W+) and |W+| largest; the step is s times the step of the theorem. Largest D_T / bound(T) over T >= 1, by s.
    "one": weight one at half the step (Remark on the weight one), constant metric, no refresh.
(L) The corollary on the starting level set: logistic loss in dimension one, constants of the level set {F <= F_* + C_0} only.
(S) Identical rows in the same order at every pass: critical step per pass by simulation, N = 128 to 2048.

Usage: python3 adam/checks/t7_verify_linear.py [--part KTLS]      (under a minute each on 8 cores)
"""
import argparse
import math
import multiprocessing as mp
import os

import numpy as np

np.seterr(all="ignore")                                           # runs beyond the step of the theorem overflow
E = math.e


def kernel(N, phi, beta, y, one=False):
    """Blocks of sizes 1,...,1,phi (last one short). Coefficients w_{t,r} = exact bounds of the proof, sizes included."""
    sz = np.ones(N)
    sz[-1] = phi
    n = sz.sum()
    cum = np.concatenate([[0], np.cumsum(sz)])
    T = 5 * N + int(80 / (1 - beta))
    K = np.zeros((T, T))
    w = np.zeros((T, T))
    for t in range(T):
        k, j = divmod(t, N)
        for r in range(max(0, (k - 1) * N), t):
            j2 = r - k * N
            later = n - cum[j + 1]                                  # rows of the later blocks
            minus = later if j2 < 0 else later + cum[j2 + 1]        # last written at or before r, outside the block
            u = n - cum[j]
            plus = (sz[j] * ((n / sz[j] if one else u / sz[j]) - 1))
            w[t, r] = max(minus, plus) / n
    acc = np.zeros(T)
    for t in range(T):
        acc = beta * acc + (1 - beta) * w[t]
        K[t] = acc + np.where(np.arange(T) < t, beta ** np.maximum(t - np.arange(T), 0.0), 0.0)
    rho = 1 - y
    cols = [float((K[r + 1:, r] * rho ** -np.arange(1, T - r)).sum()) for r in range(N, 3 * N)]
    return K.sum(1).max(), max(cols)


def part_K():
    wr = wc = wo = 0.0
    for N in (2, 3, 5, 12, 40):
        for phi in (1.0, 0.7, 0.3, 0.02):
            for beta in (0.0, 0.5, 0.9, 0.97):
                S = N + beta / (1 - beta)
                r, c = kernel(N, phi, beta, 1 / (2 * S))
                wr, wc = max(wr, r / (S - 1)), max(wc, c / (S - 1))
                r1, c1 = kernel(N, 1.0, beta, 1 / (4 * S), one=True)
                wo = max(wo, r1 / (2 * (S - 1)), c1 / (2 * E * (S - 1)))
    print(f"(K) largest row sum / (S-1) = {wr:.6f} (<= 1), weighted column sum / (S-1) = {wc:.4f} (<= {E:.4f}); "
          f"weight one, both against twice the bounds: {wo:.4f} (<= 1)")


def one_T(a):
    seed, s, one = a
    r = np.random.default_rng([seed, 5])
    N, b = int(r.integers(1, 6)), int(r.integers(1, 4))
    last = int(r.integers(1, b + 1)) if N > 1 else b
    n = (N - 1) * b + last
    beta = float(r.choice([0.0, 0.5, 0.9, 0.97]))
    D = 2
    if r.random() < 0.5:                                            # rank-one rows, unequal lengths
        A = r.normal(size=(n, D)) * np.exp(0.8 * r.normal(size=(n, 1)))
        H = A[:, :, None] * A[:, None, :]
    else:                                                           # general positive semi-definite rows
        M = r.normal(size=(n, D, D))
        H = M @ M.transpose(0, 2, 1) * np.exp(0.8 * r.normal(size=(n, 1, 1)))
    lam = 10.0 ** r.uniform(-3, 0)
    ci = r.normal(size=(n, D)) * r.choice([0.0, 1.0, 5.0])
    HF = H.mean(0) + lam * np.eye(D)
    Ws = np.linalg.solve(HF, ci.mean(0))
    base = np.linalg.inv(HF) if r.random() < 0.6 else np.eye(D)
    C = np.linalg.cholesky(base)
    moving = (not one) and r.random() < 0.6
    fam = [base]
    if moving:
        for _ in range(4):
            Q = np.linalg.qr(r.normal(size=(D, D)))[0]
            fam.append(C @ Q @ np.diag(np.exp(r.uniform(-0.8, 0.8, D))) @ Q.T @ C.T)
    chi = 2 if moving else 1
    order = r.permutation(n)
    blocks = [order[j * b:(j + 1) * b] for j in range(N)]           # the partition is fixed, the order adversarial
    mu, LB = np.inf, 0.0
    for P in fam:
        R = np.linalg.cholesky(P)
        mu = min(mu, np.linalg.eigvalsh(R.T @ HF @ R)[0])
        for B in blocks:
            LB = max(LB, np.linalg.eigvalsh(R.T @ (H[B].mean(0) + lam * np.eye(D)) @ R)[-1])
    S = N + beta / (1 - beta)
    Lx = 2 * LB if one else LB
    gam = s / (2 * chi * Lx * S)
    W = Ws + r.normal(size=D) * r.choice([0.1, 1, 10])
    W0 = W.copy()
    J, m = np.zeros((n, D)), np.zeros(D)
    G0 = np.einsum("nij,j->ni", H, W0) - ci
    F = lambda W: 0.5 * (W - Ws) @ HF @ (W - Ws)
    star2 = lambda v: max(v @ P @ v for P in fam)
    empty = np.ones(n, bool)
    refresh = (not one) and r.random() < 0.5
    greedy = r.random()
    D0, xi2 = F(W), 0.0
    Dt = [D0]
    for k in range(40):
        left = list(range(N))
        done = 0
        for j in range(N):
            u = n - done
            if refresh:
                i = int(r.integers(n))
                J[i] = H[i] @ W - ci[i]
                empty[i] = False
            Jb = J.mean(0)
            full = [q for q in left if len(blocks[q]) == b] if (N > 1 and j < N - 1) else left
            if N > 1 and j < N - 1 and last < b:
                full = [q for q in full if q != N - 1]
            best = None
            for q in full:
                B = blocks[q]
                G = H[B] @ W - ci[B]
                g = Jb + lam * W + (1.0 if one else u / n) * (G - J[B]).mean(0)
                mm = beta * m + (1 - beta) * g
                for P in fam:
                    Wn = W - gam * P @ mm
                    v = F(Wn) if r.random() < greedy else r.random() * F(Wn)
                    if best is None or v > best[0]:
                        best = (v, q, G, mm, Wn)
            _, q, G, m, W = best
            B = blocks[q]
            if k == 0:
                e = np.zeros(n)
                e[np.concatenate([blocks[p] for p in left])] = -1.0
                rest = np.zeros(n)
                rest[B] = (n if one else u) / len(B)
                xi2 += star2(((e + rest) * empty) @ G0 / n)
            J[B] = G
            empty[B] = False
            left.remove(q)
            done += len(B)
            Dt.append(F(W))
    C0 = D0 + 2 / ((4 - E) * chi * Lx) * beta / ((1 - beta) * S) * star2(G0.mean(0) + lam * W0) \
        + E / ((4 - E) * chi * Lx) * xi2 / N
    Dt = np.array(Dt)
    bd = max(1 - gam * mu, 1e-300) ** np.arange(len(Dt)) * C0
    ok = (Dt > 1e-13 * D0)
    ok[0] = False
    x = float((Dt / bd)[ok].max()) if ok.any() else 0.0
    return s, one, moving, x, bool(not Dt[-1] < D0)


def part_T(pool):
    jobs = [(i, s, o) for o in (False, True) for s in (1, 2, 4, 8, 16, 32) for i in range(1500 if s == 1 else 500)]
    res = pool.map(one_T, jobs, chunksize=20)
    print("(T) s = 1: largest D_T / bound(T), T >= 1; s > 1: share of runs with F(W) - F_* above its start after 40 passes; "
          "step = s x the step of the theorem")
    for o in (False, True):
        for mv in ((False, True) if not o else (False,)):
            line = []
            for s in (1, 2, 4, 8, 16, 32):
                v = np.array([x[3] for x in res if x[:3] == (s, o, mv)])
                dv = np.mean([x[4] for x in res if x[:3] == (s, o, mv)])
                line.append(f"s={s}: {v.max():.6f} of {len(v)}" if s == 1 else f"s={s}: {dv:.3f}")
            print(f"    {'one  ' if o else 'visit'} {'moving  ' if mv else 'constant'}  " + "  ".join(line))


def one_L(seed):
    r = np.random.default_rng([seed, 9])
    N = int(r.integers(2, 7))
    x = r.normal(size=N) * np.exp(r.normal(size=N))
    y = np.sign(r.normal(size=N))
    lam = 10.0 ** r.uniform(-3, -1)
    sg = lambda v: 1 / (1 + np.exp(-np.clip(v, -700, 700)))
    F = lambda w: np.logaddexp(0, -y * x * w).mean() + lam * w * w / 2
    dF = lambda w: (-y * x * sg(-y * x * w)).mean() + lam * w
    lo, hi = -1e4, 1e4
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if dF(mid) > 0 else (mid, hi)
    ws = (lo + hi) / 2
    w0 = ws + r.normal() * 4
    beta = float(r.choice([0.0, 0.9]))
    G0 = -y * x * sg(-y * x * w0)
    order = r.permutation(N)
    # C_0 depends on L_B through 1/L_B, and L_B on the level set of C_0: iterate from the largest C_0 (smallest L_B)
    S = N + beta / (1 - beta)
    xi = [(N - j) / N * (G0[order[j]] - G0[order[j:]].mean()) for j in range(N)]
    hess = lambda w: (x ** 2) * sg(x * w) * sg(-x * w)
    a0 = F(w0) - F(ws)
    aa = 2 / (4 - E) * beta / ((1 - beta) * S) * dF(w0) ** 2 + E / (4 - E) * np.mean(np.square(xi))
    LB = max((hess(w0) + lam).max(), (hess(ws) + lam).max())
    for _ in range(3):                                              # LB only grows, C0 only shrinks: the set stays valid
        C0 = a0 + aa / LB
        ends = []
        for sgn in (-1, 1):
            t = 1.0
            while F(ws + sgn * t) - F(ws) < C0:
                t *= 1.3
            ends.append(ws + sgn * t)
        gr = np.linspace(ends[0], ends[1], 4001)
        HH = np.array([hess(w) for w in gr]) + lam
        LB = max(LB, HH.max())
    mu = HH.mean(1).min()
    gam = 1 / (2 * LB * S)
    w, m, J = w0, 0.0, np.zeros(N)
    mx = 0.0
    for t in range(60 * N):
        j = t % N
        i = order[j]
        G = -y[i] * x[i] * sg(-y[i] * x[i] * w)
        g = J.mean() + lam * w + (N - j) / N * (G - J[i])
        J[i] = G
        m = beta * m + (1 - beta) * g
        w -= gam * m
        d = F(w) - F(ws)
        if d > 1e-13:
            mx = max(mx, d / ((1 - gam * mu) ** (t + 1) * C0))
    return mx


def growth(a):
    """log growth per pass of |W| for identical rows, repeated order, step per pass theta"""
    N, th = a
    w, J, Jb, sc = 1.0, np.zeros(N), 0.0, 0.0
    J[:] = np.random.default_rng(3).normal(size=N)
    Jb = J.mean()
    hist = []
    for k in range(420):
        for j in range(N):
            d = w - J[j]
            g = Jb + (1 - j / N) * d
            Jb += d / N
            J[j] = w
            w -= th / N * g
        s = np.sqrt((J * J).mean() + w * w)
        sc += math.log(s)
        J /= s
        w /= s
        Jb = J.mean()
        hist.append(sc)
    return np.polyfit(np.arange(320), hist[-320:], 1)[0]


def part_S(pool):
    ths = (16, 17, 18, 19, 19.5, 20, 21, 24)
    Ns = (128, 256, 512, 1024, 2048)
    res = pool.map(growth, [(N, t) for N in Ns for t in ths], chunksize=1)
    print("(S) identical rows, same order, visit weight: nats of growth per pass at theta = " + ", ".join(map(str, ths)))
    for i, N in enumerate(Ns):
        print(f"    N = {N:5d}: " + "  ".join(f"{v:+.5f}" for v in res[i * len(ths):(i + 1) * len(ths)]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="KTLS")
    p = ap.parse_args().part
    if "K" in p:
        part_K()
    with mp.Pool(len(os.sched_getaffinity(0))) as pool:
        if "T" in p:
            part_T(pool)
        if "L" in p:
            v = np.array(pool.map(one_L, range(2000), chunksize=20))
            print(f"(L) level-set constants, logistic loss in dimension one, 2000 runs: largest ratio {v.max():.9f}, second to tenth "
                  + " ".join(f"{a:.6f}" for a in np.sort(v)[-10:-1][::-1]))
        if "S" in p:
            part_S(pool)
