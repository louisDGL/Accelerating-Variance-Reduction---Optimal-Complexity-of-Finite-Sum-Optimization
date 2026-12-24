"""Independent attack on part B of note T9 (paper/adam/notes/t9_rate_and_validity.tex), written from the statements of the note only.

  row    Proposition "how fast a row goes out of date" (a)-(f): hill climbing on (p, delta) for the largest ratio of each side to its bound;
         exact largest error of a row of given kappa when its logits have moved by R; the error columns of the table of radii
  whole  the two bounds for the whole estimate and the corollary with a block: every block enumerated; ridge 0, singular curvatures, d > n
  local  the inequality for one update, hill climbing over the points of the table at S d = 1/4, every position in the pass, enumeration of the
         blocks for the mean-square version; the induction of the corollaries on real runs
  order  exponent of the superlinear convergence for a repeated order and for fresh ones (multiple precision, two classes, N = 2, 3, 4)
  avg    the 2 x 2 matrix, its roots, starts with bias correction, products of different matrices (beta2 > 0), signs and sums of the impulse responses
  tol    the theorem with tolerance, regression coefficient and rows read again: the bound of the gradient, then real runs
Usage: python3 t9_verify_b.py [--part row,whole,local,order,avg,tol] [--seed 0] [--effort 1]"""
import argparse
import itertools
import math
import time

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--part", default="row,whole,local,order,avg,tol")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--effort", type=float, default=1.0)
A = ap.parse_args()
PARTS, T0 = A.part.split(","), time.time()
rng = np.random.default_rng(A.seed)


def say(*a):
    print(*a, f" [{time.time() - T0:.0f}s]", flush=True)


def softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def curv(p):
    return np.diag(p) - np.outer(p, p)


# ------------------------------------------------------------------------------------------------------------------------------ row
def row_quantities(lp, delta):
    """All the sides of the proposition for p = exp(lp)/sum (lp: log-probabilities, very negative values allowed) and the move delta."""
    m = lp.max()
    lp = lp - m - math.log(np.exp(lp - m).sum())
    p = np.exp(lp)
    j = int(np.argmax(p))
    eps = float(p[np.arange(len(p)) != j].sum())
    kap = float((p * np.where(np.arange(len(p)) == j, eps, 1 - p)).sum())
    R = float(delta.max() - delta.min())
    de, o = delta - delta[j], np.arange(len(p)) != j                               # the likeliest class does not move: no cancellation for tiny eps
    mean, G = float(p[o] @ de[o]), math.log1p(float(p[o] @ np.expm1(de[o])))
    u = de - G                                                      # log(p'/p)
    q = np.expm1(u)                                                               # p'/p - 1
    small = np.abs(u) < 1e-3
    q2 = np.where(small, u * u / 2 + u ** 3 / 6 + u ** 4 / 24, q - u) + (mean - G)  # p'/p - 1 - (delta - E delta)
    s = math.sqrt(eps * (1 - eps)) if eps <= 0.5 else 0.5
    w = math.expm1(R) - R if R > 1e-3 else R * R / 2 + R ** 3 / 6 + R ** 4 / 24
    e1, e2 = p * q, p * q2
    n1, n2 = math.sqrt(float((p * q * q).sum())), math.sqrt(float((p * q2 * q2).sum()))
    L = float(np.abs(u).max())
    E = math.expm1(R)
    out = {"a": L / R, "b": n1 / (s * E), "b sinh": n1 / math.sinh(R / 2), "c": n2 / (s * w),
           "d residual": float(np.sqrt((e1 ** 2).sum())) / (kap / math.sqrt(2) * E), "d curvature": float(np.sqrt((e2 ** 2).sum())) / (kap / math.sqrt(2) * w),
           "e R<=2L": R / (2 * L), "e R<=2max": R / (2 * np.abs(delta).max()), "e R<=sqrt2|.|2": R / (math.sqrt(2) * float(np.sqrt((delta ** 2).sum()))),
           "f residual": 0.5 * float(np.abs(e1).sum()) / min(1.0, eps * E), "f curvature": 0.5 * float(np.abs(e2).sum()) / (eps * w), "s2<=kappa/2": s * s / (kap / 2)}
    if eps <= 1 / (1 + math.exp(R)):
        out["b exact"] = n1 / (math.sqrt(eps * (1 - eps)) * E / (1 + eps * E))
    return out


def exact_error(kap, R):
    """Largest residual error over ALL rows of this kappa (any number of classes) and all moves of range R."""
    a = (1 - math.sqrt(max(0.0, 1 - 2 * kap))) / 2 if kap < 0.5 else 0.5
    if a >= 1 / (1 + math.exp(R)):
        return math.sinh(R / 2)
    return math.sqrt(a * (1 - a)) * math.expm1(R) / (1 + a * math.expm1(R))


if "row" in PARTS:
    names = list(row_quantities(np.log(np.array([0.9, 0.06, 0.04])), np.array([0.0, 1.0, 0.3])))
    worst = dict.fromkeys(names, 0.0)
    cnt = 0
    for rep in range(int(400 * A.effort)):
        K = int(rng.integers(2, 7))
        key = names[rep % len(names)]
        lp = -np.abs(rng.normal(0, 10 ** rng.uniform(-1, 1.3), K))
        de = rng.normal(0, 1, K)
        de *= 10 ** rng.uniform(-2, 1.2) / (de.max() - de.min())
        best = row_quantities(lp, de).get(key, 0.0)
        step = 1.0
        for it in range(300):
            l2 = lp + step * rng.normal(0, 1, K) * (rng.random(K) < 0.5)
            if rng.random() < 0.4:
                k = rng.integers(K)
                d2 = de.copy()
                d2[k] = de.max() if rng.random() < 0.5 else de.min()
            else:
                d2 = de + 0.3 * step * rng.normal(0, 1, K) * (de.max() - de.min())
            if d2.max() - d2.min() < 1e-3 or d2.max() - d2.min() > 25 or l2.max() - l2.min() > 34:
                continue
            q = row_quantities(l2, d2)
            cnt += 1
            for nm, v in q.items():
                worst[nm] = max(worst[nm], v)
            if key in q and q[key] >= best:
                best, lp, de = q[key], l2, d2
            else:
                step = max(0.02, step * 0.985)
    say(f"row: {cnt} pairs (hill climbing), largest ratio of each side to its bound (above 1 + 1e-9 = violation):")
    print("     " + ", ".join(f"{k} {v:.6f}" for k, v in worst.items()))
    print("     violations:", [k for k, v in worst.items() if v > 1 + 1e-9])
    hit = 0.0                                                                     # exact largest error for a given kappa: random rows never exceed it
    for _ in range(int(20000 * A.effort)):
        K = int(rng.integers(2, 7))
        p = np.exp(-np.abs(rng.normal(0, 10 ** rng.uniform(-1, 1), K)))
        p /= p.sum()
        R = 10 ** rng.uniform(-1, 1.1)
        de = R * (rng.random(K) < 0.5)
        if de.max() == 0 or de.min() > 0:
            continue
        u = de - math.log(float(p @ np.exp(de)))
        hit = max(hit, math.sqrt(float((p * np.expm1(u) ** 2).sum())) / exact_error(1 - float(p @ p), R))
    say(f"row: random rows against the exact largest error of a row of the same kappa: largest ratio {hit:.6f}")
    print("     kappa  : engine's radius (tau0 .5, .7, 1), first bound sqrt(kappa/2)(e^R-1), exact largest error")
    for kap in (0.5, 0.05, 1e-2, 1e-4, 1e-6):
        Rs = [t * (1 + max(0.0, math.log(1 / (2 * kap)))) for t in (0.5, 0.7, 1.0)]
        print(f"     {kap:7.0e}: " + " ".join(f"{R:6.2f}" for R in Rs) + " | " + " ".join(f"{math.sqrt(kap / 2) * math.expm1(R):7.3g}" for R in Rs)
              + " | " + " ".join(f"{exact_error(kap, R):7.3g}" for R in Rs))


# ------------------------------------------------------------------------------------------------------------------------------ tools
def pinv(M):
    e, X = np.linalg.eigh((M + M.T) / 2)
    good = e > 1e-11 * e.max()
    return (X[:, good] / e[good]) @ X[:, good].T


def vec(e, x):
    return np.outer(e, x).ravel()


class Soft:
    """A small softmax problem; W is a K x d matrix; every operator acts on W.ravel()."""

    def __init__(self, n, d, K, lam, spread=1.0, tail=0.5, seed=0):
        r = np.random.default_rng(seed)
        self.n, self.d, self.K, self.lam = n, d, K, lam
        self.X = r.normal(size=(n, d)) * np.exp(tail * r.normal(size=(n, 1)))
        Wt = r.normal(size=(K, d)) * spread
        self.y = np.array([r.choice(K, p=pi) for pi in softmax(self.X @ Wt.T)])
        self.Y = np.eye(K)[self.y]
        W = np.zeros((K, d))
        for it in range(500):                                                    # damped Newton
            g, H = self.grad(W), self.hess(W)
            s = (pinv(H) @ g.ravel()).reshape(K, d)
            dec = math.sqrt(max(float(g.ravel() @ s.ravel()), 0.0))
            W = W - s / (1 + 2 * dec if dec > 1e-3 else 1.0)
            if dec < 1e-15:
                break
        self.Ws, self.Hs, self.dec = W, self.hess(W), dec
        self.Hi = pinv(self.Hs)
        self.S = max(math.sqrt(vec(np.eye(K)[a] - np.eye(K)[c], x) @ self.Hi @ vec(np.eye(K)[a] - np.eye(K)[c], x))
                     for x in self.X for a in range(K) for c in range(a))
        self.P0 = np.kron(np.eye(K) - 1.0 / K, np.eye(d))

    def grad(self, W):
        return (softmax(self.X @ W.T) - self.Y).T @ self.X / self.n + self.lam * W

    def hess(self, W):
        return self.assemble([curv(p) for p in softmax(self.X @ W.T)])

    def assemble(self, Cs):
        return sum(np.kron(C, np.outer(x, x)) for C, x in zip(Cs, self.X)) / self.n + self.lam * np.eye(self.K * self.d)

    def norm(self, D):
        v = D.ravel()
        return math.sqrt(max(float(v @ self.Hs @ v), 0.0))

    def point(self, r, dist):
        v = (self.P0 @ r.normal(size=self.K * self.d)).reshape(self.K, self.d)
        if r.random() < 0.5:                                                      # half of the time a direction that moves one row as much as possible
            i, (a, c) = r.integers(self.n), r.choice(self.K, 2, replace=False)
            v = 0.2 * v / self.norm(v) + (self.Hi @ vec(np.eye(self.K)[a] - np.eye(self.K)[c], self.X[i])).reshape(self.K, self.d) / self.S
        return self.Ws + v * (dist / self.norm(v))


# ------------------------------------------------------------------------------------------------------------------------------ whole
if "whole" in PARTS:
    w1 = w2 = w3 = w4 = tr = 0.0
    mean_err = 0.0
    for rep in range(int(150 * A.effort)):
        n, d, K = int(rng.integers(3, 8)), int(rng.integers(1, 6)), int(rng.integers(2, 5))
        lam = 0.0 if rep % 3 == 0 else 10 ** rng.uniform(-6, 0)
        X = rng.normal(size=(n, d)) * np.exp(rng.normal(size=(n, 1)))
        P = softmax(rng.normal(size=(n, K)) * 10 ** rng.uniform(-1, 0.9))
        C = [curv(p) for p in P]
        H = sum(np.kron(c, np.outer(x, x)) for c, x in zip(C, X)) / n + lam * np.eye(K * d)
        Hi = pinv(H)
        E = np.array([c @ rng.normal(size=K) if rng.random() < 0.5 else softmax(np.log(p) + rng.normal(size=K) * 3) - p for c, p in zip(C, P)])
        nrm2 = (E ** 2 / P).sum(1)
        nrm2b = np.array([e @ np.linalg.pinv(c, rcond=1e-13) @ e for e, c in zip(E, C)])
        a = rng.normal(size=n)
        if rng.random() < 0.3:                                                    # worst case of the first bound: xi in the range of J
            D = rng.normal(size=(K, d))
            E = np.array([c @ D @ x for c, x in zip(C, X)])
            nrm2, a = (E ** 2 / P).sum(1), np.ones(n)
        T = (E * a[:, None]).T @ X / n
        lhs = float(T.ravel() @ Hi @ T.ravel())
        w1 = max(w1, lhs / float((a ** 2 * nrm2).mean()))
        S = np.array([max(math.sqrt(max(vec(np.eye(K)[i] - np.eye(K)[j], x) @ Hi @ vec(np.eye(K)[i] - np.eye(K)[j], x), 0)) for i in range(K) for j in range(i)) for x in X])
        w2 = max(w2, math.sqrt(max(lhs, 0)) / float((np.abs(a) * S * 0.5 * np.abs(E).sum(1)).mean()))
        t = np.array([np.trace(np.kron(c, np.outer(x, x)) @ Hi) for c, x in zip(C, X)])
        kap = 1 - (P ** 2).sum(1)
        w4 = max(w4, float((t / (0.5 * S ** 2 * kap)).max()))
        eta2 = float(nrm2.max())
        u = int(rng.integers(1, n + 1))
        U = rng.choice(n, u, replace=False)
        b = int(rng.integers(1, u + 1))
        full = E.T @ X / n                                                        # grad F - table
        vals, ms = [], 0
        for B in itertools.combinations(U, b):
            g = (E[list(B)].T @ X[list(B)]) * (u / (n * b)) - full
            ms = ms + g
            vals.append(float(g.ravel() @ Hi @ g.ravel()))
        out = [i for i in range(n) if i not in set(U.tolist())]
        mean_err = max(mean_err, float(np.abs(ms / len(vals) + (E[out].T @ X[out] / n if out else 0)).max()))
        De = float(np.trace(Hi @ (H - lam * np.eye(K * d))))
        w3 = max(w3, np.mean(vals) / (((1 - u / n) + u / n * De / b) * eta2))
        tr = max(tr, abs(t.mean() - De))
    say(f"whole: largest ratios to the bounds: root mean square {w1:.6f}, mass {w2:.6f}, block (all blocks enumerated) {w3:.6f}, t_i <= S_i^2 kappa_i/2 {w4:.6f};"
        f" mean of the error against -1/n sum over the rows not in U: {mean_err:.1e}; mean of t_i against Deff {tr:.1e}")


# ------------------------------------------------------------------------------------------------------------------------------ local
def table_step(pb, W, pts, B, u, gam, theta=1.0, U=None, extra=(), Vinv=None, coef=None):
    """One update from the statement: pts[i] = point of the last visit of row i. Returns the new point, the error of g and the table metric."""
    n, K, d = pb.n, pb.K, pb.d
    Z = np.einsum("ikd,id->ik", pts, pb.X)
    P = softmax(Z)
    C = [curv(p) for p in P]
    Us = C if U is None else U(C)
    dz = pb.X @ W.T - Z
    pred = np.array([c @ v for c, v in zip(Us, dz)]) * theta
    new = softmax(pb.X @ W.T) - P
    g = (P - pb.Y + pred).T @ pb.X / n + pb.lam * W
    if len(B):
        g = g + (new[B] - pred[B]).T @ pb.X[B] * (u / (n * len(B)))
    if len(extra):
        ex = list(extra)
        g = g + (new[ex] - pred[ex]).T @ pb.X[ex] / n
    H = pb.assemble(Us)
    return g, H


if "local" in PARTS:
    worst, wrand, wind, runs = 0.0, 0.0, 0.0, 0
    for rep in range(int(24 * A.effort)):
        N, b = int(rng.integers(2, 6)), int(rng.integers(1, 4))
        n, d, K = N * b, int(rng.integers(1, 3)), int(rng.integers(2, 4))
        pb = Soft(n, d, K, [0.0, 1.0 / n, 0.05][rep % 3] if n > 3 * K * d else 1.0 / n, spread=0.7, seed=1000 + rep)
        if pb.dec > 1e-9:
            continue
        KK = 3.34 * pb.S + 1.35 * math.sqrt(N - 1) * pb.S ** 2
        d0 = 0.25 / pb.S
        r = np.random.default_rng(rep)

        def ratio(W, pts, B, u, gam):
            g, H = table_step(pb, W, pts, B, u, gam)
            e1 = W - gam * (pinv(H) @ g.ravel()).reshape(K, d) - pb.Ws
            dt = max(pb.norm(W - pb.Ws), max(pb.norm(p - pb.Ws) for p in pts))
            return (pb.norm(e1) - (1 - gam) * pb.norm(W - pb.Ws)) / (gam * KK * dt * dt), dt
        for trial in range(3):
            j = int(rng.integers(1, N + 1))
            u = j * b
            B = np.arange(b)
            gam = 1.0 if trial else 0.3
            W, pts = pb.point(r, d0), np.array([pb.point(r, d0) for _ in range(n)])
            best, _ = ratio(W, pts, B, u, gam)
            for it in range(60):
                W2, p2 = W, pts.copy()
                if r.random() < 0.3:
                    W2 = pb.point(r, d0)
                else:
                    p2[r.integers(n)] = pb.point(r, d0) if r.random() < 0.7 else 2 * pb.Ws - p2[r.integers(n)]
                v, dt = ratio(W2, p2, B, u, gam)
                assert dt * pb.S <= 0.25 + 1e-9
                if v > best:
                    best, W, pts = v, W2, p2
            worst = max(worst, best)
            if math.comb(u, b) <= 300:                                            # mean square over every block of the u rows left
                vals = []
                for BB in itertools.combinations(range(u), b):
                    g, H = table_step(pb, W, pts, np.array(BB), u, gam)
                    vals.append(pb.norm(W - gam * (pinv(H) @ g.ravel()).reshape(K, d) - pb.Ws) ** 2)
                De = float(np.trace(pinv(H) @ (H - pb.lam * np.eye(K * d))))
                K2 = 3.34 * pb.S + 1.35 * math.sqrt(max(1.0, De / b)) * pb.S ** 2
                dt = max(pb.norm(W - pb.Ws), max(pb.norm(p - pb.Ws) for p in pts))
                wrand = max(wrand, (math.sqrt(np.mean(vals)) - (1 - gam) * pb.norm(W - pb.Ws)) / (gam * K2 * dt * dt))
        # the corollaries on runs: d0 = 0.9 / K, arbitrary permutations, N+1 or 2N updates
        for kind in ("same", "fresh"):
            for gam in (1.0, 0.4):
                D0 = min(0.9 / KK, 0.25 / pb.S)
                W, pts = pb.point(r, D0), np.array([pb.point(r, D0) for _ in range(n)])
                order, e = r.permutation(n), [pb.norm(W - pb.Ws)]
                tot = N + 1 if kind == "same" else 2 * N
                for t in range(tot):
                    k = t % N
                    if t and k == 0 and kind == "fresh":
                        order = r.permutation(n)
                    B = order[k * b:(k + 1) * b]
                    g, H = table_step(pb, W, pts, B, n - k * b, gam)
                    pts[B] = W
                    W = W - gam * (pinv(H) @ g.ravel()).reshape(K, d)
                    e.append(pb.norm(W - pb.Ws))
                    if t + 1 == N:
                        wind = max(wind, e[-1] / ((1 - gam) ** N * e[0] + KK * D0 ** 2))
                    if gam == 1.0:
                        wind = max(wind, e[-1] / (KK * D0 ** 2))
                dend = max(e[-1], max(pb.norm(p - pb.Ws) for p in pts))
                if gam == 1.0:
                    wind = max(wind, dend / (KK * D0 ** 2))
                runs += 1
    say(f"local: largest (|e+| - (1-gamma)|e|)/(gamma K d^2) found by hill climbing at S d = 1/4: {worst:.4f}; mean square over all blocks: {wrand:.4f};"
        f" corollaries on {runs} runs, largest ratio to the bound: {wind:.4f} (all must be <= 1)")


# ------------------------------------------------------------------------------------------------------------------------------ order
if "order" in PARTS:
    from mpmath import mp, mpf, exp as mexp, sqrt as msqrt, log10 as mlog
    mp.dps = 1500

    def two_class_run(n, N, passes, kind, seed, fresh_metric=False, gam=1.0, b1=0.0, b2=0.0):
        r = np.random.default_rng(seed)
        X = [(mpf(float(a)), mpf(float(c))) for a, c in r.normal(size=(n, 2))]
        y = [int(v) for v in r.random(n) < 1 / (1 + np.exp(-r.normal(size=n)))]
        lam, b = mpf(1) / 5, n // N

        def pr(w, x):
            return 1 / (1 + mexp(-(w[0] * x[0] + w[1] * x[1])))

        def newton_dir(g, H):
            det = H[0] * H[2] - H[1] * H[1]
            return ((H[2] * g[0] - H[1] * g[1]) / det, (H[0] * g[1] - H[1] * g[0]) / det)
        w = (mpf(0), mpf(0))
        for it in range(16):
            g, H = [lam * w[0], lam * w[1]], [lam, mpf(0), lam]
            for x, yy in zip(X, y):
                p = pr(w, x)
                c = p * (1 - p) / n
                g[0] += (p - yy) * x[0] / n
                g[1] += (p - yy) * x[1] / n
                H[0] += c * x[0] * x[0]
                H[1] += c * x[0] * x[1]
                H[2] += c * x[1] * x[1]
            s = newton_dir(g, H)
            w = (w[0] - s[0], w[1] - s[1])
        ws = w
        w = (ws[0] + mpf(float(r.normal())) / 20, ws[1] + mpf(float(r.normal())) / 20)
        tab = []
        for x in X:
            q = (ws[0] + mpf(float(r.normal())) / 20, ws[1] + mpf(float(r.normal())) / 20)
            p = pr(q, x)
            tab.append((q[0] * x[0] + q[1] * x[1], p, p * (1 - p)))
        order, dig, m, V, t = r.permutation(n), [], [mpf(0), mpf(0)], None, 0
        for ps in range(passes):
            if ps and kind == "fresh":
                order = r.permutation(n)
            for k in range(N):
                B = set(order[k * b:(k + 1) * b].tolist())
                wt = mpf(n - k * b) / b
                g, H = [lam * w[0], lam * w[1]], [lam, mpf(0), lam]
                for i in range(n):
                    x = X[i]
                    z, p, c = tab[i]
                    zz = w[0] * x[0] + w[1] * x[1]
                    pred = p + c * (zz - z)
                    if i in B:
                        pn = 1 / (1 + mexp(-zz))
                        pred = pred + wt * (pn - pred)
                        tab[i] = (zz, pn, pn * (1 - pn))
                        if fresh_metric:
                            c = pn * (1 - pn)
                    pred -= y[i]
                    g[0] += pred * x[0] / n
                    g[1] += pred * x[1] / n
                    H[0] += c * x[0] * x[0] / n
                    H[1] += c * x[0] * x[1] / n
                    H[2] += c * x[1] * x[1] / n
                if gam != 1.0 or b1 or b2:                                        # the averages of Adam
                    t += 1
                    m = [b1 * mi + (1 - b1) * gi for mi, gi in zip(m, g)]
                    V = [3 * h for h in H] if V is None else V                    # a second moment that starts far from the solution's
                    V = [b2 * vi + (1 - b2) * hi for vi, hi in zip(V, H)]
                    c = mpf(gam) / (1 - mpf(b1) ** t)
                    s = newton_dir([c * mi for mi in m], V)
                else:
                    s = newton_dir(g, H)
                w = (w[0] - s[0], w[1] - s[1])
            err = msqrt((w[0] - ws[0]) ** 2 + (w[1] - ws[1]) ** 2)
            dig.append(float(-mlog(err)) if err > 0 else math.inf)
            if dig[-1] > 600:
                break
        return dig

    def worst_rate(N):                                                            # root of rho^(N+1) = 2^(N-1) (rho + 1)
        lo, hi = 1.0, 2.0
        for _ in range(80):
            m = (lo + hi) / 2
            lo, hi = (m, hi) if m ** (N + 1) < 2 ** (N - 1) * (m + 1) else (lo, m)
        return lo
    for N in (2, 3, 4):
        for kind in ("same", "fresh"):
            rates = []
            for s in range(3):
                dg = two_class_run(12, N, 13, kind, s)
                rates.append([dg[k + 1] / dg[k] for k in range(len(dg) - 1)])
                last = dg
            tail = [math.exp(np.mean(np.log(r[-4:]))) for r in rates]
            print(f"     N={N} {kind:5s}: digits per pass (last seed) " + " ".join(f"{v:.0f}" for v in last) + " | factor of the digits per pass, mean of the last four, 3 seeds: "
                  + " ".join(f"{v:.3f}" for v in tail) + (f" | bound of the corollary 2^(N/(N+1)) = {2 ** (N / (N + 1)):.3f}, root of rho^(N+1) = 2^(N-1)(rho+1): {worst_rate(N):.3f}" if kind == "same" else f" | bound of the corollary {math.sqrt(2):.3f}"))
        dg = two_class_run(12, N, 13, "same", 0, fresh_metric=True)
        print(f"     N={N} same order, rows of the block also refreshed in the metric before the step: " + " ".join(f"{dg[k + 1] / dg[k]:.3f}" for k in range(len(dg) - 5, len(dg) - 1)))
    out = []
    for gam, b1, b2 in ((0.3, 0.0, 0.0), (0.3, 0.5, 0.5), (0.1, 0.5, 0.5), (0.5, 0.9, 0.0), (0.5, 0.5, 0.9)):
        N, ps = 4, 400 if b1 == 0.9 else 60                                      # slow oscillation: a longer run
        dg = two_class_run(12, N, ps, "fresh", 1, gam=gam, b1=b1, b2=b2)
        T = 1 + b1 - gam * (1 - b1)
        rho = math.sqrt(b1) if T * T < 4 * b1 else (T + math.sqrt(T * T - 4 * b1)) / 2
        out.append(f"({gam},{b1},{b2}) {10 ** (-(dg[-1] - dg[len(dg) // 2]) / (N * (len(dg) - 1 - len(dg) // 2))):.4f} vs {rho:.4f}")
    print("     softmax with the averages, N=4, fresh orders, V_0 three times too large: rate per update over the second half of 60 passes (400 for beta1 0.9) against rho_lin (gamma, beta1, beta2): " + "; ".join(out))
    dg = two_class_run(12, 4, 9, "fresh", 1, b2=0.5, gam=1.0)
    print("     gamma 1, beta1 0, beta2 0.5: digits at the end of each pass " + " ".join(f"{v:.0f}" for v in dg))
    say("order: done")


# ------------------------------------------------------------------------------------------------------------------------------ avg
def roots(gam, b1):
    r = np.roots([1, -(1 + b1 - gam * (1 - b1)), b1])
    return r[np.argsort(-np.abs(r))]


if "avg" in PARTS:
    worst_eig = worst_mod = 0.0
    neg_h = neg_k = 0.0
    sums = [0.0, 0.0]
    r1side = 1.0
    for _ in range(int(3000 * A.effort)):
        gam, b1 = rng.uniform(1e-3, 1), rng.uniform(0, 0.99)
        M = np.array([[1 - gam * (1 - b1), -gam * b1], [1 - b1, b1]])
        rt = roots(gam, b1)
        worst_eig = max(worst_eig, abs(max(abs(np.linalg.eigvals(M))) - abs(rt[0])))
        g1 = (1 - math.sqrt(b1)) / (1 + math.sqrt(b1))
        worst_mod = max(worst_mod, abs(rt[0]))
        if gam >= g1:
            worst_eig = max(worst_eig, abs(abs(rt[0]) - math.sqrt(b1)) if gam > g1 + 1e-6 else 0.0)
        else:
            r1side = min(r1side, 1 - gam - rt[0].real)
            m = 4000
            h, k = np.zeros(m), np.zeros(m)                                       # impulse responses by simulation
            for which, arr in (("h", h), ("k", k)):
                e, mu = 0.0, 0.0
                for t in range(m):
                    E, f = (1.0, 0.0) if (which == "h" and t == 0) else ((0.0, 1.0) if (which == "k" and t == 0) else (0.0, 0.0))
                    mu = b1 * mu + (1 - b1) * (e + E)
                    e = e - gam * mu + f
                    arr[t] = -e if which == "h" else e
                if gam < 0.02:
                    break
            if gam >= 0.02:
                neg_h, neg_k = min(neg_h, h.min()), min(neg_k, k.min())
                sums = [max(sums[0], abs(h.sum() - 1)), max(sums[1], abs(k.sum() * gam - 1))]
        if _ >= 400:
            if gam < g1:
                continue
    say(f"avg: eigenvalues against the equation of the roots {worst_eig:.1e}; largest modulus {worst_mod:.6f} < 1; min of (1-gamma) - r1 for real roots {r1side:.1e} (>= 0);"
        f" impulse responses for gamma below the threshold: minima {neg_h:.1e}, {neg_k:.1e} (>= 0), sums against 1 and 1/gamma {sums[0]:.1e}, {sums[1]:.1e}")
    res = []
    for gam, b1, b2 in ((0.05, 0.5, 0.0), (0.05, 0.5, 0.9), (0.1, 0.0, 0.9), (0.5, 0.5, 0.5), (0.02, 0.9, 0.5), (0.3, 0.9, 0.95)):
        D = 5
        G = rng.normal(size=(D, D))
        H = G @ G.T + 0.01 * np.eye(D)
        for v0 in (0, 1):                                                         # quadratic: V_0 = H, then V_0 far from H
            e = rng.normal(size=D)
            m = np.zeros(D)
            V = H.copy() if v0 == 0 else H * 0.3 + np.diag(rng.uniform(0.1, 5, D))
            n0, logs, sc = 0, [], 0.0
            nt = 3000
            for t in range(nt):
                V = b2 * V + (1 - b2) * H if t % 3 == 0 else V
                m = b1 * m + (1 - b1) * (H @ e)
                e = e - gam * np.linalg.solve(V, m) / (1 - b1 ** (t + 1))
                c = max(np.abs(e).max(), np.abs(np.linalg.solve(H, m)).max())
                e, m, sc = e / c, m / c, sc + math.log(c)
                logs.append(sc + 0.5 * math.log(float(e @ H @ e) + float(m @ np.linalg.solve(H, m))))
            res.append(f"({gam},{b1},{b2}) V0 {'= H' if v0 == 0 else 'far'}: {math.exp((logs[-1] - logs[nt // 2]) / (nt - 1 - nt // 2)):.5f} vs {abs(roots(gam, b1)[0]):.5f}")
    print("     quadratic, measured rate against rho_lin (gamma, beta1, beta2): " + "; ".join(res))


# ------------------------------------------------------------------------------------------------------------------------------ tol
if "tol" in PARTS:
    wE = 0.0
    ok = bad = 0
    lines = []
    for rep in range(int(10 * A.effort)):
        n, d, K, b = 24, 2, 3, 6
        pb = Soft(n, d, K, 0.05, spread=0.5, tail=0.2, seed=50 + rep)
        N = n // b
        for tau in (0.0, 0.1, 0.3):
            r = np.random.default_rng(rep)
            sg = r.choice([-1.0, 1.0], size=(n, K, K))

            def tol_curv(C, tau=tau, sg=sg):                                      # every pair of classes is wrong by a factor 1 +- tau
                out = []
                for i, c in enumerate(C):
                    w = -c * (1 + tau * np.triu(sg[i], 1) + tau * np.triu(sg[i], 1).T)
                    np.fill_diagonal(w, 0.0)
                    out.append(np.diag(w.sum(1)) - w)
                return out
            # (1) the bound of the error of g at S d = 1/4
            for _ in range(30):
                d0 = 0.25 / pb.S * r.random()
                W, pts = pb.point(r, d0), np.array([pb.point(r, d0) for _ in range(n)])
                th = r.random() if r.random() < 0.7 else 1.0
                ex = r.choice(n, 3, replace=False)
                rest = np.setdiff1d(np.arange(n), ex)
                nb = int(r.integers(1, 4))
                B = rest[:nb]
                u = int(r.integers(nb, len(rest) + 1))
                g, H = table_step(pb, W, pts, B, u, 1.0, theta=th, U=tol_curv, extra=ex)
                err = (g - pb.grad(W)).ravel()
                Dt = max(pb.norm(W - p) for p in pts)
                vt = 1 - th * (1 - tau)
                Aa = math.sqrt(max(1.0, n / nb - 1))
                a = pb.S * max(pb.norm(p - pb.Ws) for p in pts)
                x = pb.S * Dt
                bound = math.exp(a / 2) * Aa * 0.5 * (vt * x + math.expm1(x) - x)
                wE = max(wE, math.sqrt(float(err @ pb.Hi @ err)) / bound)
            # (2) runs: gamma under the small-gain condition, then ten times and at the default of the method
            b1 = 0.5
            g1 = (1 - math.sqrt(b1)) / (1 + math.sqrt(b1))
            Q = 2 * n                                                             # a pass lasts at most n/1 updates here (at least one new row)
            for label in ("condition", "gammaN=1", "gammaN=5"):
                th_lo = 0.0 if label == "condition" else 0.8
                vt = 1 - th_lo * (1 - tau)
                Aa = math.sqrt(n - 1)
                gc = 0.9 * (1 - 2 * tau) / (vt * Aa * pb.S * Q)
                gam = {"condition": min(gc, g1), "gammaN=1": 1.0 / N, "gammaN=5": min(0.5, 5.0 / N)}[label]
                W, pts = pb.point(r, 0.02 / pb.S), np.array([pb.point(r, 0.02 / pb.S) for _ in range(n)])
                m, V, order, todo = np.zeros((K, d)), None, list(r.permutation(n)), np.ones(n, bool)
                e = [pb.norm(W - pb.Ws)]
                nt = 1500 if label == "condition" else 200
                for t in range(nt):
                    if not order:
                        order, todo = list(r.permutation(n)), np.ones(n, bool)
                    ex = r.choice(n, 2, replace=False)
                    todo[ex] = False
                    left = int(todo.sum())
                    blk = [order.pop(0) for _ in range(min(b - 2, len(order)))]
                    B = np.array([i for i in blk if todo[i]], int)
                    todo[B] = False
                    left += 0
                    g, H = table_step(pb, W, pts, B, left, 1.0, theta=th_lo + (1 - th_lo) * r.random(), U=tol_curv, extra=ex)
                    pts[B] = W
                    pts[ex] = W
                    V = H if V is None else 0.5 * V + 0.5 * H
                    m = b1 * m + (1 - b1) * g
                    W = W - gam * (pinv(V) @ m.ravel()).reshape(K, d) / (1 - b1 ** (t + 1))
                    e.append(pb.norm(W - pb.Ws))
                    if e[-1] < 1e-11 or e[-1] > 1e3:
                        break
                rate = (e[-1] / e[len(e) // 2]) ** (1 / (len(e) - 1 - len(e) // 2))
                if label == "condition":
                    ok, bad = ok + (rate < 1), bad + (rate >= 1)
                lines.append((label, tau, gam, rate, vt * Aa * pb.S * min(1, Q * gam) / (1 - 2 * tau)))
    say(f"tol: error of g against its bound, largest ratio {wE:.4f} (<= 1); runs under the small-gain condition: {ok} converge, {bad} do not")
    for label in ("condition", "gammaN=1", "gammaN=5"):
        for tau in (0.0, 0.1, 0.3):
            v = [x for x in lines if x[0] == label and x[1] == tau]
            print(f"     {label:10s} tau {tau}: gamma {min(x[2] for x in v):.2g}..{max(x[2] for x in v):.2g}, rate per update {min(x[3] for x in v):.4f}..{max(x[3] for x in v):.4f},"
                  f" left side / right side of the condition {min(x[4] for x in v):.2g}..{max(x[4] for x in v):.2g}")
say("end")
