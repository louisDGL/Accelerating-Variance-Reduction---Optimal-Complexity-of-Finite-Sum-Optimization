#!/usr/bin/env python3
"""Laws of the row method (rules R1), checked on any implementation of it. Synthetic data only, one process, less than a minute.

  python3 adam/recognized/test_psa.py MODULE [NAME ...]      MODULE: path of a .py file (or an importable name) with run(prob, cfg, seed, rec); NAME: only the tests whose name contains it

Optional attributes of the module: STREAM (below), CLASSES = "two" or "many" (only these problems are tried), TOL = accuracy of its numbers (e.g. 1e-5 in single precision; default: double precision).
Three kinds of tests.
  outside   only the points given to rec.after_update are used: any module.
  plain     the same points as `plain` below (the rules in plain NumPy, matrices written out), for a module that draws its random numbers as the reference does: STREAM of the module, if it exists,
            must be "reference": g = default_rng(SeedSequence(seed).spawn(2)[1]); order = g.permutation(n); acc = g.random(n); then g.permutation(visits) at each pass. Otherwise not made.
  inside    the loops themselves, for a module with LIB.visits (or visits_for_test) called with the 28 arguments of psa_ref.c.
`plain` has three switches, for three places where the text of the rules and the reference of 25 December (17:00) were not the same or not clear; the test finds the one that the module follows:
  first   0: the first step uses the mean of |x|^2_P over the 64 rows read in advance;  1: over all the rows (the reference: they are not read yet)
  cut     0: chunks do not depend on where the run is evaluated;                         1: a chunk also ends at an evaluation point (the reference)
  look    0: L_i stays as it was at the visit of the row;                                1: |x_i|^2_P is computed again for every row read when the metric is renewed (the reference: one more look, not charged)
          2: when the metric is renewed all the L_i are multiplied by one number, so that their mean is k sum_c M_c q_c / m, q_c = sum of h_i x_ic^2 added up at the visits, k = sum |x|^2_P / sum |D x|^2 over the first 64 rows (1 if zero)
Exit code 1 if a law fails."""
import importlib
import inspect
import itertools
import os
import sys
import time
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "adam" / "bench"))
import numpy as np                        # noqa: E402
from scipy.special import expit, wrightomega   # noqa: E402

import core                               # noqa: E402

GRID = [0.05, 0.1, 0.15, 0.2] + [0.25 * k for k in range(1, 401)]
OUT, MOD = [], None


def law(name, value, bound, note="", loose=True):
    """One line: value <= bound (bound None: information only; loose: the accuracy TOL of the module counts)."""
    if bound and loose:
        bound = max(bound, getattr(MOD, "TOL", 0.0))
    ok = bound is None or bool(value <= bound)
    OUT.append((name, ok))
    print(f"{'info' if bound is None else 'ok  ' if ok else 'FAIL'}  {name:58s} {value:9.2g}" + (f"  <= {bound:g}" if bound is not None else "") + (f"   {note}" if note else ""), flush=True)


def able(K):
    return getattr(MOD, "CLASSES", "any") in ("any", "two" if K == 2 else "many")


# ------------------------------------------------------------------ problems, recorder, exact answers
def problem(X, y, lam, K=None):
    p = core.Problem("test", np.ascontiguousarray(X, dtype=float), y, lam)
    if K:
        p.K = K                           # n below the number of classes
        p.f0 = p.objective(np.zeros((K, p.d)))
    p.set_reference(p.f0 - 1.0, 0.0)      # replaced by the true minimum where a test needs it
    return p


def synth(n, d, K, seed=0, noise=2.0, lam=None):
    g = np.random.default_rng(seed)
    X = g.normal(size=(n, d)) * np.exp(g.normal(size=d)) + 1.0
    X[:, -1] = 1
    y = np.argmax(X @ g.normal(size=(d, K)) + noise * g.gumbel(size=(n, K)), 1)
    y[:2 * K] = np.arange(2 * K) % K      # each class at least twice
    return problem(X, y, 1 / n if lam is None else lam)


class Rec(core.Recorder):
    """The recorder of the harness that also keeps every point it is given: (visits charged, W)."""

    def __init__(self, prob, budget, grid=GRID):
        super().__init__(prob, budget=budget, stop_gap=-np.inf)
        self._grid = [c * prob.n for c in grid if c < budget] + [budget * prob.n]
        self.seen = []

    def after_update(self, W):
        self.seen.append((self.prob.grads, self.prob.matrix * self.prob.n, np.array(W, dtype=float)))
        super().after_update(W)
        if self.status == "diverged":                                         # a high gap does not end the run here
            self.status, self.stop = "complete", self.prob.grads >= self._limit


def go(prob, reads, cfg=None, seed=0, grid=GRID):
    c = dict(MOD.SPEC["default"](prob)) if hasattr(MOD, "SPEC") else {}
    c.update(cfg or {})
    rec = Rec(prob, reads, grid)
    with np.errstate(all="ignore"):
        MOD.run(prob, c, seed, rec)
    return rec.seen


def apart(a, b, f=lambda W: W):
    """Largest difference between two runs, relative to the largest entry, at the points of the first one; infinite if the second one has no point after the same visits.
    (A compiled module may give the points of the grid only, `plain` gives every chunk end. A module that counts, at a point, the visits of the grid and not the up to 7 more of the block that
    ends there is compared all the same; the law "visits made and not counted" sees it.)"""
    b = {t[0]: t[2] for t in b}
    a = [s if s[0] in b else (min([k for k in b if s[0] < k < s[0] + 8], default=s[0]),) + s[1:] for s in a]
    if not a or any(s[0] not in b for s in a):
        return np.inf
    return max(np.abs(f(s[2]) - b[s[0]]).max() / max(np.abs(b[s[0]]).max(), 1e-300) if np.isfinite(s[2]).all() else np.inf for s in a)


def minimum(p):
    """Newton with halving on F, all the K d unknowns (the ridge makes F strictly convex)."""
    X, n, d, K = p._X, p.n, p.d, p.K
    W = np.zeros((K, d))
    f, g = p.value_and_grad(W)
    for _ in range(100):
        P = core.softmax_rows(X @ W.T)
        H = np.zeros((K, d, K, d))
        for a in range(K):
            for b in range(K):
                H[a, :, b, :] = (X * (P[:, a] * ((a == b) - P[:, b]))[:, None]).T @ X / n + (p.lam * np.eye(d) if a == b else 0)
        H = H.reshape(K * d, K * d)
        q = 1 / np.sqrt(np.diag(H))
        S = -(q * np.linalg.lstsq(H * q * q[:, None], q * g.ravel(), rcond=1e-15)[0]).reshape(K, d)
        k = 1.0
        while k > 1e-10 and p.value_and_grad(W + k * S)[0] > f:
            k /= 2
        if k <= 1e-10:
            break
        W = W + k * S
        f, g = p.value_and_grad(W)
        if np.abs(g).max() < 1e-15:
            break
    return W, f


def exact_row(z, r, lab, t):
    """The solution q of q = p(z - t (q - r)) - e_lab, by bisection on one number. K = 1: one row of W, p = 1/(1 + exp(-2 score))."""
    if len(z) == 1:                       # score a = z - t (q - r):  a + t p(a) = c
        c = np.longdouble(z[0]) + np.longdouble(t) * (np.longdouble(r[0]) + lab)
        lo, hi = c - t - 1, c + 1
        p = lambda a: 1 / (1 + np.exp(np.minimum(-2 * a, 11000)))        # noqa: E731
        for _ in range(200):
            a = (lo + hi) / 2
            lo, hi = (lo, a) if a + t * p(a) > c else (a, hi)
        return np.array([float(p(a) - lab)])
    c = z + t * r
    c[lab] += t                           # a_k + t p_k = c_k with p_k = exp(a_k - l): t p_k = omega(c_k - l + log t), l such that the sum of p is 1
    lo, hi = c.max() - t - 2, c.max() + np.log(len(z)) + 2
    for _ in range(200):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if wrightomega(c - m + np.log(t)).sum() > t else (lo, m)
    q = wrightomega(c - (lo + hi) / 2 + np.log(t)) / t
    q = q / q.sum()
    q[lab] -= 1
    return q


# ------------------------------------------------------------------ the rules in plain NumPy
def curvature(p):
    C = np.diag(p) - np.outer(p, p)
    return np.trace(C @ C) / np.trace(C) if np.trace(C) > 0 else 0.0


def newton_row(z, r, lab, t):
    """Same equation, K scores a: minimize |a|^2/2 + t log sum exp(a) - a.c, c = z + t (r + e_lab)."""
    K = len(z)
    c = z + t * r
    c[lab] += t
    lse = lambda a: np.log(np.exp(a - a.max()).sum()) + a.max()     # noqa: E731
    f = lambda a: 0.5 * a @ a + t * lse(a) - a @ c                   # noqa: E731
    a = z.copy()
    for _ in range(100):
        p = np.exp(a - lse(a))
        G = a + t * p - c
        s = np.linalg.solve(np.eye(K) + t * (np.diag(p) - np.outer(p, p)), -G)
        k = 1.0
        if -(G @ s) > 1e-9 * (1 + abs(f(a))):
            while k > 1e-12 and f(a + k * s) > f(a) + 1e-4 * k * (G @ s):
                k /= 2
        a = a + k * s
        if np.abs(s).max() <= 1e-14 * (1 + np.abs(a).max()):
            break
    p = np.exp(a - lse(a))
    p[lab] -= 1
    return p


class Metric:
    def __init__(self, X, first, lam, n):                            # X: the rows read so far
        m, d = X.shape
        s = (X ** 2).mean(0)
        if m < n:
            s = (m * s + 200 * s.mean()) / (m + 200)
        self.D, self.mu = np.sqrt(1 / (s + 4 * lam)), lam / (s + 4 * lam).mean()
        u = (X * self.D).mean(0)
        self.u = u / np.linalg.norm(u) if np.any(u) else u
        S = first * self.D
        c = S @ self.u
        e, rest = (c ** 2).mean(), ((S ** 2).sum(1) - c ** 2).mean() + n * self.mu
        self.a = 1 - min(1.0, rest / (15 * e)) if e > 0 else 0.0
        self.P = (self.D[:, None] * (np.eye(d) - self.a * np.outer(self.u, self.u))) * self.D

    def sq(self, X):
        return ((X @ self.P) * X).sum(-1)

    def dual(self, W):
        V = W / self.D
        return np.sqrt((V ** 2).sum() + self.a / (1 - self.a) * ((V @ self.u) ** 2).sum())


def plain(prob, reads, B=8, seed=0, switches=(0, 0, 0), grid=GRID):
    """Two classes: both rows of W are kept. Returns the points at the chunk ends."""
    first, cut, look = switches
    X, y, n, d, K, lam = prob._X, prob._y, prob.n, prob.d, prob.K, prob.lam
    g = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
    order = g.permutation(n)
    acc = g.random(n)
    ends = [c * n for c in grid if c < reads] + [reads * n]
    W, J, A, r = np.zeros((K, d)), np.zeros((K, d)), np.zeros((K, d)), np.zeros((n, K))
    h, L, seen = np.zeros(n), np.zeros(n), []
    ahead = min(64, n)
    G, hq = Metric(X[order[:ahead]], X[order[:ahead]], lam, n), np.zeros(d)

    def again(seen_, L_):                                                           # the L_i of the rows read, after a renewal of the metric
        if look == 0:
            return L_[seen_]
        if look == 1:
            return h[seen_] * G.sq(X[seen_])
        f = ((X[order[:ahead]] * G.D) ** 2).sum()
        k = G.sq(X[order[:ahead]]).sum() / f if f > 0 else 1.0
        return L_[seen_] * (k * (G.D ** 2 * hq).sum() / L_[seen_].sum()) if L_[seen_].sum() > 0 else L_[seen_]

    Lb = G.sq(X if first else X[order[:ahead]]).mean() / K
    cap = lambda eta, L_: min(eta, 1 / np.sqrt(n * G.mu * max(L_, 1e-300)))          # noqa: E731
    eta, seenx = cap(0.25 / Lb, Lb) if Lb > 0 else 0.0, 0.0
    T, t, due, far, S2, Lsum, over, v = 1, 0, 2 * ahead, 0.0, 0.0, 0.0, 1.0, np.ones(n)
    while True:
        N, pos = len(order), 0
        while pos < N:
            part = max(1, n // 20)
            if T == 1:
                part = min(part, max(24, pos // 8))
            if cut:
                part = min([part] + [e - t for e in ends if e > t][:1])
            stop, num, den = min(N, pos + B * int(np.ceil(part / B))), 0.0, 0.0
            while pos < stop:
                I = order[pos:min(stop, pos + B)]
                k = eta * len(I) * n / N                                            # 2a: drift and ridge
                W = np.linalg.solve(np.eye(d) + k * lam * G.P, (W - (k * J @ G.P if T > 1 else 0)).T).T
                S, dJ = np.zeros((K, d)), np.zeros((K, d))
                for i in dict.fromkeys(I.tolist()):                                 # 2b, 2c: rows of the block, once each
                    x2 = G.sq(X[i])
                    new = newton_row(W @ X[i], r[i], y[i], max(1.0, over) * eta / v[i] * x2)
                    p = new.copy()
                    p[y[i]] += 1
                    own, r[i], h[i] = np.outer(new - r[i], X[i]), new, curvature(p)
                    L[i] = h[i] * x2
                    S, dJ, den = S + eta / v[i] * own, dJ + own / n, den + (eta / v[i]) ** 2 * ((own @ G.P) * own).sum()
                    hq += h[i] * X[i] ** 2 if T == 1 else 0
                    S2, Lsum, seenx = S2 + new @ new * x2, Lsum + L[i], seenx + x2
                num += ((S @ G.P) * S).sum()
                W, J, keep = W - S @ G.P, J + dJ, 1.0
                for _ in I:                                                         # 2d: average
                    t += 1
                    keep *= 1 - min(1.0, max(3 / (t + 3), 1 / (0.3 * n)))
                A = A + (1 - keep) * (W - A)
                pos += len(I)
            if den > 0:
                over = over / 2 + num / den / 2
            if T == 1:                                                              # 3: step of the first pass
                if due <= pos < n:
                    due, far, G = 2 * pos, 0.0, Metric(X[order[:pos]], X[order[:ahead]], lam, n)
                    L[order[:pos]] = again(order[:pos], L)
                far = max(far, G.dual(W))
                eta = cap(far / np.sqrt(max(S2, 1e-300)), Lsum / pos) if far > 0 or seenx == 0 else cap(0.25 * K * pos / seenx, seenx / pos / K)
            if pos == N:
                if T == 1:
                    c1 = min(1.0, 4 * eta * L.mean())
                    G = Metric(X[order], X[order[:ahead]], lam, n)
                    L = again(np.arange(n), L)
                T, Lb = T + 1, max(L.mean(), 1e-300)
                eta, v = cap((c1 + T - 1) / 4 / Lb, Lb), np.clip(1 / (2 * T) + np.sqrt(1 / (4 * T * T) + L / Lb), 0.5, 50)
                times = (np.floor(acc + v) - np.floor(acc)).astype(int)
                acc, order = acc + v, g.permutation(np.repeat(np.arange(n), times))
            seen.append((t, ahead, A.copy()))
            if t >= reads * n:
                return seen


# ------------------------------------------------------------------ inside: the loops of a module
def loops():
    f = getattr(MOD, "visits_for_test", None) or getattr(getattr(MOD, "LIB", None), "visits", None)
    return f if f is not None and len(getattr(f, "argtypes", None) or []) in (0, 28) else None


NAMES = "n d K X Xp x2 y lam M u a W J tab A L order vis eta dens wa T pos cnt fd B beta sum".split()


def call(X, y, W, tab, J=None, lam=0.0, M=None, u=None, a=0.0, order=None, vis=None, eta=1.0, dens=1.0, B=1, beta=1.0, fd=1.0, T=0.0, wa=0.0, f=None):
    """One call of the loops on copies. X, J: scaled rows (P = I - a u u'); W = scaled iterate. Returns W, J, tab, A, L, sum."""
    n, d = X.shape
    K = W.shape[0]
    c = lambda v, s: np.zeros(s) if v is None else np.array(v, dtype=float).reshape(s)       # noqa: E731
    X, W, J, tab, u = c(X, (n, d)), c(W, (K, d)), c(J, (K, d)), c(tab, (n, K)), c(u, d)
    M = np.ones(d) if M is None else c(M, d)
    Xp = np.ascontiguousarray(X - a * np.outer(X @ u, u))
    order = np.arange(n, dtype=np.int64) if order is None else np.array(order, dtype=np.int64)
    x2, A, L, vis, t, s, y = (X * Xp).sum(1), np.zeros((K, d)), np.zeros(n), np.ones(n) if vis is None else c(vis, n), np.array([float(T)]), np.zeros(4), np.array(y, dtype=np.int32)
    p = lambda v: v.ctypes.data                                                              # noqa: E731
    (f or loops())(n, d, K, p(X), p(Xp), p(x2), p(y), lam, p(M), p(u), a, p(W), p(J), p(tab), p(A), p(L), p(order), p(vis), eta, dens, wa, p(t), 0, len(order), fd, B, beta, p(s))
    return W, J, tab, A, L, s


def inside_row_equation():
    """s from 1e-12 to 1e12, margins to 1e4, K to 100, least likely label, tables empty or full. Error on r+ and on the curvature against the exact solution."""
    g = np.random.default_rng(1)
    for K in (2, 3, 10, 100):
        k = 1 if K == 2 else K
        err, cur, worst = 0.0, 0.0, ""
        for s in 10.0 ** np.arange(-12, 13, 2):
            for size in (0.1, 3, 30, 1e3, 1e4):
                for table in (0, 1, 30):
                    for hard in (0, 1):
                        z = size * g.normal(size=k)
                        lab = int(z[0] < 0) if K == 2 else int(np.argmin(z)) if hard else int(g.integers(K))
                        lab = lab if hard else int(g.integers(K))
                        old = np.zeros(k)
                        if table:
                            q = table * g.normal(size=k)
                            old = expit(2 * q) if K == 2 else core.softmax_rows(q[None])[0]
                            old = old - (lab if K == 2 else np.eye(K)[lab])
                        new = call(np.ones((1, 1)), [lab], z[:, None], old[None], eta=s, fd=0.0)
                        q = exact_row(z.copy(), old, lab, s)
                        e = np.abs(new[2][0] - q).max()
                        p = q + (lab if K == 2 else np.eye(K)[lab])
                        c = 2 * p[0] * (1 - p[0]) if K == 2 else curvature(p)
                        if not e <= err:
                            err, worst = e, f"worst: s {s:g} margins {size:g} table {table} hard {hard}"
                        cur = max(cur, abs(new[4][0] - c))
        law(f"inside: row equation, K = {K}: error on r+", err, 1e-10, worst)
        law(f"inside: row equation, K = {K}: error on the curvature", cur, 1e-7)
    for K, m in ((2, 12000), (5, 1000)):                                  # ordinary sizes, many draws: the safeguard of the solver
        k = 1 if K == 2 else K
        s, Z, lab = np.exp(5 * g.normal(size=m)), 3 * g.normal(size=(m, k)), g.integers(0, K, m)
        q = np.array([call(np.ones((1, 1)), [b], z[:, None], np.zeros((1, k)), eta=t, fd=0.0)[2][0] for t, z, b in zip(s, Z, lab)])
        a = Z - s[:, None] * q
        p = expit(2 * a) - lab[:, None] if K == 2 else core.softmax_rows(a) - np.eye(K)[lab]
        bad = np.abs(p - q).max(1) / (1 + s) > 1e-9                       # an error e on q moves the scores by s e
        law(f"inside: row equation, K = {K}, {m} random rows: rows not solved", int(bad.sum()), 0, f"largest residual {np.abs(p - q).max():.2g}")


def inside_drift():
    """The drift alone (a block with one row of zeros): gradient of lam/2 |Y|^2 + |Y - (W - g J P)|^2_{P^-1} / (2 g) times g P, in scaled columns, for lam 0 to 1e3."""
    g = np.random.default_rng(2)
    for lam in (0.0, 1e-9, 1e-3, 1.0, 1e3):
        worst = 0.0
        for case in range(60):
            d, K = int(g.integers(1, 30)), int(g.integers(1, 5))
            M, u, a = 10 ** g.uniform(-4, 4, d), g.normal(size=d), 1 - 10 ** g.uniform(-6, 0)
            u, eta, W, J = u / np.linalg.norm(u), 10 ** g.uniform(-4, 4), g.normal(size=(K, d)), g.normal(size=(K, d))
            Y = call(np.zeros((1, d)), [0], W, np.zeros((1, K)), J=J, lam=lam, M=M, u=u, a=a, eta=eta)[0].astype(np.longdouble)
            q = eta * (lam * M * Y + J)
            G = q - a * np.outer(q @ u, u) + Y - W
            worst = max(worst, float(np.abs(G).max() / (np.abs(W).max() + np.abs(q).max() + eta * np.abs(J).max())))
        law(f"inside: drift step, gradient of its problem, lam = {lam:g}", worst, 1e-12)


def states(prob, reads, cfg=None, seed=0):
    """The run with the loops watched: arrays after every call (and how many visits were made)."""
    lib, f, out = MOD.LIB, loops(), []

    class Spy:
        _handle = getattr(lib, "_handle", None)

        @staticmethod
        def visits(*v):
            f(*v)
            o = dict(zip(NAMES, v))
            n, d, K = o["n"], o["d"], o["K"]
            view = lambda q, s, t=np.float64: np.ctypeslib.as_array((np.ctypeslib.as_ctypes_type(t) * int(np.prod(s))).from_address(o[q])).reshape(s).copy()   # noqa: E731
            o.update(X=view("X", (n, d)), Xp=view("Xp", (n, d)), x2=view("x2", (n,)), M=view("M", (d,)), u=view("u", (d,)), W=view("W", (K, d)), J=view("J", (K, d)), tab=view("tab", (n, K)), A=view("A", (K, d)), L=view("L", (n,)),
                     vis=view("vis", (n,)), rows=view("order", (o["pos"] + o["cnt"],), np.int64)[o["pos"]:])
            out.append(o)
    MOD.LIB = Spy
    try:
        seen = go(prob, reads, cfg, seed)
    finally:
        MOD.LIB = lib
    return out, seen


def inside_tables():
    """J = (1/n) sum r_i x_i' after any number of visits; r_i + e_y is a law of probability; visits charged = visits made; every row once in the first pass."""
    for K in (2, 4):
        p = synth(230, 6, K)
        S, seen = states(p, 12)
        y1 = np.eye(p.K)[p._y][:, 1:] if K == 2 else np.eye(p.K)[p._y]
        met = np.cumsum([s["cnt"] for s in S])
        law(f"inside: J is the mean of the last gradients, K = {K}", max(np.abs(s["J"] - s["tab"].T @ s["X"] / p.n).max() / (np.abs(s["tab"]).T @ np.abs(s["X"]) / p.n).max() for s in S), 1e-12)
        been = np.zeros(p.n, bool)
        worst = 0.0
        for s in S:
            been[s["rows"]] = True
            q = (s["tab"] + y1)[been]
            worst = max(worst, -q.min(), q.max() - 1, np.abs(q.sum(1) - 1).max() if K > 2 else 0, np.abs(s["tab"][~been]).max() if not been.all() else 0)
        law(f"inside: rows of the table are probabilities - e_y, K = {K}", worst, 1e-12)
        law(f"inside: visits charged - visits made, K = {K}", np.abs(met - [s[0] for s in seen]).max(), 0)
        cut = [i for i, s in enumerate(S) if s["pos"] == 0] + [len(S)]
        made = [(np.bincount(np.concatenate([s["rows"] for s in S[a:b]]), minlength=p.n), S[a]["vis"]) for a, b in zip(cut, cut[1:])][1:-1]
        law(f"inside: visits of a row in a pass against v_i, K = {K}", max(np.abs(c - v).max() for c, v in made), 1)
        law(f"inside: rows without a visit in two passes that follow, K = {K}", max(((a[0] + b[0]) == 0).sum() for a, b in zip(made, made[1:])), 0)
        first = np.concatenate([s["rows"] for s, m in zip(S, met) if m <= p.n])
        law(f"inside: first pass = every row once, K = {K}", float(len(first) != p.n or len(set(first.tolist())) != p.n), 0)


def inside_fixed_point():
    """W = W*, r_i = r_i*, J = -lam W*: nothing moves, whatever the step, the block, the visits, the metric."""
    g, worst = np.random.default_rng(3), 0.0
    for K in (2, 3):
        p = synth(60, 5, K)
        W = minimum(p)[0]
        r = core.residual_rows(p._X @ W.T, p._y)
        for case in range(30):
            D, u, a = 10 ** g.uniform(-1, 1, p.d), g.normal(size=p.d), g.uniform(0, 0.99)
            Ws, X = (W / D)[-1:] if K == 2 else W / D, p._X * D
            R = r[:, -1:] if K == 2 else r
            new = call(X, p._y, Ws, R, J=R.T @ X / p.n, lam=p.lam, M=D ** 2, u=u / np.linalg.norm(u), a=a, order=g.permutation(np.repeat(np.arange(60), 2)), vis=g.uniform(0.5, 5, 60), eta=10 ** g.uniform(-3, 1), B=int(g.integers(1, 12)), beta=g.uniform(1, 4))
            worst = max(worst, np.abs(new[0] - Ws).max() / np.abs(Ws).max(), np.abs(new[2] - R).max())
    law("inside: the minimizer is a fixed point", worst, 1e-9)


def inside_two_forms():
    """Two classes, one row of W kept or both: same iterates, table, curvature; the sums are twice as large with both rows."""
    p, g = synth(80, 5, 2), np.random.default_rng(4)
    o = dict(lam=p.lam, u=np.ones(5) / 5 ** 0.5, a=0.7, order=g.permutation(np.repeat(np.arange(80), 3)), vis=g.uniform(0.5, 5, 80), eta=0.3, B=8, beta=1.5)
    W1, J1, r1, A1, L1, s1 = call(p._X, p._y, np.zeros((1, 5)), np.zeros((80, 1)), **o)
    W2, J2, r2, A2, L2, s2 = call(p._X, p._y, np.zeros((2, 5)), np.zeros((80, 2)), **o)
    law("inside: K = 2, one row or two rows of W", max(np.abs(np.vstack([-a, a]) - b).max() / np.abs(b).max() for a, b in ((W1, W2), (J1, J2), (A1, A2))), 1e-11)
    law("inside: K = 2, one row or two: table, curvatures, sums", max(np.abs(np.hstack([-r1, r1]) - r2).max(), np.abs(L1 - L2).max() / L1.max(), np.abs(s1[:3] * 2 / s2[:3] - 1).max(), abs(s1[3] / s2[3] - 1)), 1e-6)


def inside_one_row():
    """Blocks of one: Point-SAGA with its own step per row, written here in five lines (P = I - a u u', M = 1)."""
    p, g = synth(50, 4, 3), np.random.default_rng(5)
    X, n, K, lam, eta, a, u = p._X, p.n, p.K, 0.02, 0.2, 0.6, np.ones(4) / 2
    P, vis, order = np.eye(4) - a * np.outer(u, u), g.uniform(0.5, 4, 50), g.integers(0, 50, 200)
    W, r = np.zeros((K, 4)), np.zeros((n, K))
    for i in order:
        Y = np.linalg.solve(np.eye(4) + eta * lam * P, (W - eta * (r.T @ X / n) @ P).T).T
        new = exact_row(Y @ X[i], r[i], p._y[i], eta / vis[i] * (X[i] @ P @ X[i]))
        W, r[i] = Y - eta / vis[i] * np.outer(new - r[i], X[i]) @ P, new
    out = call(X, p._y, np.zeros((K, 4)), np.zeros((n, K)), lam=lam, u=u, a=a, order=order, vis=vis, eta=eta, B=1)
    law("inside: blocks of one = Point-SAGA with one step per row", max(np.abs(out[0] - W).max() / np.abs(W).max(), np.abs(out[2] - r).max()), 1e-10)


# ------------------------------------------------------------------ plain: the whole run against the rules
def plain_same_run():
    if getattr(MOD, "STREAM", "reference") != "reference":
        return print("----  plain: not made, the module draws its own random numbers")
    p = synth(300, 5, 2 if able(2) else 3)
    a = go(p, 1.6)
    e = {q: apart(a, plain(p, 1.6, switches=q)) for q in itertools.product((0, 1), (0, 1), (0, 1, 2))}
    q = min(e, key=e.get)
    print(f"      switches (first, cut, look) of the module: {q if e[q] < 1e-8 else 'none fits'}; differences: " + ", ".join(f"{''.join(map(str, k))} {v:.0e}" for k, v in e.items()))
    made = [s[0] for s in plain(p, 1.6, switches=q)]
    law("plain: visits made and not counted, largest number", max(min([k for k in made if k >= s[0]], default=0) - s[0] for s in a) if e[q] < 1e-8 else 0, 0)
    law("plain: rows looked at again after the first pass, not charged", p.n if q[2] == 1 and e[q] < 1e-8 and a[-1][1] <= 64 else 0, 0, "switch look = 1: the norms of all rows in the last metric")
    for n, d, K, B, reads, seed in ((300, 5, 2, 8, 4, 0), (163, 7, 2, 8, 6, 1), (210, 4, 4, 8, 4, 0), (90, 3, 3, 1, 5, 2), (101, 4, 2, 5, 5, 3), (6, 2, 2, 8, 9, 4)):
        if not able(K) or (B != 8 and "B" not in getattr(MOD, "DEF", {"B": 8})):      # a module without the option B: blocks of 8 only
            continue
        p = synth(n, d, K, seed)
        law(f"plain: same run, n {n} d {d} K {K} B {B}, {reads} reads", apart(go(p, reads, {"B": B} if B != 8 else {}, seed), plain(p, reads, B, seed, q)), 1e-8)


# ------------------------------------------------------------------ outside: any module
def outside_minimum():
    for K, lam in ((2, None), (4, None), (3, 1e-4)):
        if not able(K):
            continue
        p = synth(200, 4, K, lam=lam)
        W, f = minimum(p)
        a = go(p, 60 if lam is None else 200)[-1][2]
        a = a - a.mean(0)
        law(f"outside: {60 if lam is None else 200} reads reach the minimizer, K = {K}, lam n = {p.lam * p.n:g}: gap", (p.objective(a) - f) / (p.f0 - f), 1e-9, f"distance {np.abs(a - W).max() / np.abs(W).max():.1g}", loose=False)


def outside_symmetries():
    g = np.random.default_rng(6)
    for K in filter(able, (2, 4)):
        p = synth(260, 6, K)
        a, c, k = go(p, 5), g.permutation(p.d), np.roll(np.arange(K), 1)
        law(f"outside: columns permuted, K = {K}", apart(go(problem(p._X[:, c], p._y, p.lam), 5), a, lambda W: W[:, np.argsort(c)]), 1e-9)
        law(f"outside: classes permuted, K = {K}", apart(go(problem(p._X, k[p._y], p.lam), 5), a, lambda W: W[k]), 1e-9)
        f = 1e3
        law(f"outside: all columns times 1000, ridge times 1e6, K = {K}", apart(go(problem(p._X * f, p._y, p.lam * f * f), 5), a, lambda W: W * f), 1e-9)
        law(f"outside: same seed, same run, K = {K}", apart(go(p, 5), a), 0)
    if able(3) and "prior" in getattr(MOD, "DEF", {}):            # columns times factors of their own: exact only without ridge and without the 200 virtual rows (their mean mixes the units of the columns)
        p = synth(260, 6, 3, lam=1e-13)
        f = 10 ** g.uniform(-2, 2, 6)
        q = problem(p._X * f, p._y, 1e-13 * f.min() ** 2)
        law("outside: own factor per column (no virtual row, ridge ~ 0)", apart(go(q, 4, {"prior": 0.0}), go(problem(p._X, p._y, 1e-13 * f.min() ** 2), 4, {"prior": 0.0}), lambda W: W * f), 1e-6)
        law("outside: own factor per column (rules as they are): not a law", apart(go(q, 4), go(p, 4), lambda W: W * f), None)


def outside_no_peeking():
    """The point given after c charged visits may depend on c rows at most: every row is changed in turn, and the points that move are counted. No knowledge of the order is needed."""
    g = np.random.default_rng(7)
    for K in filter(able, (2, 3)):
        p = synth(400, 5, K)
        base = [s for s in go(p, 0.5) if s[0] + s[1] < p.n]
        moved = np.zeros(len(base))
        for i in range(p.n):
            X, y = p._X.copy(), p._y.copy()
            X[i], y[i] = X[i] * g.uniform(1.2, 1.5, p.d), (y[i] + 1) % K
            q = go(problem(X, y, p.lam), 0.5)
            moved += [not np.array_equal(a[2], b[2]) for a, b in zip(q, base)]
        late = int(np.argmax([m - s[0] - s[1] for m, s in zip(moved, base)]))
        law(f"outside: rows that act before they are charged, K = {K}", max(0, moved[late] - base[late][0] - base[late][1]), 0, f"{int(moved[0])} rows act on the first point, {base[0][0]:.0f} + {base[0][1]:.0f} are charged")


def outside_grid():
    """The run must not depend on where it is evaluated."""
    p = synth(500, 5, 3 if able(3) else 2)
    a, b = go(p, 4), go(p, 4, grid=[1.0, 2.0, 3.5])                       # the second list is part of the first one
    law("outside: difference between two lists of evaluation points", apart(b, a), 1e-12, "inf: not the same chunks")


def outside_hard_data():
    """Data without any regularity: finite at every point and the minimum reached."""
    g = np.random.default_rng(8)
    N = lambda *s: g.normal(size=s)                                      # noqa: E731
    lab = lambda n, K: np.concatenate([np.arange(K), g.integers(0, K, n - K)]) if n >= K else np.arange(n)     # noqa: E731
    X = N(300, 4)
    c = X[:, :1]
    cases = {"on a line": (c * [[1, 2, -3]], 3), "on a line, all the same side": (np.abs(c) * [[1, 2, 3]] + 5 * np.array([[1, 2, 3]]), 2), "one column": (c, 2), "duplicate rows": (np.repeat(X[:10], 30, 0), 3),
             "all rows the same": (np.ones((300, 3)), 2), "rows of zeros": (X * (np.arange(300) % 3 > 0)[:, None], 3), "columns of zeros": (np.hstack([X, np.zeros((300, 3))]), 2), "constant columns": (np.hstack([X, 7 * np.ones((300, 2))]), 3),
             "columns 1e-6 to 1e6": (N(300, 5) * 10.0 ** np.array([-6, -3, 0, 3, 6]), 2), "one huge row": (np.vstack([1e4 * N(1, 4), X]), 3), "one row per class": (N(12, 5), 12), "0/1 columns, rare": ((g.random((300, 20)) < 0.02) * 1.0, 2)}
    cases.update({f"n = {n}": (N(n, 3), min(n, 3) if n > 1 else 2) for n in (1, 2, 3, 4, 5, 7, 9)})
    cases.update({"nearly all rows zero": (X * (np.arange(300) % 50 == 0)[:, None], 2), "5 rows of 1500 not zero": (np.vstack([N(5, 4), np.zeros((1495, 4))]), 2)})
    bad = []
    for name, (X, K) in cases.items():
        for ridge in (1.0, 1e-2):
            y = lab(len(X), K)
            p = problem(X, y, ridge / len(X), K=K)
            if not able(p.K):
                continue
            f = minimum(p)[1]
            s = go(p, 100)
            s = s[::7] + s[-1:]
            G = [(p.objective(a[2]) - f) / max(p.f0 - f, 1e-12) if np.isfinite(a[2]).all() else np.inf for a in s]
            r = next((a[0] / p.n for a, v in zip(s, G) if v <= 1e-6), np.inf)
            if ridge == 1.0:
                law(f"outside: {name}: gap after 100 reads", G[-1], 1e-6, f"1e-6 at read {r:.3g}, highest gap {max(G):.2g}", loose=False)
            elif not G[-1] <= 1e-6:
                bad.append(f"{name} {G[-1]:.1g}")
    law("outside: the same with a ridge 100 times smaller: not at 1e-6", len(bad), None, "; ".join(bad))


def outside_timing_entry():
    """timing_entry(problem, cfg, seed, targets[, budget]) -> [[passes, seconds, gap], ...], if the module has it: the gaps are those of run at the same visits, the seconds increase."""
    f = getattr(MOD, "timing_entry", None)
    if f is None:
        return print("----  outside_timing_entry: the module has none")
    for K in filter(able, (2, 4)):
        p = synth(1000, 6, K)
        p.set_reference(minimum(p)[1], 0.0)
        cfg = dict(MOD.SPEC["default"](p)) if hasattr(MOD, "SPEC") else {}
        P = f(p, cfg, 0, (1e-2, 1e-3, 1e-6), **({"budget": 40} if "budget" in inspect.signature(f).parameters else {}))
        a = {round(s[0] + e): p.objective(s[2]) for s in go(p, 41) for e in (0, s[1])}        # passes counted with or without the rows read in advance
        d = [abs(a[round(q[0] * p.n)] - p.fref - q[2] * (p.f0 - p.fref)) / (p.f0 - p.fref) if round(q[0] * p.n) in a else np.inf for q in P if 0 < q[0] <= 40]
        law(f"outside: timing_entry gives the gaps of run, K = {K}", max(d), 1e-7, f"{len(d)} points, last gap {P[-1][2]:.1e}, {1e3 * P[-1][1]:.3g} ms")
        law(f"outside: timing_entry, seconds that go back, K = {K}", max([a[1] - b[1] for a, b in zip(P, P[1:])] + [0]), 0)


TESTS = [inside_row_equation, inside_drift, inside_tables, inside_fixed_point, inside_two_forms, inside_one_row, plain_same_run, outside_minimum, outside_symmetries, outside_no_peeking, outside_grid, outside_hard_data, outside_timing_entry]


def main():
    global MOD
    if len(sys.argv) < 2:
        return print(__doc__)
    name = Path(sys.argv[1])
    sys.path.insert(0, str(name.resolve().parent) if name.suffix == ".py" else os.getcwd())
    MOD, t0 = importlib.import_module(name.stem if name.suffix == ".py" else sys.argv[1]), time.time()
    for f in TESTS:
        if len(sys.argv) > 2 and not any(a in f.__name__ for a in sys.argv[2:]):
            continue
        if f.__name__.startswith("inside") and loops() is None:
            print(f"----  {f.__name__}: not made, the module has no loops with the arguments of psa_ref.c")
            continue
        t1 = time.time()
        f()
        print(f"      ({f.__name__}: {time.time() - t1:.1f} s)")
    lost = [a for a, ok in OUT if not ok]
    print(f"{len(OUT) - len(lost)} of {len(OUT)} lines good, {time.time() - t0:.0f} s" + ("; FAILED: " + "; ".join(lost) if lost else ""))
    sys.exit(1 if lost else 0)


if __name__ == "__main__":
    main()
