#!/usr/bin/env python3
"""Checks of the section "The measured curvature, and which slope it allows" (paper/adam/report/theory/r10_measured.tex, labels gm-).
    python3 check_measured.py                      the proved statements, one line each (about 20 s, one process)
    python3 check_measured.py --run [--seeds 16] [--workers 8]
                                                   the runs quoted as numerical in the section (16 configurations, about a
                                                   minute of one core in all; the start of the workers is by fork)
    python3 check_measured.py --trace [--workers 8]
                                                   how late a run enters the region of Theorem gm-local (12 runs of 400 passes)
"ok" means that the inequality held on every instance drawn; means over the row drawn, or over all sequences of rows, are
exact (enumeration), nothing is sampled. "n" marks a number that is quoted as numerical. numpy only.
The runs are an idealized form of the rules: two classes, no metric, one row at a time, independent draws (or a random
order), table filled by a first pass of plain implicit steps, then eta = c T / Lbar with the measured curvatures, visits of
rule 4 with its floor, no average. "R1" and "R2" are the pairs (slope, floor) = (1/4, 1/2) and (1/3, 1/4) with a full own step.
Second reading, 25 December 2026: lines "after the cap", "linear rate", "final own step" and the finer grid of "early passes".
"""
import math, sys, time
import numpy as np

T0 = time.time()
FAILS = []


def line(name, ok, detail):
    print("%-4s %s: %s" % ("ok" if ok else "FAIL", name, detail))
    if not ok:
        FAILS.append(name)


def sig(t):
    return 1.0 / (1.0 + math.exp(-t)) if t >= 0 else math.exp(t) / (1.0 + math.exp(t))


def d1(s):          # phi'(s) for phi(s) = log(1 + exp(-s))
    return -sig(-s)


def d2(s):          # phi''(s)
    return sig(s) * sig(-s)


def secant(s, s0):  # mean of phi'' between the two scores; the difference is taken on the side where it does not cancel
    if abs(s - s0) < 1e-9:
        return d2(0.5 * (s + s0))
    return ((sig(s) - sig(s0)) if s + s0 < 0 else (sig(-s0) - sig(-s))) / (s - s0)


def down(x):          # what is allowed is quoted rounded down
    return math.floor(100 * x + 1e-9) / 100


def up(x):            # what is excluded is quoted rounded up
    return math.ceil(100 * x - 1e-9) / 100


def psi(D):
    return (math.exp(D) - 1.0) / D if D > 1e-12 else 1.0


def inv(f, y, lo=1e-9, hi=40.0):
    """Largest D with f(D) <= y for an increasing f (0 if there is none)."""
    if f(lo) > y:
        return 0.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) <= y else (lo, mid)
    return lo


def vis(t, ell, vmin):
    """Visits of rule 4 at the clock t, with the floor vmin."""
    return np.maximum(vmin, 1 / (2 * t) + np.sqrt(1 / (4 * t * t) + ell))


def prox_score(c0, u):
    """Solve s + u phi'(s) = c0 (increasing function, root in [c0, c0 + u]); Newton kept inside the bracket."""
    lo, hi = c0, c0 + u
    s = c0 if c0 > 0 else min(hi, max(lo, 0.0))
    for _ in range(200):
        e = sig(-s)
        f = s - u * e - c0
        if f > 0:
            hi = s
        else:
            lo = s
        sn = s - f / (1.0 + u * e * (1.0 - e))
        if not (lo <= sn <= hi):
            sn = 0.5 * (lo + hi)
        if abs(sn - s) <= 1e-10 * (1 + abs(s)) or hi - lo <= 1e-15 * (1 + abs(s)):     # quadratic: sn is exact to rounding
            return sn
        s = sn
    return s


class Prob:
    """F(x) = (1/n) sum_i phi(a_i.x) + x'Gx/2, labels in the rows; minimizer by Newton. Variant (E): G = lam I. Variant (D): any
    G >= mu I, which is the case of a metric P after the change of variables of Theorem gs-B (G = lam P)."""

    def __init__(self, rng, n, d, lam, mode="E", well=False):
        self.mode, self.lam, self.n, self.d = mode, lam, n, d
        while True:
            A = rng.standard_normal((n, d)) * rng.uniform(0.5, 2.0, size=n)[:, None]
            Q = np.linalg.qr(rng.standard_normal((d, d)))[0]
            G = lam * (np.eye(d) if mode == "E" else (Q * rng.uniform(1.0, 6.0, size=d)) @ Q.T)
            x, good = np.zeros(d), False
            for _ in range(100):
                p = 1.0 / (1.0 + np.exp(np.clip(A @ x, -500, 500)))
                g = -(A.T @ p) / n + G @ x
                H = (A.T * (p * (1 - p))) @ A / n + G
                if np.linalg.norm(g) < 1e-14:
                    good = True
                    break
                if np.linalg.cond(H) > 1e10 or np.linalg.norm(x) > 30:
                    break
                x = x - np.linalg.solve(H, g)
            if good and (not well or (np.linalg.norm(x) < 6 and min(d2(t) for t in A @ x) > 1e-2)):
                break
        self.A, self.G, self.xs = A, G, x
        self.mu = float(np.linalg.eigvalsh(G)[0]) if lam > 0 else 0.0
        self.ss = A @ x
        self.rs = np.array([d1(t) for t in self.ss])
        self.na2 = (A * A).sum(1)

    def rho(self, eta):
        """The smallest factor allowed; any number between it and one is allowed too."""
        return (1 - eta * self.lam) ** 2 if self.mode == "E" else 1.0 / (1 + 2 * eta * self.mu)

    def state(self, rng, scale):
        return self.xs + scale * rng.standard_normal(self.d), self.ss + 2 * scale * rng.standard_normal(self.n)

    def visit(self, x, s, j, eta, gam_j):
        """Drift, then implicit step of row j with own step gam_j. Returns x+ and the new score of the entry."""
        r = np.array([d1(t) for t in s])
        gbar = r @ self.A / self.n
        v = x - eta * (gbar + self.lam * x) if self.mode == "E" else np.linalg.solve(np.eye(self.d) + eta * self.G, x - eta * gbar)
        u = gam_j * self.na2[j]
        sj = prox_score(self.A[j] @ v + u * r[j], u)
        return v + gam_j * (r[j] - d1(sj)) * self.A[j], sj

    def parts(self, x, s):
        """|e|^2, the vector |d_i|^2 and the secant curvature of every entry."""
        dr = np.array([d1(t) for t in s]) - self.rs
        sec = self.na2 * np.array([secant(a, b) for a, b in zip(s, self.ss)])
        return float(np.sum((x - self.xs) ** 2)), self.na2 * dr ** 2, sec

    def measured(self, s):
        return self.na2 * np.array([d2(t) for t in s])


RNG0 = np.random.default_rng(5)
SHAPES = [(2, 1, 0.0), (3, 2, 0.0), (4, 2, 0.0), (5, 1, 0.0), (6, 3, 0.0), (2, 1, 0.3), (3, 2, 0.05), (4, 2, 0.01), (5, 3, 0.03), (6, 2, 0.02)]
POOL = [Prob(RNG0, n + 1, d, lam, mode) for (n, d, lam) in SHAPES for mode in ("E", "D")]


def root(c2, c1, B):
    """Largest g >= 0 with c2 g^2 + c1 g <= B (vectors)."""
    return 2 * B / (c1 + np.sqrt(c1 * c1 + 4 * c2 * B))


# ---------------------------------------------------------------------------------------------------------------
# The runs (numerical statements of the section); used only with --run
# ---------------------------------------------------------------------------------------------------------------
def x_make(seed, n=300, d=20, sep=False):
    r = np.random.default_rng(1000 + seed)
    A = r.standard_normal((n, d)) * np.exp(0.7 * r.standard_normal(n))[:, None] / math.sqrt(d)
    w = r.standard_normal(d)
    w *= 3 / np.linalg.norm(w)
    y = np.sign(A @ w + (0.0 if sep else 1.0) * r.standard_normal(n))
    y[y == 0] = 1
    return A * y[:, None]


def x_F(A, lam, x):
    return float(np.mean(np.logaddexp(0, -(A @ x))) + lam / 2 * x @ x)


def x_solve(A, lam):
    n, d = A.shape
    x = np.zeros(d)
    for _ in range(300):
        s = A @ x
        p = 1 / (1 + np.exp(np.clip(s, -500, 500)))
        g = -(A.T @ p) / n + lam * x
        H = (A.T * (p * (1 - p))) @ A / n + lam * np.eye(d)
        if np.linalg.norm(g) < 1e-13:
            break
        dx = np.linalg.solve(H, g)
        t, f0 = 1.0, x_F(A, lam, x)
        while x_F(A, lam, x - t * dx) > f0 - 1e-4 * t * (g @ dx) and t > 1e-9:
            t /= 2
        x = x - t * dx
    return x


def x_run(args):
    """One run of the idealized rule. ratio = (secant curvature of a new entry) / (measured number in use for its row); c * ratio is
    the slope in valid units. Dc = psi^-1(1/c). The run stops when the visits after the first pass reach budget * n. Returns F - F*
    after 12 n visits and at the end (interpolated in logarithm between pass ends); largest ratio in passes <= 8 and > 8; share of
    new entries with c * ratio > 1, same passes; share with |s - s*| > Dc, same passes; share of the pass ends where the potential
    with the exact secant weights rose; share of rows that violate (GP) with the exact secant curvature at passes 3, 4-7, > 8;
    number of passes."""
    seed, lam, c, vmin, mode, qwrong, Tw, sep, fit, fall, budget = args
    A = x_make(seed, sep=sep)
    n, d = A.shape
    xs = x_solve(A, lam)
    r = np.random.default_rng(seed)
    na2 = (A * A).sum(1)
    ss = A @ xs
    rs = np.array([d1(t) for t in ss])
    Fs, Dc = x_F(A, lam, xs), inv(psi, 1.0 / c)
    x, res, sc, gbar = np.zeros(d), np.zeros(n), np.zeros(n), np.zeros(d)
    eta = 1.0 / na2.mean()                                # first pass: plain implicit steps, table being filled
    for j in r.permutation(n):
        s = prox_score(A[j] @ x, eta * na2[j])
        rn = d1(s)
        x = x - eta * rn * A[j]
        gbar += (rn - res[j]) * A[j] / n
        res[j], sc[j] = rn, s
    logs, phis, viol, T, total = [(0.0, math.log(x_F(A, lam, x) - Fs))], [], {}, 1, 0
    big, cnt = [0.0, 0.0], np.zeros((2, 3))
    gam_old, Luse = None, None
    while total < budget * n:
        T += 1
        Lh = na2 * (-res) * (1 + res) / (qwrong if T <= Tw else 1.0)     # curvature measured at the last visit of every row
        Luse = Lh if Luse is None or fall is None else np.maximum(Lh, math.exp(-fall / T) * Luse)
        Lbar = Luse.mean()
        v = np.minimum(50.0, vis(T, Luse / Lbar, vmin))
        V = v.sum()
        p, N = v / V, int(round(V))
        eta = c * T / Lbar
        if lam > 0:
            eta = min(eta, 1 / math.sqrt(n * lam * Lbar))
        gam, etad = eta / v, eta * n / V
        if fit:                                           # fitted own step of R2; the drift keeps eta
            y = gam * Luse
            gam = gam * (3 + y) / (6 + y)
        if gam_old is not None:
            lsec = na2 * np.array([secant(a, b) for a, b in zip(sc, ss)])
            viol[T] = float(np.mean(lsec * (gam ** 2 - gam_old ** 2) > 2 * (gam_old - (1 - p) ** N * gam)))
        if mode == "iid":
            draws = r.choice(n, size=N, p=p)
        else:
            draws = r.permutation(np.repeat(np.arange(n), np.floor(v + r.uniform(size=n)).astype(int)))
        w, total = 0 if T <= 8 else 1, total + len(draws)
        for j in draws:
            vpt = x - etad * (gbar + lam * x)
            u = gam[j] * na2[j]
            s = prox_score(A[j] @ vpt + u * res[j], u)
            rn = d1(s)
            x = vpt + gam[j] * (res[j] - rn) * A[j]
            gbar += (rn - res[j]) * A[j] / n
            res[j], sc[j] = rn, s
            ratio = na2[j] * secant(s, ss[j]) / max(Luse[j], 1e-300)
            big[w] = max(big[w], ratio)
            cnt[w] += (c * ratio > 1.0, abs(s - ss[j]) > Dc, 1)
        gam_old = gam.copy()
        dr = res - rs
        phis.append(float(np.sum((x - xs) ** 2) + np.sum(gam ** 2 * na2 * dr ** 2 + 2 * gam * (sc - ss) * dr)))
        logs.append((total / n, math.log(max(x_F(A, lam, x) - Fs, 1e-300))))
    ups = np.mean([b > a for a, b in zip(phis[:-1], phis[1:])])
    gap = np.exp(np.interp([12.0, budget], *zip(*logs)))
    sh = cnt[:, :2] / cnt[:, 2:]
    return (gap[0], gap[1], big[0], big[1], sh[0, 0], sh[1, 0], sh[0, 1], sh[1, 1], ups, viol[3],
            float(np.mean([viol[k] for k in range(4, 8)])), float(np.mean([viol[k] for k in viol if k >= 9])), T - 1)


def experiment(seeds, workers):
    th = 1 / 3
    #        name                                     lam   c     vmin  draws  q  Tw  sep    fit    fall
    confs = [("slope 1/4, floor 1/2 (R1)", 1e-7, 0.25, 0.5, "iid", 1., 0, False, False, None),
             ("slope 1/3, floor 1/2", 1e-7, th, 0.5, "iid", 1., 0, False, False, None),
             ("slope 1/3, floor 1/4 (R2)", 1e-7, th, 0.25, "iid", 1., 0, False, False, None),
             ("slope 1/2, floor 1/4", 1e-7, 0.5, 0.25, "iid", 1., 0, False, False, None),
             ("slope 1, floor 1/4", 1e-7, 1.0, 0.25, "iid", 1., 0, False, False, None),
             ("R1, fitted own step", 1e-7, 0.25, 0.5, "iid", 1., 0, False, True, None),
             ("R2, fitted own step", 1e-7, th, 0.25, "iid", 1., 0, False, True, None),
             ("R1, random order", 1e-7, 0.25, 0.5, "perm", 1., 0, False, False, None),
             ("R2, random order", 1e-7, th, 0.25, "perm", 1., 0, False, False, None),
             ("R1, random order, fitted own step", 1e-7, 0.25, 0.5, "perm", 1., 0, False, True, None),
             ("R2, random order, fitted own step", 1e-7, th, 0.25, "perm", 1., 0, False, True, None),
             ("R2, numbers fall by e^(-1/T) at most", 1e-7, th, 0.25, "iid", 1., 0, False, False, 1.0),
             ("R1, curvatures / 10 in passes 2-6", 1e-7, 0.25, 0.5, "iid", 10., 6, False, False, None),
             ("R2, curvatures / 10 in passes 2-6", 1e-7, th, 0.25, "iid", 10., 6, False, False, None),
             ("R2, curvatures / 100 in passes 2-6", 1e-7, th, 0.25, "iid", 100., 6, False, False, None),
             ("R2, separable set, lam = 1e-6", 1e-6, th, 0.25, "iid", 1., 0, True, False, None)]
    jobs = [(s,) + cf[1:] + (30,) for cf in confs for s in range(seeds)]
    if workers > 1:
        import multiprocessing
        with multiprocessing.get_context("fork").Pool(workers) as pool:      # python 3.14 no longer forks by default
            res = pool.map(x_run, jobs, chunksize=1)
    else:
        res = [x_run(j) for j in jobs]
    print("runs: n = 300 rows, d = 20, two classes, 30 n visits after the first pass; %d seeds (data and draws); median [min, max]" % seeds)
    for i, conf in enumerate(confs):
        R = np.array(res[i * seeds:(i + 1) * seeds])
        def f(k, s=1.0, fm="%.2g"):
            c_ = s * R[:, k]
            return (fm + " [" + fm + ", " + fm + "]") % (np.median(c_), c_.min(), c_.max())
        print("n    %-38s F-F* after 12 n visits: %s, after 30 n: %s (%s passes) | secant/number in use, largest: passes 2-8 %s, later %s | new entries above slope one (%%): "
              "%s, later %s | new entries with |s-s*| > %.2f (%%): %s, later %s | potential rose at %s %% of the pass ends | (GP) fails, exact secant (%% of rows): "
              "pass 3 %s, passes 4-7 %s, later %s" % (conf[0], f(0), f(1), f(12, 1, "%.0f"), f(2), f(3), f(4, 100), f(5, 100), inv(psi, 1 / conf[2]), f(6, 100), f(7, 100), f(8, 100),
                                                    f(9, 100), f(10, 100), f(11, 100)))


def x_trace(args):
    """Phi / eps_D (D = .03) and F - F* at the start of some passes: the rule of the theorem (J = 1, independent draws, at least sum v_j of
    them, its own measured numbers), with the cap m = lam or without it, on the data of the runs."""
    seed, c, vmin, cap, passes = args
    A, lam, D = x_make(seed), 1e-7, 0.03
    xs, (n, d) = x_solve(A, lam), A.shape
    na2, ss, Fs = (A * A).sum(1), A @ xs, x_F(A, lam, xs)
    r, x, res, sc = np.random.default_rng(seed), np.zeros(d), np.zeros(n), np.zeros(n)
    f = lambda u: np.where(u >= 0, 1 / (1 + np.exp(-np.abs(u))), np.exp(-np.abs(u)) / (1 + np.exp(-np.abs(u))))
    for j in r.permutation(n):
        s = prox_score(float(A[j] @ x), na2[j] / na2.mean())
        res[j], sc[j] = d1(s), s
        x = x - res[j] * A[j] / na2.mean()
    gb, eD, out, first = res @ A / n, D * D / (3 * na2.max()), [], None
    for t in range(2, passes + 1):
        Lh = na2 * (-res) * (1 + res)
        Lb, v = Lh.mean(), vis(t, Lh / Lh.mean(), vmin)
        V = v.sum()
        g = min(c * t / Lb, 1 / math.sqrt(n * lam * Lb) if cap else 1e300) / v
        etad, N = g[0] * v[0] * n / V, math.ceil(V)
        W = g ** 2 + np.exp(N * np.log1p(-v / V)) * 2 * g / (psi(D) * Lh)
        drs = np.where(sc + ss < 0, f(sc) - f(ss), f(-ss) - f(-sc))
        Phi, gap = float((x - xs) @ (x - xs) + (W * na2) @ drs ** 2), x_F(A, lam, x) - Fs
        if first is None and Phi <= eD:
            first = (t, gap)
        if t in (10, 34, 100, 400):
            out.append((t, Phi / eD, gap))
        for j in r.choice(n, size=N, p=v / V):
            w = x - etad * (gb + lam * x)
            u = g[j] * na2[j]
            s = prox_score(float(A[j] @ w + u * res[j]), u)
            rn = d1(s)
            x = w + g[j] * (res[j] - rn) * A[j]
            gb = gb + (rn - res[j]) * A[j] / n
            res[j], sc[j] = rn, s
    return out, first


def orth(v, kappa, J, N=2000, passes=40, T0_=2):
    """Orthogonal least-squares rows (one coordinate, L = 1), a row visited v times per pass of N steps, own step
    u = kappa (T v - 1) raised J times per pass: exact mean of g^2 after the passes."""
    def lift(a, b, c, d):
        return np.array([[a * a, 2 * a * b, b * b], [a * c, a * d + b * c, b * d], [c * c, 2 * c * d, d * d]])
    p, m = v / N, np.ones(3)
    for T in range(T0_, T0_ + passes):
        for j in range(J):
            u = kappa * ((T + j / J) * v - 1)
            al, be = 1 / (1 + u), u * (1 - p) / (1 + u)
            m = np.linalg.matrix_power(p * lift(al, be, al, be) + (1 - p) * lift(1.0, -p * u, 0.0, 1.0), N // J) @ m
    return m[2]


if "--trace" in sys.argv:
    import multiprocessing
    Wk = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 1
    jobs = [(s, c, vm, cap, 400) for (c, vm) in ((0.25, 0.5), (1 / 3, 0.25)) for cap in (False, True) for s in range(3)]
    with multiprocessing.get_context("fork").Pool(Wk) as pool:
        for (s, c, vm, cap, _), (out, first) in zip(jobs, pool.imap(x_trace, jobs, chunksize=1)):
            print("n    %s, %s, seed %d: Phi/eps_D (F - F*) at pass  %s;  region first met at %s" % ("R2" if c > 0.3 else "R1", "cap" if cap else "no cap", s, ",  ".join("%d: %.0e (%.0e)" % o for o in out),
                  "pass %d, F - F* = %.0e" % first if first else "no pass up to 400"))
    print("%.1f s" % (time.time() - T0))
    sys.exit(0)
if "--run" in sys.argv:
    S = int(sys.argv[sys.argv.index("--seeds") + 1]) if "--seeds" in sys.argv else 16
    Wk = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 1
    experiment(S, Wk)
    for kappa in (0.25, 1 / 3, 1.0):
        a, b = orth(20, kappa, 1), orth(20, kappa, 500)
        print("n    orthogonal rows, a row visited 20 times a pass, qc = %.2f, exact E g^2 after 40 passes: step raised once a pass %.2e, 500 times %.2e, ratio %.2f" % (kappa, a, b, a / b))
    print("%.1f s" % (time.time() - T0))
    sys.exit(0)


# ---------------------------------------------------------------------------------------------------------------
# 1. Theorem gm-B(a): constants attached to the entries, growth condition (G) with the constant of the current entry
# ---------------------------------------------------------------------------------------------------------------
def largest_factor(P, gam, p, M2, eta, one, cap=3.0):
    """t <= cap and rho' such that the steps t*gam are allowed by (G) with rho' (= 1 when one is true); on the border when rho' = 1."""
    B = gam ** 2 + 2 * gam / M2
    t = min(cap, float(np.min(root(1.0, (1 - p) * 2 / M2, B) / gam)))
    if one or P.lam == 0:
        return (t if P.mode == "D" else min(t, 1 / max(eta * P.lam, 1e-300))), 1.0
    if P.mode == "E":
        t = min(t, 0.9 / (eta * P.lam))
    for _ in range(2):                                    # rho decreases with t: two passes give a feasible factor
        t = min(t, float(np.min(root(1.0, (1 - p) * 2 / M2, P.rho(t * eta) * B) / gam)))
    return t, P.rho(t * eta)


def check_entry_constants(rng, valid_factor, trials):
    worst = -1e300
    for it in range(trials):
        P = POOL[it % len(POOL)]
        x, s = P.state(rng, 10 ** rng.uniform(-1.5, 0.5))
        p = rng.dirichlet(3 * np.ones(P.n))
        eta = 10 ** rng.uniform(-1.5, 1.0)
        if P.lam > 0 and P.mode == "E":
            eta = min(eta, 0.5 / P.lam)
        gam, one = eta / (P.n * p), bool(rng.integers(2))
        rho = 1.0 if one else P.rho(eta)
        e2, d2v, sec = P.parts(x, s)
        M = sec * rng.uniform(1.0, 3.0, size=P.n)                       # constants of the entries present
        Phi = e2 + np.sum((gam ** 2 + (1 - p) * 2 * gam / M) / rho * d2v)        # divided by A_k
        mean = 0.0
        for j in range(P.n):
            xp, sj = P.visit(x, s, j, eta, gam[j])
            s2 = s.copy()
            s2[j] = sj
            e2p, d2p, sec2 = P.parts(xp, s2)
            M2 = M.copy()
            M2[j] = valid_factor * sec2[j] * (rng.uniform(1.0, 3.0) if valid_factor >= 1 else 1.0)
            t, r2 = largest_factor(P, gam, p, M2, eta, one)             # next drift step t*eta, chosen after the visit
            g2 = t * gam
            assert np.all(g2 ** 2 + (1 - p) * 2 * g2 / M2 <= r2 * (gam ** 2 + 2 * gam / M2) * (1 + 1e-9))
            mean += p[j] * (e2p + np.sum((g2 ** 2 + (1 - p) * 2 * g2 / M2) / r2 * d2p)) / rho     # A_{k+1} = A_k / rho
        worst = max(worst, (mean - Phi) / Phi)
    return worst


rng = np.random.default_rng(11)
w = check_entry_constants(rng, 1.0, 200)
line("gm-w, gm-B(a) entry constants", w <= 1e-9, "E_k Phi_{k+1} <= Phi_k with M_i >= secant of the entry, steps on the border of (G), any "
     "rho_k between the smallest one and 1; variants (E) and (D) with a ridge matrix; 200 states, largest relative excess %.1e" % w)
w2 = check_entry_constants(rng, 0.5, 200)
line("gm-w hypothesis (V) needed", w2 > 1e-6, "with constants half the secant curvature the potential increases in some states (relative excess %+.1e)" % w2)


def lemma_border(rng, valid_factor, trials):
    """Lemma gm-w with equality in (C1) and (C2), smallest rho_k, residual errors with zero mean gradient error: largest and smallest E_k Phi_{k+1}/Phi_k - 1."""
    r_ = []
    for it in range(trials):
        P = [Q_ for Q_ in POOL if Q_.mode == "E" or Q_.lam == 0][it % sum(Q_.mode == "E" or Q_.lam == 0 for Q_ in POOL)]
        null = np.linalg.svd(P.A.T)[2][P.d:]                            # combinations of the rows that vanish: d_bar = 0
        dr = rng.standard_normal(len(null)) @ null
        dr *= rng.uniform(0.1, 0.9) * np.min(np.where(dr > 0, -P.rs, 1 + P.rs) / np.maximum(np.abs(dr), 1e-12))
        res = P.rs + dr                                                 # residuals of the table, inside (-1, 0)
        s = np.log((1 + res) / -res)
        x, p = P.xs + 10 ** rng.uniform(-1.5, 0.7) * rng.standard_normal(P.d), rng.dirichlet(3 * np.ones(P.n))
        eta = 10 ** rng.uniform(-1.5, 1.5)
        if P.lam > 0:
            eta = min(eta, 0.9 / P.lam)
        gam, rho, Wn = eta / (P.n * p), P.rho(eta), 10 ** rng.uniform(-2, 2, P.n) * eta        # Wn: weights of the rows not drawn
        e2, d2v, _ = P.parts(x, s)
        Phi, mean = e2 + np.sum((p * gam ** 2 + (1 - p) * Wn) / rho * d2v), 0.0
        for j in range(P.n):
            xp, sj = P.visit(x, s, j, eta, gam[j])
            s2 = s.copy()
            s2[j] = sj
            e2p, d2p, sec2 = P.parts(xp, s2)
            W2 = Wn.copy()
            W2[j] = gam[j] ** 2 + 2 * gam[j] / (valid_factor * sec2[j])
            mean += p[j] * (e2p + np.sum(W2 * d2p)) / rho
        r_.append(mean / Phi - 1)
    return max(r_), min(r_)


b1_, b0_ = lemma_border(rng, 1.0, 150)
b2_, b3_ = lemma_border(rng, 0.98, 150)
line("gm-w is an identity on its border", max(abs(b1_), abs(b0_)) < 1e-8 and b3_ > 0, "M = secant curvature, equality in (C1), (C2), smallest rho_k, mean of the d_i zero, variant (E): E_k Phi_{k+1}/Phi_k - 1 within [%.0e, %.0e] on 150 states; "
     "with 0.98 of the secant curvature it is between %.0e and %.0e: hypothesis (V) cannot be weakened" % (b0_, b1_, b3_, b2_))


# ---------------------------------------------------------------------------------------------------------------
# 2. Theorem gm-B(b): steps constant during a stage; conditions (S) and (P)
# ---------------------------------------------------------------------------------------------------------------
def stage_weights(gam, p, rho, N, m, M):
    What = p * gam ** 2 / (rho - 1 + p)
    return What + ((1 - p) / rho) ** (N - m) * (gam ** 2 + 2 * gam / M - What)


def cond_S(gam, p, rho, M):
    return bool(np.all(rho > 1 - p) and np.all((1 - rho) * (gam * M + 2) <= 2 * p))


worst, nend = -1e300, 0
for it in range(300):
    P = POOL[it % len(POOL)]
    n = P.n
    x, s = P.state(rng, 10 ** rng.uniform(-1.5, 0.5))
    p = rng.dirichlet(3 * np.ones(n))
    N = int(rng.integers(1, 2 * n))
    m = int(rng.integers(0, N))
    one, Msure, eta = bool(rng.integers(2)), P.na2 / 4.0, 10 ** rng.uniform(-1.5, 1.0)       # Msure: bound of every secant curvature
    if P.mode == "E" and P.lam > 0:
        eta = min(eta, 0.5 / P.lam)
    rh = (lambda e: 1.0) if one else P.rho
    while not cond_S(eta / (n * p), p, rh(eta), Msure):
        eta *= 0.7
    gam, rho = eta / (n * p), rh(eta)
    e2, d2v, sec = P.parts(x, s)
    M = np.minimum(Msure, sec * rng.uniform(1.0, 3.0, size=n))
    Phi = e2 + np.sum(stage_weights(gam, p, rho, N, m, M) * d2v)
    mean = 0.0
    for j in range(n):
        xp, sj = P.visit(x, s, j, eta, gam[j])
        s2 = s.copy()
        s2[j] = sj
        e2p, d2p, sec2 = P.parts(xp, s2)
        M2 = M.copy()
        M2[j] = min(Msure[j], sec2[j] * rng.uniform(1.0, 3.0))
        if m + 1 < N:
            W2 = stage_weights(gam, p, rho, N, m + 1, M2)
        else:                                                           # end of the stage: new law of visits, new steps
            p2, N2, b_old = rng.dirichlet(3 * np.ones(n)), int(rng.integers(1, 2 * n)), gam ** 2 + 2 * gam / M2
            e_new = float(np.min(root(1.0, (1 - p2) ** N2 * 2 / M2, b_old) * n * p2)) if rh(1.0) == 1.0 else 3 * eta
            if P.mode == "E" and P.lam > 0:
                e_new = min(e_new, 1 / P.lam)
            while not (cond_S(e_new / (n * p2), p2, rh(e_new), Msure) and
                       np.all(stage_weights(e_new / (n * p2), p2, rh(e_new), N2, 0, M2) <= b_old * (1 + 1e-12))):
                e_new *= 0.85
            W2 = stage_weights(e_new / (n * p2), p2, rh(e_new), N2, 0, M2)
            nend += 1
        mean += p[j] * (e2p + np.sum(W2 * d2p)) / rho
    worst = max(worst, (mean - Phi) / Phi)
line("gm-B(b) stage form", worst <= 1e-9, "steps constant during a stage, conditions (S) and (P); 300 states of (E) and (D) (%d draws end a "
     "stage), largest relative excess %.1e" % (nend, worst))


# ---------------------------------------------------------------------------------------------------------------
# 3. Proposition gm-sec: two classes
# ---------------------------------------------------------------------------------------------------------------
def sgv(z):
    return np.where(z >= 0, 1 / (1 + np.exp(-np.abs(z))), np.exp(-np.abs(z)) / (1 + np.exp(-np.abs(z))))


NP = 200000
s, D, Dp = rng.uniform(-14, 14, NP), rng.uniform(-6, 6, NP), rng.uniform(-3, 3, NP)
D = np.where(np.abs(D) < 1e-3, 1e-3, D)
sf, tau = s + D, sgv(s)                                                # entry at s, final score sf = s + D, third score sf + Dp
dphi = np.where(s + sf < 0, sgv(sf) - sgv(s), sgv(-s) - sgv(-sf))      # phi'(sf) - phi'(s)
k, h2, psa = dphi / D, (lambda z: sgv(z) * sgv(-z)), np.expm1(np.abs(D)) / np.abs(D)
ratio = k / h2(s)
wf = np.max(np.abs(ratio / (np.expm1(D) / (D * (1 - tau + tau * np.exp(D)))) - 1))
wu, wl = np.max(ratio / psa - 1), np.max(-np.expm1(-np.abs(D)) / np.abs(D) / ratio - 1)
wd = np.max(k / h2(sf + Dp) / (np.exp(np.minimum(np.abs(Dp), np.abs(sf + Dp - s))) * psa) - 1)
wc = np.max(np.abs(h2(s) - h2(sf)) / np.abs(dphi) - 1)
line("gm-sec(b) exact ratio", wf < 1e-6, "secant/measured = (e^D - 1)/(D (1 - tau + tau e^D)), 200000 pairs, relative error %.1e" % wf)
line("gm-sec(a) bounds", max(wu, wl, wd) <= 1e-8, "(1 - e^-|D|)/|D| <= secant/measured <= psi(|D|); measured at a third score: one more factor e^D0")
sh = (secant(-12.0, -14.0) / d2(-14.0) / psi(2.0), secant(-14.0, -16.0) / d2(-17.0) / (math.e * psi(2.0)))
line("gm-sec(b) sharp", max(abs(sh[0] - 1), abs(sh[1] - 1)) < 1e-4, "both upper bounds attained in the limit of a confident entry (ratios %.6f, %.6f)" % sh)
line("gm-sec(c) two classes", wc <= 1e-8, "|phi''(s) - phi''(s*)| <= |phi'(s) - phi'(s*)|: the measured number errs by at most |a_i| |d_i|; 200000 pairs")


# ---------------------------------------------------------------------------------------------------------------
# 4. Proposition gm-rule: one change of step; the rule with floor, J stages a pass, numbers measured again
# ---------------------------------------------------------------------------------------------------------------
u1, pi_, z = 10 ** rng.uniform(-4, 4, 100000), rng.uniform(0, 1, 100000), rng.uniform(0, 1, 100000)
u0 = u1 * (1 - z * (1 - pi_) / (1 + u1))
line("gm-rule(a) one change", bool(np.all(u1 ** 2 + 2 * pi_ * u1 <= (u0 ** 2 + 2 * u0) * (1 + 1e-12))),
     "1 - gamma/gamma' <= (1 - pi')/(1 + gamma'M) implies (GP); 100000 cases")
NC = 200000
J = np.array([1, 1, 2, 5, 20, 200])[rng.integers(6, size=NC)]
t = 1 + rng.integers(0, 60 * J) / J
t2, vmin = t + 1 / J, np.array([0.25, 0.5, 1.0, 0.1, 0.37])[rng.integers(5, size=NC)]
c, q = rng.uniform(0.05, 1.0, NC), 10 ** rng.uniform(0, 1, NC)
L, eps = 10 ** rng.uniform(-3, 2, (NC, 4)), 10 ** rng.uniform(-6, 0, NC) * rng.integers(0, 2, NC)
L2 = L * np.exp(-eps[:, None] * np.where(rng.uniform(size=(NC, 4)) < 0.5, 1.0, rng.uniform(-3, 1, (NC, 4))))
b1, b2 = L.mean(1), L2.mean(1)
v = vis(t, L[:, 0] / b1, vmin)
free = (v == vmin) & (rng.uniform(size=NC) < 0.5)                      # at the floor its own number is free
L2[free, 0] = L[free, 0] * rng.uniform(1e-9, 1, free.sum())
b2 = np.maximum(b2, np.exp(-eps) * b1)
v2 = vis(t2, L2[:, 0] / b2, vmin)
B, x = t2 * v2 - 1, v2 / J
kc = np.where(rng.integers(0, 2, NC) == 1, 1e300, 10 ** rng.uniform(-1, 3, NC))     # the cap 1/sqrt(n m Lbar) = kc/sqrt(Lbar), or none
sg2 = np.minimum(t2, kc * np.sqrt(b2) / c) / t2                                     # effective clock over clock, sigma = s'/t'
star = (B > 0) & (eps + x / np.where(B > 0, B, 1) <= (1 - np.exp(-x)) / (1 + q * c * sg2 * np.abs(B)))
g, g2 = np.minimum(c * t / b1, kc / np.sqrt(b1)) / v, np.minimum(c * t2 / b2, kc / np.sqrt(b2)) / v2
M = q * L2[:, 0] * rng.uniform(0.2, 1, NC)
rat = ((g2 * g2 + 2 * np.exp(-x) * g2 / M) / (g * g + 2 * g / M))[star]
bad, nst, top, ncap = int(np.sum(rat > 1 + 1e-12)), int(star.sum()), float(rat.max()), int(np.sum(star & (sg2 < 1)))
line("gm-rule(b) the rule", bad == 0 and nst > 5000 and ncap > 5000, "(star) implies (GP): floor, J = 1 to 200 stages a pass, numbers measured again, without the cap or with the effective clock of the cap (%d cases at the cap); "
     "%d cases, largest ratio of the two sides %.6f" % (ncap, nst, top))
capd = (B * J * t > 1) & (kc * np.sqrt(b2) <= c * t)                                 # cap reached at the clock t with the new numbers: x/B becomes 1/(J t B)
Bp = np.where(capd, B, 1.0)
qb = ((1 - np.exp(-x)) / (eps + 1 / (J * t * Bp)) - 1) / (c * sg2 * Bp)                # the largest q that this form allows
capd &= qb > 1e-9
Mb = np.where(capd, qb * L2[:, 0], 1.0)
rat = ((g2 * g2 + 2 * np.exp(-x) * g2 / Mb) / (g * g + 2 * g / Mb))[capd]
more = int(np.sum(capd & (eps + x / Bp > (1 - np.exp(-x)) / (1 + qb * c * sg2 * Bp))))
line("gm-rule(b) after the cap", rat.max() <= 1 + 1e-12 and capd.sum() > 5000, "cap reached at t: the second form of (star), 1/(JtB) in place of x/B, implies (GP): %d cases on its border (%d of them outside the first form), largest ratio of the two sides 1 - %.0e"
     % (capd.sum(), more, 1 - rat.max()))
ok, tab = True, []
for c, want in ((1 / 3, (1.9038, 1.7135, 1.5273, 1.1675, 0.4994)), (0.25, (2.3367, 2.1548, 1.9775, 1.6368, 1.0110))):
    Ds = [inv(psi, (1 - math.exp(-x)) / (c * x)) for x in (1e-7, 0.25, 0.5, 1.0, 2.0)]
    old = [inv(lambda D: math.exp(D) * psi(D), (1 - math.exp(-x)) / (c * x)) for x in (1e-7, 0.25, 0.5, 1.0, 2.0)]
    xm = inv(lambda x: x / (1 - math.exp(-x)), 1 / c)
    ok &= max(abs(a - b) for a, b in zip(Ds, want)) < 1e-4
    tab.append("c = %.3f: D = %s, older visit %s, none from x = %.2f (%.2f times the mean)" % (c, ", ".join("%.2f" % down(D) for D in Ds), ", ".join("%.2f" % down(D) for D in old), up(xm), up(xm * xm)))
line("gm-rule table", ok, "largest change of score (rounded down) at x = 0, 1/4, 1/2, 1, 2 visits a stage:  " + ";  ".join(tab))
def from_pass(c, vmin, lmax, Ta=10, Tb=400):
    """Largest D such that (GP) holds with M = psi(D) L_i at every pass end from Ta on (fixed numbers, J = 1), rows up to lmax times the mean."""
    l, T = np.exp(np.linspace(math.log(1e-5), math.log(lmax), 300))[None, :], np.arange(Ta, Tb)[:, None]
    v, v2 = vis(T, l, vmin), vis(T + 1, l, vmin)
    a, b, pi = c * T * l / v, c * (T + 1) * l / v2, np.exp(-v2)
    return inv(psi, float(np.min(2 * (a - pi * b) / (b * b - a * a))))


fin = [[from_pass(c, vm, m) for m in (1, 2, 4)] for c, vm in ((1 / 3, 0.25), (0.25, 0.5))]
fall = [100 * ((1 - math.exp(-1)) / (1 + 10 * c * psi(0.5)) - 0.1) for c in (1 / 3, 0.25)]                   # (star) at x = 1, B = 10
chunk = [inv(psi, (1 - math.exp(-0.05)) / (0.05 * c)) for c in (1 / 3, 0.25)]                                 # one visit a pass, step raised at each of 20 chunks
Kout = [[next(K for K in range(3, 99) if c * f * 0.5 * (1 + math.sqrt(K - 1)) >= 1) for f in (1.0, 1 / (1 - math.exp(-1)))] for c in (1 / 3, 0.25)]
FIN, CHUNK = [[1.02, 0.76, 0.39], [1.50, 1.25, 0.91]], [1.86, 2.29]
ok = [[down(D) for D in r] for r in fin] == FIN and [math.floor(10 * e) / 10 for e in fall] == [1.8, 4.8] and [down(D) for D in chunk] == CHUNK and Kout == [[26, 9], [50, 18]]
line("gm-rule at finite clocks", ok, "one visit a pass and 20 chunks: D = %.2f (1/3), %.2f (1/4); exact (GP) at every pass end from pass 10 on, rows up to 1, 2, 4 times the mean: D <= %.2f, %.2f, %.2f (R2), %.2f, %.2f, %.2f (R1); one visit, D = 1/2, pass 10: "
     "the numbers may fall by %.1f %% (1/3), %.1f %% (1/4); tr(C^2)/tr(C) uses up the margin at K = %d (step raised at every visit), %d (once a visit) for 1/3, %d, %d for 1/4"
     % (*map(down, chunk), *map(down, fin[0]), *map(down, fin[1]), *[math.floor(10 * e) / 10 for e in fall], *Kout[0], *Kout[1]))
def no_weight(ell, c, vmin, T1=400, V=300.0):
    """Row with L_i = ell Lbar, fixed numbers, constant M = L_i in every entry, stages of V draws: pass ends where the smallest weight that (C2) allows
    after the last step (the row is never drawn again) is above the largest one that (C1) allows for a visit at the last step: their number, the last one."""
    v = [float(vis(T, ell, vmin)) for T in range(2, T1 + 1)]
    g = [c * T / v_ for T, v_ in zip(range(2, T1 + 1), v)]                                  # own steps, Lbar = 1
    low, bad, last = g[-1] ** 2, 0, 0                                                             # smallest weight before the last stage kept
    for k_ in range(len(g) - 2, -1, -1):
        if low > g[k_] ** 2 + 2 * g[k_] / ell:
            bad, last = bad + 1, max(last, k_ + 2)
        pi = (1 - v[k_] / V) ** V
        low = (1 - pi) * g[k_] ** 2 + pi * low
    return bad, last


hv = [no_weight(9.5, 1 / 3, 0.25), no_weight(25.0, 1 / 3, 0.25), no_weight(17.0, 0.25, 0.5), no_weight(7.5, 1 / 3, 0.25)]
line("gm-rule(a) heavy rows", min(h_[1] for h_ in hv[:3]) == 399 and hv[3][1] < 30, "weights compared by recursion, fixed numbers, 398 pass ends before the cap: none exists at %d of them for a row at 9.5 times the mean, at %d for 25 times (slope 1/3), "
     "at %d for 17 times (slope 1/4), to the last; at 7.5 times (slope 1/3) the obstruction stops after pass %d" % (hv[0][0], hv[1][0], hv[2][0], hv[3][1]))
g_, M_, W1 = 1.0, 4.0, 1.0 + 2 / 4.0                                    # rho = 1, p = 1/2, two steps; visit at the first one with M = 4, a visit at the second would write 4/3
Wn_, Wd_, gg2 = (W1 - 0.5 * g_ ** 2) / 0.5, g_ ** 2 + 2 * g_ / (M_ / 3), 1.75
line("gm-rule(a) which constant", gg2 <= min(Wn_, Wd_) and gg2 > W1 and gg2 <= Wd_, "an entry written before the last step does not bound the next step: gamma'^2 = %.2f is allowed for ever (weights %.2f, bounds %.2f and %.2f) although gamma^2 + 2 gamma/M = %.2f "
     "for the entry present; the bound holds with the constant that a visit at the last step may write (%.2f)" % (gg2, gg2, Wn_, Wd_, W1, Wd_))


def price(c, vmin, D, lmax=1.0, T1=300):
    """Fixed numbers, rows up to lmax times the mean: product over the pass ends of max(1, largest ratio of the sides of (GP)); last T above one."""
    l = np.exp(np.linspace(math.log(1e-6), math.log(lmax), 12000))
    tot, last = 1.0, 0
    for T in range(2, T1):
        v, v2 = vis(T, l, vmin), vis(T + 1, l, vmin)
        u, w_ = psi(D) * c * T * l / v, psi(D) * c * (T + 1) * l / v2
        k = float(np.max((w_ * w_ + 2 * np.exp(-v2) * w_) / (u * u + 2 * u)))
        if k > 1:
            tot, last = tot * k, T
    return tot, last


pr = [price(1 / 3, 0.25, 0.5), price(1 / 3, 0.25, 1.0), price(0.25, 0.5, 0.5), price(0.25, 0.5, 1.0)]
line("gm-rule floor, early passes", [up(p_[0]) for p_ in pr] == [2.99, 3.23, 1.29, 1.37], "fixed numbers, rows up to the mean curvature: the potential may grow in the first "
     "passes by %.2f (D = .5) or %.2f (D = 1) in all with slope 1/3 and floor 1/4, last at the ends of passes %d, %d; by %.2f, %.2f with slope 1/4 and floor 1/2, last at %d, %d (rounded up)"
     % (up(pr[0][0]), up(pr[1][0]), pr[0][1], pr[1][1], up(pr[2][0]), up(pr[3][0]), pr[2][1], pr[3][1]))
ph = [[up(price(c, vm, D, m, T1)[0]) for T1 in (35, 301)] for c, vm in ((1 / 3, 0.25), (0.25, 0.5)) for m in (4, 7) for D in (0.5, 1.0)]
line("gm-rule floor, heavier rows", ph[1][0] < 7.6 and ph[1][1] > 20, "same product with rows up to 4 and 7 times the mean, after 34 / 300 passes: R2, 4 times: D = .5 %.2f / %.2f, D = 1 %.2f / %.2f; 7 times: %.2f / %.2f, %.2f / %.2f; "
     "R1, 4 times: %.2f / %.2f, %.2f / %.2f; 7 times: %.2f / %.2f, %.2f / %.2f" % tuple(a for r in ph for a in r))
ok_sat = ok_low = True
for _ in range(500):
    n, q, vmin = int(rng.integers(5, 40)), rng.uniform(1, 4), (0.25, 0.5)[rng.integers(2)]
    Lh = 10 ** rng.uniform(-1.5, 1.5, size=n)
    lam = Lh.mean() / (n * 10 ** rng.uniform(0.5, 4))
    v, kap = vis(int(rng.integers(2, 60)), Lh / Lh.mean(), vmin), Lh / (n * lam)
    eta_i = v / (n * lam * (1 + np.sqrt(1 + q * kap)))
    eta, V = eta_i.min(), v.sum()
    ok_sat &= bool(np.all(2 * eta * n / V * lam * (eta / v * q * Lh + 2) <= 2 * v / V * (1 + 1e-12)))
    ok_low &= bool(np.all(eta_i * math.sqrt(n * lam * Lh.mean()) >= (1 / math.sqrt(q)) / (1 + 2 / np.sqrt(q * kap)) * (1 - 1e-12)))
line("gm-rule(c) saturation", ok_sat and ok_low, "(S) holds for the constant rule step min_i v_i/(n mu (1 + sqrt(1 + q k_i))), at least q^-1/2 /(1 + 2/sqrt(q k_i)) times the cap")


# ---------------------------------------------------------------------------------------------------------------
# 5. Theorem gm-local: one step cannot leave far; the rule run with its own measured numbers, all sequences of rows
# ---------------------------------------------------------------------------------------------------------------
w_reg = -1e300
for it in range(200):
    P = POOL[it % len(POOL)]
    x, s = P.state(rng, 10 ** rng.uniform(-1.5, 0.7))
    p = rng.dirichlet(3 * np.ones(P.n))
    eta = 10 ** rng.uniform(-1.5, 1.5)
    if P.lam > 0 and P.mode == "E":
        eta = min(eta, 1 / P.lam)
    gam = eta / (P.n * p)
    e2, d2v, _ = P.parts(x, s)
    for j in range(P.n):
        xp, sj = P.visit(x, s, j, eta, gam[j])
        new = float(np.sum((xp - P.xs) ** 2)) + gam[j] ** 2 * P.na2[j] * (d1(sj) - P.rs[j]) ** 2
        w_reg = max(w_reg, new / (3 * (e2 + np.sum(gam ** 2 * d2v))) - 1)
line("gm-local one step", w_reg <= 1e-9, "|e_{k+1}|^2 + gamma_j^2 |d_{j,k+1}|^2 <= 3 (|e_k|^2 + sum gamma_i^2 |d_i|^2) whatever the row drawn; 200 states of (E) and (D)")


class Tree:
    """All sequences of rows of the rule run with its own measured numbers (no bound) from the clock t0, stopped when Phi > (E/R)^2; cap m > 0 or none (0).
    th > 0: part (c) of the theorem, rho_k = 1/(1 + 2 eta_k mu') and the factor A_k in Phi; th = 0: rho = 1."""

    def __init__(self, P, c, vmin, J, E, m, th=0.0):
        self.P, self.c, self.vmin, self.J, self.E, self.m = P, c, vmin, J, E, m
        self.mup = min(P.mu, th * m / (1 + 2 / vmin * math.sqrt(P.n * m / P.measured(P.ss).mean()))) if th > 0 else 0.0
        self.R, self.D, self.q = math.sqrt(P.na2.max()), math.sqrt(3) * E, psi(math.sqrt(3) * E)
        self.gp = self.far = self.nodes = self.moved = 0

    def stage(self, t, s, A=1.0):
        P, L = self.P, self.P.measured(s)
        v = vis(t, L / L.mean(), self.vmin)
        V, clock = v.sum(), min(t, math.sqrt(L.mean() / (P.n * self.m)) / self.c) if self.m > 0 else t        # effective clock
        eta = self.c * clock * P.n / (L.mean() * V)
        return dict(t=t, p=v / V, N=max(1, math.ceil(V / self.J - 1e-12)), g=self.c * clock / (L.mean() * v), eta=eta, L=L, rho=1 / (1 + 2 * eta * self.mup), A=A)

    def phi(self, x, r, st, m):
        """The potential of the theorem from the point and the table residuals r = phi'(s): measured number |a|^2 (-r)(1 + r)."""
        P = self.P
        W = stage_weights(st["g"], st["p"], st["rho"], st["N"], m, self.q * P.na2 * (-r) * (1 + r))
        return st["A"] / st["rho"] ** m * float((x - P.xs) @ (x - P.xs) + (W * P.na2) @ (r - P.rs) ** 2)

    def walk(self, x, s, r, st, m, left, prob):
        """(sum of prob * Phi at the end, sum of prob) over the sequences that never leave the region."""
        P, a, b = self.P, 0.0, 0.0
        gbar = r @ P.A / P.n
        w = x - st["eta"] * (gbar + P.lam * x) if P.mode == "E" else np.linalg.solve(np.eye(P.d) + st["eta"] * P.G, x - st["eta"] * gbar)
        for j in range(P.n):
            self.nodes += 1
            u = st["g"][j] * P.na2[j]
            sj = prox_score(float(P.A[j] @ w) + u * r[j], u)
            s2, r2 = s.copy(), r.copy()
            s2[j], r2[j] = sj, d1(sj)
            xp = w + st["g"][j] * (r[j] - r2[j]) * P.A[j]
            self.far += abs(sj - P.ss[j]) > self.D * (1 + 1e-9)
            st2, m2, l2 = st, m + 1, left
            self.gp += (1 - st["rho"]) * (st["g"][j] * self.q * P.na2[j] * d2(sj) + 2) > 2 * st["p"][j]          # (S) for the new entry
            if m2 == st["N"]:
                st2, m2, l2 = self.stage(st["t"] + 1 / self.J, s2, st["A"] / st["rho"] ** st["N"]), 0, left - 1
                g, h, M = st["g"], st2["g"], self.q * st2["L"]
                self.gp += bool(np.any(stage_weights(h, st2["p"], st2["rho"], st2["N"], 0, M) > (g ** 2 + 2 * g / M) * (1 + 1e-12))) or not cond_S(h, st2["p"], st2["rho"], M)
                self.moved += bool(np.any(np.abs(st2["L"] - st["L"]) > (1 + math.sqrt(3)) * self.E / (self.R * g) * np.sqrt(P.na2) * (1 + 1e-9)))
            f = self.phi(xp, r2, st2, m2)
            if f <= (self.E / self.R) ** 2:
                pr = prob * st["p"][j]
                u_, w_ = (pr * f, pr) if l2 == 0 else self.walk(xp, s2, r2, st2, m2, l2, pr)
                a, b = a + u_, b + w_
        return a, b


RNG1 = np.random.default_rng(77)
R1_, R2_ = (0.25, 0.5, 0.05, 20.0), (1 / 3, 0.25, 0.03, 30.0)
#        n  d  lam  variant J stages rule  cap
CASES = [(2, 1, 0.0, "E", 1, 3, R2_, 0), (3, 2, 0.0, "E", 1, 2, R2_, 0), (3, 1, 0.01, "D", 1, 2, R2_, 0), (3, 2, 0.01, "D", 2, 3, R2_, 0), (3, 1, 0.0, "E", 2, 3, R2_, 0),
         (2, 1, 0.0, "E", 1, 3, R1_, 0), (3, 2, 0.0, "E", 1, 2, R1_, 0), (2, 1, 1e-2, "D", 1, 3, R2_, 1), (3, 2, 1e-2, "D", 1, 2, R2_, 1), (2, 1, 1e-2, "D", 2, 4, R1_, 1)]


def trees(cases, th=0.0):
  tot, wm, wp, ncap, gain = np.zeros(4, int), -1e300, 1e300, 0, 1.0
  for (n, d, lam, mode, J, stages, (c, vmin, E, t0), cap) in cases:
      P = Prob(RNG1, n, d, lam, mode, well=True)                          # nearly separable draws are left out: x* is not known well enough there
      tr = Tree(P, c, vmin, J, E / J, P.mu * cap, th)
      ncap += cap and math.sqrt(np.mean(P.na2 * [d2(q_) for q_ in P.ss]) / (n * P.mu)) / c < t0
      dx, ds, lev, lo, hi = rng.standard_normal(P.d), rng.standard_normal(P.n), rng.uniform(0.1, 0.9), 0.0, 1.0
      res = lambda z: np.array([d1(q_) for q_ in z])
      for _ in range(45):                                                 # a state with Phi = lev (E/R)^2
          mid = 0.5 * (lo + hi)
          s = P.ss + mid * ds
          lo, hi = (mid, hi) if tr.phi(P.xs + mid * dx, res(s), tr.stage(t0, s), 0) < lev * (tr.E / tr.R) ** 2 else (lo, mid)
      x, s = P.xs + lo * dx, P.ss + lo * ds
      st = tr.stage(t0, s)
      f0 = tr.phi(x, res(s), st, 0)
      a, b = tr.walk(x, s, res(s), st, 0, stages, 1.0)
      wm, wp = max(wm, a / f0 - 1), min(wp, b - 1 + f0 * (tr.R / tr.E) ** 2)
      tot += (tr.gp, tr.far, tr.moved, tr.nodes)
      gain = min(gain, st["rho"] ** st["N"])
  return tot, wm, wp, ncap, gain


tot, wm, wp, ncap, _ = trees(CASES)
line("gm-local the rule itself", tot[:3].sum() == 0 and wm <= 1e-9 and wp >= -1e-9 and ncap == 3, "its own measured numbers, 10 problems of 2 or 3 rows (3 of them at the cap), all sequences over 2 to 4 stages (%d visits): (GP) "
     "failed %d times, entries beyond sqrt(3)E %d, numbers that moved by more than (1+sqrt3)E|a|/(R gamma) %d; E[1_G Phi]/Phi_0 - 1 <= %.2g; P(G) - (1 - delta) >= %.2g"
     % (tot[3], tot[0], tot[1], tot[2], wm, wp))


RATE = [(3, 1, 1e-2, "D", 1, 2, R2_, 1), (3, 2, 2e-2, "D", 1, 2, R2_, 1), (2, 1, 1e-2, "D", 1, 3, R1_, 1), (2, 1, 1e-2, "D", 2, 4, R1_, 1), (4, 2, 5e-2, "D", 1, 1, R1_, 1), (2, 2, 1e-1, "D", 1, 3, R2_, 1)]
rt = [trees(RATE, th) for th in (0.3, 0.6)]
line("gm-local(c) linear rate, the rule itself", all(a[0][:3].sum() == 0 and a[1] <= 1e-9 and a[2] >= -1e-9 and a[3] == len(RATE) for a in rt), "after the cap, rho_k = 1/(1 + 2 eta_k mu'), theta = .3 and .6, 6 problems of 2 to 4 rows each, all sequences over 1 to 4 stages (%d visits): (S) or (P) failed %d times, "
     "entries beyond D %d; E[1_G A_K(..)]/Phi_0 - 1 <= %.2g; P(G) - (1 - delta) >= %.2g; smallest factor of a stage %.2f" % (sum(a[0][3] for a in rt), sum(a[0][0] for a in rt), sum(a[0][1] for a in rt), max(a[1] for a in rt), min(a[2] for a in rt), min(a[4] for a in rt)))


def near(P, c, vmin, T0_, passes, cap, rng):
    """The rule started 1e-9 from the solution: first clocks where eta lam > 1 and > 2, largest and last error of the point, last clock (stops when the error passes 1e-2)."""
    x, s = P.xs + 1e-9 * rng.standard_normal(P.d), P.ss + 1e-9 * rng.standard_normal(P.n)
    seen, err = {}, []
    for T in range(T0_, T0_ + passes):
        L = P.measured(s)
        v = vis(T, L / L.mean(), vmin)
        V, clock = v.sum(), min(T, math.sqrt(L.mean() / (P.n * P.lam)) / c) if cap else T
        g, eta = c * clock / (L.mean() * v), c * clock * P.n / (L.mean() * V)
        for a in (1, 2):
            if eta * P.lam > a:
                seen.setdefault(a, T)
        for j in rng.choice(P.n, size=math.ceil(V), p=v / V):
            x, sj = P.visit(x, s, j, eta, g[j])
            s = s.copy()
            s[j] = sj
        err.append(float(np.linalg.norm(x - P.xs)))
        if err[-1] > 1e-2:
            break
    return seen.get(1), seen.get(2), max(err), err[-1], T


PE = Prob(np.random.default_rng(3), 2, 3, 0.01, "E", well=True)          # two rows in dimension 3: one direction is orthogonal to all rows
rE = near(PE, 1 / 3, 0.25, 10, 1000, False, np.random.default_rng(4))
PE.mode, PE.mu = "D", PE.lam                                            # same problem, ridge in the drift
rD, rC = (near(PE, 1 / 3, 0.25, 10, 400, cap, np.random.default_rng(4)) for cap in (False, True))
line("gm-local(b) needs (D) or lam = 0", rE[1] is not None and rE[2] > 1e-2 and max(rD[2], rC[2]) < 1e-8, "simulation, two logistic rows in dimension 3, lam = .01, start 1e-9 from the solution at the clock 10, no cap: in (E) eta lam passes 1 at "
     "the clock %d and 2 at %d, and the error is %.1e at %d; in (D) it stays below %.1e up to the clock %d (with the cap: %.1e)" % (rE[0], rE[1], rE[2], rE[4], rD[2], rD[4], rC[2]))


def slack(D, t, c, vmin, vmax, sc=1e300, J=1, form=1):
    """Least margin in (star) with the bounds of the proof of gm-local(b) (epsilon of each row), over old visits v in [vmin, vmax] and all new visits
    they allow; sc = clock at which the cap is reached."""
    w, q, t2, s = (1 + 1 / math.sqrt(3)) * D / c, psi(D), t + 1 / J, min(t, sc)
    beta, v = w * (1 + vmin + 1 / t) / s, np.concatenate([[vmin], np.geomspace(vmin * (1 + 1e-6), vmax, 120)])
    if t * vmin <= 1 or beta >= 0.5:
        return -1.0
    own = t / s * w / (t * v - 1)                                       # largest relative move of the number of the row
    e_ = np.maximum(beta, np.where(v > vmin, own, 0.0))                 # largest relative fall that counts
    if e_.max() >= 0.9:
        return -1.0
    lo, hi, best = np.maximum(vmin, v * (1 - e_) / (1 + beta) * (t * v - 1) / (t * v - 1 + v / J)), v * (1 + np.maximum(beta, own)) / (1 - beta), 1e300
    sg2 = min(t2, sc * math.sqrt(1 + beta)) / t2
    if form == 2 and sc * math.sqrt(1 + beta) > t:                      # second form of (star): the cap must be reached at t whatever the move
        return -1.0
    for z_ in np.linspace(0, 1, 5):
        v2 = lo + z_ * (hi - lo)
        B_, x_ = t2 * v2 - 1, v2 / J
        best = min(best, float(np.min(np.where(B_ > 0, (1 - np.exp(-x_)) / (1 + q * c * sg2 * np.abs(B_)) - (x_ if form == 1 else 1 / (J * t)) / np.where(B_ > 0, B_, 1), -1) + np.log1p(-e_))))
    return best


grid_t = lambda t_: np.concatenate([np.arange(t_, 100.0), np.geomspace(100, 1e6, 25)])
reg = [min(slack(D, t_, c, vmin, 2.0) for t_ in grid_t(t0)) for (D, t0, c, vmin) in ((0.03, 25.0, 1 / 3, 0.25), (0.03, 10.0, 0.25, 0.5))]
rcap = [min(slack(0.03, t_, c, vmin, 2.0, sc) for sc in (sc0, 1.5 * sc0, 4 * sc0, 1e3) for t_ in grid_t(t0)[::3]) for (t0, c, vmin, sc0) in ((25.0, 1 / 3, 0.25, 25.0), (10.0, 0.25, 0.5, 10.0))]
line("gm-local explicit region", min(reg + rcap) >= 0, "(star) with the bounds of the proof (epsilon of each row) at every clock t >= t0 of a grid up to 1e6, rows of at most 2 visits a pass, D = .03: R2 t0 = 25, R1 t0 = 10; least margins "
     "%.1e, %.1e without cap, %.1e, %.1e when the cap is reached at the clock t0 or later" % (*reg, *rcap))
big = []
for seed in range(16):                                                  # the data of the runs
    A_ = x_make(seed)
    s_ = A_ @ x_solve(A_, 1e-7)
    L_ = (A_ * A_).sum(1) * sgv(s_) * sgv(-s_)
    big.append(L_.max() / L_.mean())
big, xm2 = np.array(big), [inv(lambda x: x / (1 - math.exp(-x)), 1 / c) ** 2 for c in (1 / 3, 0.25)]
line("gm-local hypothesis on the rows", (big > xm2[0]).sum() == 16 and (big > xm2[1]).sum() == 9, "largest L_i*/mean L* in the 16 data sets of --run: %.1f to %.1f; above the limit %.2f of R2 in %d sets, above the limit %.2f of R1 in %d; with 20 changes of step a pass the limits "
     "are %.0f and %.0f visits a pass, the heaviest row here has %.2f" % (big.min(), big.max(), down(xm2[0]), (big > xm2[0]).sum(), down(xm2[1]), (big > xm2[1]).sum(), *(20 * a ** 0.5 // 1 for a in xm2), up(big.max() ** 0.5)))


def two_stages(Ls, t, k, D, c, vmin, a, b, th=0.0):
    """Two successive stages (J = 1) of the rule near the solution. Ls: final numbers (lines: cases); numbers in use Ls + a D/(sqrt3 gamma), next ones Ls + b D/gamma,
    |a|, |b| <= 1, which is all that the region allows; cap k/sqrt(Lbar), k = (n m)^-1/2. Largest ratio of the sides of (P), constants psi(D) L', and of (S), any entry
    of the region; rho = 1/(1 + 2 eta mu') with mu' of part (c) (th = 0: rho = 1 and e^-v' for the probability of no visit); mask of the cases kept; visits."""
    n, L = Ls.shape[1], Ls
    for _ in range(60):                                                 # the bound on the numbers in use is implicit: fixed point
        Lb = L.mean(1, keepdims=True)
        v = vis(t, L / Lb, vmin)
        g = np.minimum(c * t / Lb, k / np.sqrt(Lb)) / v
        L = np.maximum(Ls + a * D / (math.sqrt(3) * g), 1e-12 * Ls)
    Lb = L.mean(1, keepdims=True)
    v = vis(t, L / Lb, vmin)
    g = np.minimum(c * t / Lb, k / np.sqrt(Lb)) / v
    keep = np.all(np.abs(L - Ls) <= D / (math.sqrt(3) * g) * (1 + 1e-9), axis=1)
    L2 = np.maximum(Ls + b * D / g, 1e-12 * Ls)
    Lb2 = L2.mean(1, keepdims=True)
    v2 = vis(t + 1, L2 / Lb2, vmin)
    g2, M = np.minimum(c * (t + 1) / Lb2, k / np.sqrt(Lb2)) / v2, psi(D) * L2
    if th == 0:
        return ((g2 ** 2 + 2 * np.exp(-v2) * g2 / M) / (g ** 2 + 2 * g / M)).max(1), None, keep, v, v2
    m = 1 / (n * k * k)
    mup, rS = th * m / (1 + 2 / vmin * np.sqrt(n * m / Ls.mean(1, keepdims=True))), 0.0
    for g_, v_ in ((g, v), (g2, v2)):
        V_ = v_.sum(1, keepdims=True)
        p_, rho = v_ / V_, 1 / (1 + 2 * mup * n * g_ * v_ / V_)          # eta = n p_i gamma_i, the same for all rows
        rS = np.maximum(rS, ((1 - rho) * (g_ * psi(D) * (Ls + D / g_) + 2) / (2 * p_)).max(1))
    Wn = stage_weights(g2, p_, rho, np.ceil(V_), 0, M)
    return (Wn / (g ** 2 + 2 * g / M)).max(1), rS, keep, v, v2


sets16, caps, wGP, wSP, expo = [x_make(seed) for seed in range(16)], [], [], [], []       # the data of the runs, cap m = lam = 1e-7, from one pass after the cap on
for i_, A_ in enumerate(sets16):
    s_ = A_ @ x_solve(A_, 1e-7)
    Ls = np.tile((A_ * A_).sum(1) * sgv(s_) * sgv(-s_), (64, 1))
    top_, k = int(np.argmax(Ls[0])), 1 / math.sqrt(300 * 1e-7)
    a, b = rng.choice([-1.0, 1.0], Ls.shape), rng.choice([-1.0, 1.0], Ls.shape)                 # half of the cases: all rows but one at the same end
    a[:32], b[:32] = np.repeat([-1.0, 1.0], 16)[:, None], np.tile(np.repeat([-1.0, 1.0], 8), 2)[:, None]
    for z_ in range(32):
        o_ = top_ if z_ % 2 else int(rng.integers(300))
        a[z_, o_], b[z_, o_] = (-1.0, 1.0)[(z_ // 2) % 2], (-1.0, 1.0)[(z_ // 4) % 2]
    for ir, (c, vmin) in enumerate(((1 / 3, 0.25), (0.25, 0.5))):
        sc = k * math.sqrt(Ls[0].mean()) / c
        caps.append((ir, sc))
        for t_ in (math.ceil(sc) + 1, 1.1 * sc, 2 * sc, 30 * sc):
            r_, _, kp, _, _ = two_stages(Ls, float(t_), k, 0.03, c, vmin, a, b)
            wGP.append(r_[kp].max())
            for th in (0.5, 0.8):
                r_, rs_, kp, _, _ = two_stages(Ls, float(t_), k, 0.03, c, vmin, a, b, th)
                wSP.append((r_[kp].max(), rs_[kp].max()))
        kap = Ls[0].mean() / (300 * 1e-7)
        expo += [2 * th / math.sqrt(kap) / (1 + 2 / vmin / math.sqrt(kap)) for th in (0.5, 0.8)]
c2 = [[x_ for i_, x_ in caps if i_ == ir] for ir in (0, 1)]
own = [min(slack(0.03, math.ceil(x_) + 1.0 + j_, c, vm, 6.8, x_, form=2) for x_ in c2[ir] for j_ in (0, 1, 3, 30, 1000)) for ir, (c, vm) in enumerate(((1 / 3, 0.25), (0.25, 0.5)))]
line("gm-local(b), heavy rows after the cap", max(wGP) <= 1 and min(own) >= 0 and min(slack(0.03, t_, 1 / 3, 0.25, 6.8) for t_ in (1e3, 1e4, 1e5)) < 0, "16 data sets of --run, m = 1e-7, cap reached at the clocks %d to %d (R2), %d to %d (R1), D = .03, from one pass after the cap on: second form of (star) "
     "with the bounds of the proof, rows of at most 6.8 visits a pass: least margins %.1e (R2), %.1e (R1); (GP) for moves of the numbers at the ends of the region: 1 - largest ratio %.1e; without cap (star) fails for ever"
     % (math.floor(min(c2[0])), math.ceil(max(c2[0])), math.floor(min(c2[1])), math.ceil(max(c2[1])), *own, 1 - max(wGP)))
line("gm-local(c), the 16 data sets", max(a for a, _ in wSP) <= 1 and max(b for _, b in wSP) <= 1, "same moves, theta = .5 and .8: (P) and (S) with rho = 1/(1 + 2 eta mu'): 1 - largest ratio of the sides %.1e, %.1e; exponent proved per pass %.4f to %.4f"
     % (1 - max(a for a, _ in wSP), 1 - max(b for _, b in wSP), min(expo), max(expo)))


def numbers(rng, D, c, vmin, t0, cap, NS, n, th=0.0):
    """gm-local(b), (c) without the proof: random final numbers of n rows, numbers in use and new numbers as far from them as the region allows (signs and sizes at
    random); largest ratio of the two sides of (GP) or (P), how many cases were kept, largest number of visits, largest ratio of the sides of (S)."""
    Ls = 10 ** rng.uniform(-4, 0, (NS, n))
    if n > 5:                                                           # one heavy row, 9 to 46 times the mean
        Ls[:, 0] = Ls[:, 1:].sum(1) * rng.uniform(0.18, 3.2, NS)
    Ls = Ls * 10 ** rng.uniform(-1, 1, (NS, 1))
    t = t0 * 10 ** (rng.uniform(0, 3, (NS, 1)) * rng.integers(0, 2, (NS, 1)))
    k = 1e300 if cap is None else c * cap / np.sqrt(Ls.mean(1, keepdims=True))        # cap k / sqrt(Lbar) on the common step, reached at the clock cap for the final numbers
    size = lambda: np.where(rng.uniform(size=(NS, n)) < 0.7, 1.0, rng.uniform(size=(NS, n))) * rng.choice([-1.0, 1.0], (NS, n))
    r_, rs_, keep, v, v2 = two_stages(Ls, t, k, D, c, vmin, size(), size(), th)
    keep &= np.maximum(v, v2).max(1) <= (2.0 if cap is None or cap >= t0 else 6.8)
    return float(r_[keep].max()), int(keep.sum()), float(v[keep].max()), 0.0 if rs_ is None else float(rs_[keep].max())


nb = [numbers(rng, 0.03, c, vm, t0, cap, 40000 if n == 5 else 4000, n) for (c, vm, t0, cap, n) in ((1 / 3, 0.25, 25.0, None, 5), (0.25, 0.5, 10.0, None, 5), (1 / 3, 0.25, 25.0, 60.0, 5), (0.25, 0.5, 10.0, 60.0, 5),
                                                                                          (1 / 3, 0.25, 260.0, 258.0, 60), (0.25, 0.5, 346.0, 344.0, 60))]
nc = [numbers(rng, 0.03, c, vm, t0, cap, 2000, 60, th) for (c, vm, t0, cap) in ((1 / 3, 0.25, 260.0, 258.0), (0.25, 0.5, 346.0, 344.0)) for th in (0.3, 0.8)]
line("gm-local(b) numbers that move", max(a[0] for a in nb) <= 1 + 1e-12 and min(a[1] for a in nb) > 300 and min(a[2] for a in nb[4:]) > 6, "random numbers as far from the final ones as the region allows, D = .03, any clock >= t0: (GP) holds in all %d cases (R2 t0 = 25 and R1 t0 = 10, rows of at most 2 visits, "
     "without cap or with it; 60 rows, the heaviest of up to %.1f visits, with the cap at 258 / 344, t0 = 260 / 346); 1 - largest ratio of the sides: %s" % (sum(a[1] for a in nb), max(a[2] for a in nb), ", ".join("%.1e" % (1 - a[0]) for a in nb)))
line("gm-local(c) numbers that move", max(max(a[0], a[3]) for a in nc) <= 1 and min(a[1] for a in nc) > 300, "the same with 60 rows from two passes after the cap on and rho = 1/(1 + 2 eta mu'), theta = .3 and .8: (S) and (P) hold in all %d cases; 1 - largest ratio of the sides: (P) %.1e, (S) %.1e"
     % (sum(a[1] for a in nc), 1 - max(a[0] for a in nc), 1 - max(a[3] for a in nc)))


# ---------------------------------------------------------------------------------------------------------------
# 6. Proposition gm-K: softmax
# ---------------------------------------------------------------------------------------------------------------
def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def Cmat(p):
    return np.diag(p) - np.outer(p, p)


w_mat = w_sec = w_theta = w_gersh = w_fol = -1e300
for _ in range(1000):
    K = int(rng.integers(2, 9))
    z = rng.standard_normal(K) * rng.uniform(0.2, 4)
    u = rng.standard_normal(K) * rng.uniform(0.1, 3)
    rg = u.max() - u.min()
    C0, C1 = Cmat(softmax(z)), Cmat(softmax(z + u))
    w_mat = max(w_mat, -np.linalg.eigvalsh(C0 - math.exp(-rg) * C1)[0], -np.linalg.eigvalsh(C1 - math.exp(-rg) * C0)[0])
    dp = softmax(z + u) - softmax(z)                 # entry at z, final logits z + u
    lmax = np.linalg.eigvalsh(C0)[-1]
    w_sec = max(w_sec, (dp @ dp) / (dp @ u) / (psi(rg) * lmax) - 1)
    h = np.trace(C0 @ C0) / np.trace(C0)
    w_theta = max(w_theta, lmax / h / ((1 + math.sqrt(K - 1)) / 2) - 1, h / lmax - 1)
    pm = softmax(z)
    hG = 2 * np.max(pm * (1 - pm))
    w_gersh = max(w_gersh, lmax / hG - 1, hG / (2 * lmax) - 1)
    pn = softmax(z + u)
    w_fol = max(w_fol, abs(2 * np.max(pn * (1 - pn)) - hG) / (2 * math.sqrt(dp @ dp)) - 1)
line("gm-K matrix inequality", w_mat <= 1e-12, "e^-rg(u) C(z) <= C(z+u) <= e^rg(u) C(z), rg = max u - min u; 1000 pairs, K = 2..8")
line("gm-K secant", w_sec <= 1e-9, "|dp|^2/<dp,dz> <= psi(rg(dz)) lmax(C(z)) at the entry; 1000 pairs")
line("gm-K trace ratio", w_theta <= 1e-9, "tr(C^2)/tr(C) <= lmax(C) <= (1+sqrt(K-1))/2 tr(C^2)/tr(C); 1000 points")
line("gm-K(d) safe scalar", max(w_gersh, w_fol) <= 1e-9, "lmax(C) <= 2 max_k p_k(1-p_k) <= 2 lmax(C), and this scalar changes by at most 2 |dp|; 1000 points")
ok = True
vals = []
for K in (3, 5, 10, 17, 100):
    a = (1 + math.sqrt(K - 1)) / K
    p = np.array([a] + [(1 - a) / (K - 1)] * (K - 1))
    C = Cmat(p)
    r = np.linalg.eigvalsh(C)[-1] * np.trace(C) / np.trace(C @ C)
    ok &= abs(r - (1 + math.sqrt(K - 1)) / 2) < 1e-9
    vals.append("%d: %.3f" % (K, r))
line("gm-K sharp", ok, "lmax tr(C)/tr(C^2) = (1+sqrt(K-1))/2 at p = (a, b, .., b), a = (1+sqrt(K-1))/K  [K: value  " + ", ".join(vals) + "]")
p = np.array([0.8, 0.1, 0.1])
C = Cmat(p)
h = np.trace(C @ C) / np.trace(C)
z = np.log(p)
u = 1e-4 * np.array([2.0, -1.0, -1.0])
dp = softmax(z + u) - p
r_dir = (dp @ dp) / (dp @ u)
line("gm-K counterexample", r_dir > 1.2 * h and abs(h - 0.19882) < 1e-4 and abs(r_dir - 0.24) < 1e-3,
     "K = 3, p = (.8,.1,.1): tr(C^2)/tr(C) = %.4f but the ratio needed along (2,-1,-1) is %.4f (factor %.3f)" % (h, r_dir, r_dir / h))


# ---------------------------------------------------------------------------------------------------------------
# 7. Proposition gm-wrong: before the region
# ---------------------------------------------------------------------------------------------------------------
w_wrong = w_any = -1e300
for it in range(200):
    P = POOL[it % len(POOL)]
    x, s = P.state(rng, 10 ** rng.uniform(-1.5, 0.7))
    p, eta = rng.dirichlet(3 * np.ones(P.n)), 10 ** rng.uniform(-1.5, 1.5)
    if P.lam > 0 and P.mode == "E":
        eta = min(eta, 0.3 / P.lam)
    gam, rho = eta / (P.n * p), P.rho(eta)
    e2, d2v, sec = P.parts(x, s)
    f = 1.0 + 2.0 * rng.integers(0, 2) * rng.uniform(size=P.n)           # constants: the secant curvatures, or up to 3 times larger
    M = sec * f
    Phi = e2 + np.sum((gam ** 2 + (1 - p) * 2 * gam / M) / rho * d2v)
    mean, ratios = 0.0, []
    for j in range(P.n):
        xp, sj = P.visit(x, s, j, eta, gam[j])
        s2 = s.copy()
        s2[j] = sj
        e2p, d2p, sec2 = P.parts(xp, s2)
        M2 = M.copy()
        M2[j] = sec2[j] * f[j]
        p2, t = p * rng.uniform(0.7, 1.3, P.n), rng.uniform(1.0, 3.0)    # next law of visits and next steps, chosen after the draw: (G) violated
        p2 /= p2.sum()
        g2, r2 = t * eta / (P.n * p2), P.rho(t * eta)
        th = max(1.0, np.max((g2 ** 2 + (1 - p2) * 2 * g2 / M2) / (r2 * (gam ** 2 + 2 * gam / M2))))         # 1 + theta_k, after this draw
        new = (e2p + np.sum((g2 ** 2 + (1 - p2) * 2 * g2 / M2) / r2 * d2p)) / rho
        mean += p[j] * new / th
        w_any = max(w_any, th / (max(1.0, np.max(g2 / gam)) ** 2 / r2) - 1)
    w_wrong = max(w_wrong, mean / Phi - 1)
g1, g2, p2, M = [10 ** rng.uniform(-3, 3, 100000) for _ in range(2)] + [rng.uniform(0.01, 0.99, 100000), 10 ** rng.uniform(-2, 2, 100000)]
rho = 1 - np.minimum(2 * p2 / (g2 * M + 2), p2) * rng.uniform(0, 0.999, 100000)                                       # (S) in the next stage
What = p2 * g2 ** 2 / (rho - 1 + p2)
left = What + ((1 - p2) / rho) ** rng.integers(1, 60, 100000) * (g2 ** 2 + 2 * g2 / M - What)
w_any = max(w_any, np.max(left / (np.maximum(1, g2 / g1) ** 2 / rho * (g1 ** 2 + 2 * g1 / M))) - 1)
line("gm-wrong one step", max(w_wrong, w_any) <= 1e-9, "E_k[Phi_{k+1}/(1+theta_k)] <= Phi_k with theta_k, the next steps (up to 3 times larger and more) and the next law chosen after the draw, constants = the secant curvatures or larger, 200 states; "
     "1+theta_k <= max(1, max gamma'/gamma)^2/rho', for (G) and for (P) (100000 cases)")

# ---------------------------------------------------------------------------------------------------------------
# 8. The final own step max(eta_i/2, eta_i - 3/(5 L_i)): not covered; what is known on orthogonal rows
# ---------------------------------------------------------------------------------------------------------------
def orth_exp(q, r, ell=1.0, c=1 / 3, vmin=0.25, Ta=400, Tb=1600, N=4000):
    """Exponent, between the passes Ta and Tb, of the mean square error of the entry of an orthogonal least-squares row (one coordinate, L = 1, ell times the mean curvature),
    independent draws, step raised once a pass, numbers q times too small, own step max(eta_i/2, eta_i - r/number) (r = 0: eta_i). Exact second moments."""
    def lift(a, b, c_, d):
        return np.array([[a * a, 2 * a * b, b * b], [a * c_, a * d + b * c_, b * d], [c_ * c_, 2 * c_ * d, d * d]])
    m, out = np.ones(3), {}
    for T in range(2, Tb + 1):
        v = float(vis(T, ell, vmin))
        y, p = q * c * T * ell / v, v / N
        w = max(y / 2, y - q * r) if r > 0 else y
        a, b = 1 / (1 + w), (w - p * y) / (1 + w)                       # drift by p y times the entry, then the row: x = g = (x - p y g + w g)/(1 + w)
        m = np.linalg.matrix_power(p * lift(a, b, a, b) + (1 - p) * lift(1.0, -p * y, 0.0, 1.0), N) @ m
        if T in (Ta, Tb):
            out[T] = math.log(m[2])
    return (out[Tb] - out[Ta]) / math.log(Tb / Ta)


ex = [orth_exp(q, 0.6) for q in (1.0, 15 / 14, 1.15)] + [orth_exp(3.0, 0.0)]
hv = [orth_exp(1.0, 0.6, ell, Ta=100, Tb=400) for ell in (0.2, 1.0, 4.0, 9.0, 20.0, 45.0)]
dq = [down(inv(psi, z_)) for z_ in (15 / 14, 5 / 3)]
line("final own step, orthogonal rows", ex[0] < ex[1] < -2 < ex[2] and dq == [0.13, 0.94] and max(hv) < -2, "exponent of the square error of the table, passes 400 to 1600: numbers 1, 15/14, 1.15 times too small %.2f, %.2f, %.2f; full own step, 3 times %.2f; "
     "rows at .2 to 45 times the mean, right numbers, passes 100 to 400: %s; psi^-1(15/14) = %.2f, psi^-1(5/3) = %.2f" % (*ex, ", ".join("%.2f" % e_ for e_ in hv), *dq))

print("%d statements failed; %.1f s" % (len(FAILS), time.time() - T0))
sys.exit(1 if FAILS else 0)
