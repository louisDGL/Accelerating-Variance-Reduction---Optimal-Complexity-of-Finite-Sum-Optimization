"""Checks of the statements of r10_orders.tex (random orders for the row method). One line per statement; one process; about a minute on a node.
   python3 check_orders.py        (exit code 0 when every line is ok)
Rows f_i(x) = phi_i(a_i.x), |a_i| = 1; "quad": phi = (h/2)(t-c)^2; "hub": phi = h (sqrt(1+(t-c)^2) - 1), phi'' <= h;
"kink" (gradient with corners): phi' = h max(t-c, 0) or h clip(t-c, -1, 1), the data being built from a chosen minimiser, with rows on a corner there; 0.3 <= h = L_i <= 1, L = 1.
One visit of row j with step eta: z = (x - eta m)/(1 + eta lam) + eta g_j, x+ = prox_{eta f_j}(z), g_j+ = grad f_j(x+);
variant R: m = mean of the current table; variant F: m = mean of the table before the pass; variant E: explicit step
x+ = (x - eta (grad f_j(x) - g_j + m))/(1 + eta lam), g_j+ = grad f_j(x), m as in F.  "Exact" = mean over all n! orders."""
import itertools, math, sys, time
import numpy as np
from scipy.optimize import linprog

T0 = time.time(); ALL = [True]; R2 = math.sqrt(2)
def line(tag, ok, msg):
    ALL[0] = ALL[0] and bool(ok); print(f"[{'ok' if ok else 'FAIL'}] {tag}: {msg}", flush=True)
sq = lambda v: float((v * v).sum())
rows2 = lambda V: (V * V).sum(-1)
allperm = lambda n: np.array(list(itertools.permutations(range(n))))

class Prob:
    def __init__(self, rng, n, d, kind, A=None, lam=0.0, same=False):
        self.n, self.d, self.kind, self.lam = n, d, kind, lam
        A = rng.normal(size=(n, d)) if A is None else np.array(A, float)
        self.a = A / np.linalg.norm(A, axis=1)[:, None]; self.h = rng.uniform(0.3, 1.0, n); self.h[rng.integers(n)] = 1.0; self.c = rng.normal(size=n)
        if same: self.h[:] = 1.0
        if kind == "kink": self.kinks(rng); return
        x = np.zeros(d); top = (9.0, x); stall = 0                              # minimiser by damped Newton, the point of smallest gradient is kept
        for _ in range(100):
            s1, s2 = self.d12(self.a @ x); g = s1 @ self.a / n + lam * x; H = (self.a * s2[:, None]).T @ self.a / n + np.diag(lam * np.ones(d))
            m = np.abs(g).max(); stall = 0 if m < top[0] else stall + (10 if m < 1e-11 else 1)
            if m < top[0]: top = (m, x)
            if m < 1e-15 or stall >= 40: break
            s = np.linalg.lstsq(H + 1e-14 * np.eye(d), g, rcond=None)[0]; f0 = self.F(x); st = 1.0
            while self.F(x - st * s) > f0 + 1e-16 and st > 1e-8: st /= 2
            x = x - st * s
        self.finish(top[1])
    def kinks(self, rng):                                                      # gradients r_i a_i at the minimiser with mean -lam x*: r in the kernel without ridge, any r with one
        n, h = self.n, self.h; r = np.clip(rng.normal(size=n), -1, 1) * h
        if np.all(np.asarray(self.lam) == 0):
            _, S, Vt = np.linalg.svd(self.a.T); N = Vt[(S > 1e-9).sum():]; r = N.T @ (N @ r); r = r / max(1.0, np.abs(r / h).max()); r[np.abs(r) < 1e-12] = 0.0; x = rng.normal(size=self.d)
        else: x = -(r @ self.a) / n / self.lam
        self.one = (r >= 0) & (rng.random(n) < 0.5); w = np.where(self.one & (r == 0), -rng.random(n) * (rng.random(n) < 0.5), r / h); w = np.where(~self.one & (np.abs(r) > h * (1 - 1e-12)) & (rng.random(n) < 0.5), 1.5 * np.sign(r), w)
        self.c = self.a @ x - w; self.finish(x)
    def finish(self, x):
        self.xs = x; self.gs = self.d12(self.a @ x)[0][:, None] * self.a
        M = np.abs(self.a @ self.a.T); np.fill_diagonal(M, 0); M[M < 1e-14] = 0; w, V = np.linalg.eigh(M); self.M, self.mu, self.y = M, max(w[-1], 0.0), np.abs(V[:, -1])
        if M.max() == 0: self.y = np.ones(self.n)
        self.res = np.abs(self.gs.mean(0) + self.lam * x).max()                       # gradient of F at the computed minimiser
    def phi(self, w):
        if self.kind == "kink": return self.h * np.where(self.one, np.maximum(w, 0) ** 2 / 2, np.where(np.abs(w) <= 1, w * w / 2, np.abs(w) - 0.5))
        return self.h * w * w / 2 if self.kind == "quad" else self.h * (np.sqrt(1 + w * w) - 1)
    def F(self, x): return self.phi(self.a @ x - self.c).mean() + (self.lam * x * x).sum() / 2      # lam: a number, or a vector (diagonal ridge, as in a fixed metric)
    def d12(self, t):
        w = t - self.c
        if self.kind == "kink": return self.h * np.where(self.one, np.maximum(w, 0), np.clip(w, -1, 1)), self.h * np.where(self.one, w > 0, np.abs(w) < 1)
        return (self.h * w, self.h + 0 * w) if self.kind == "quad" else (self.h * w / np.sqrt(1 + w * w), self.h / (1 + w * w) ** 1.5)
    def run(self, x0, g0, eta, perms, var):
        """all orders at once: final points (K,d), final tables (K,n,d), points produced by the visit of each row (K,n,d)"""
        K, T = perms.shape; r = np.arange(K); x = np.tile(x0, (K, 1)); G = np.tile(g0, (K, 1, 1)); pts = np.zeros((K, self.n, self.d)); m = g0.mean(0)
        for t in range(T):
            j = perms[:, t]; a = self.a[j]; h = self.h[j]; k = eta * h
            if var == "E":                                                     # explicit step, mean frozen, entry = gradient at the point before the step
                w = (a * x).sum(1) - self.c[j]; s = h * w if self.kind == "quad" else h * w / np.sqrt(1 + w * w) if self.kind == "hub" else h * np.where(self.one[j], np.maximum(w, 0), np.clip(w, -1, 1))
                x = (x - eta * (s[:, None] * a - G[r, j] + m)) / (1 + eta * self.lam); G[r, j] = s[:, None] * a; continue
            z = (x - eta * (m if var == "F" else G.mean(1))) / (1 + eta * self.lam) + eta * G[r, j]; b = (a * z).sum(1) - self.c[j]; w = b / (1 + k)
            if self.kind == "hub":
                for _ in range(40): q = np.sqrt(1 + w * w); w = w - (w + k * w / q - b) / (1 + k / q ** 3)   # monotone Newton (concave on each side of 0)
                s = h * w / np.sqrt(1 + w * w)
            elif self.kind == "kink": s = h * np.where(self.one[j], np.maximum(w, 0), np.clip(w, -1, 1))     # w = b/(1+k) where the row is quadratic, saturated or zero elsewhere
            else: s = h * w
            x = z - eta * s[:, None] * a; G[r, j] = s[:, None] * a; pts[r, j] = x
        return x, G, pts

def make_rows(rng, n, mode):
    if mode == 0: return np.eye(n)[rng.permutation(n)], n                      # orthogonal rows
    if mode == 1: d = n + 2; return np.eye(d)[:n] + 0.05 * rng.normal(size=(n, d)), d      # weakly coherent
    if mode == 2: d = max(2, n - 1); return rng.normal(size=(n, d)), d         # any rows
    A = np.zeros((n, n)); A[:, 0] = 1; return A + 0.2 * rng.normal(size=(n, n)), n         # nearly parallel
def positions(perms): q = np.empty(perms.shape); np.put_along_axis(q, perms, np.arange(1, perms.shape[1] + 1)[None], 1); return q
rng = np.random.default_rng(20261225); KINDS = ("quad", "hub", "kink"); skipped = [0]
def problem(rng, n, d, k, A, lam=0.0):                                          # k-th kind of rows; a kinked problem whose minimiser was not found to 1e-11 is replaced by a quadratic one
    P = Prob(rng, n, d, KINDS[k % 3], A, lam)
    if P.res > 1e-11: skipped[0] += 1; P = Prob(rng, n, d, "quad", A, lam)
    return P

# ---------------------------------------------------------------- 1. variant F: exact identity, and the inequality (F) of one pass
eid = w1 = w2 = 0.0; cnt = 0
for trial in range(1500):
    n = 2 + trial % 4; A, d = make_rows(rng, n, (trial // 4) % 4); u = 10 ** rng.uniform(-2, 2.5); lam = [0.0, 10 ** rng.uniform(-3, 1) / u, 10 ** rng.uniform(-3, 1, d) / u][trial % 3]; eta = u
    P = problem(rng, n, d, trial // 16, A, lam); perms = allperm(n); beta = R2 if trial % 2 else rng.uniform(0.3, 5)
    x0 = P.xs + rng.normal(size=d) * 10 ** rng.uniform(-2, 2); g = P.gs + (rng.normal(size=(n, d)) if trial % 5 else rng.normal(size=n)[:, None] * P.a) * 10 ** rng.uniform(-1, 1)
    xn, G, pts = P.run(x0, g, eta, perms, "F"); e0 = x0 - P.xs; D = g - P.gs; Dp = G - P.gs; Q = sq(D); Qp = rows2(Dp).sum(1).mean(); Gf = (1 + eta * np.min(lam)) ** n
    if trial % 3 == 0: eid = max(eid, np.abs(xn - (x0 - eta * G.sum(1))).max() / (1 + np.abs(x0).max() + eta * np.abs(G).max()))
    lhs = rows2(xn - P.xs).mean() + eta ** 2 * ((1 + 2 / u) / Gf - 1 / beta) * Qp; rhs = sq(e0) / Gf + eta ** 2 * (2 + beta / 2) * Q; w1 = max(w1, lhs / rhs); cnt += 1
    xi = D - D.mean(0); j = perms                                              # the bias of the order, against its bound
    bias = 0.0
    for k in range(1, n): i = perms[:, k - 1]; bias += abs(((pts[np.arange(len(perms)), i] - P.xs) * xi[perms[:, k]]).sum(1).mean())
    w2 = max(w2, 2 * eta * bias / (eta ** 2 * (1 + beta / 2) * sq(xi) + eta ** 2 / beta * Qp))
line("go-F(1)", eid < 1e-9 and w1 <= 1 + 1e-9 and w2 <= 1 + 1e-9, f"variant F, any table, three kinds of rows, L_i unequal, ridge zero, a number (eta lam up to 10) or a diagonal matrix (G from the smallest), n = 2..5, exact: inequality (F), largest left/right {w1:.4f}; "
     f"sum of the biases / its bound at most {w2:.4f} ({cnt} states); without ridge x_n = x_0 - eta sum_i grad f_i(x_(i)) for every order, relative error {eid:.1e}")

# ---------------------------------------------------------------- 2. variant F: the potentials without and with a ridge
w1 = w2 = 0.0; b1 = b2 = 0
for trial in range(1500):
    n = 2 + trial % 4; A, d = make_rows(rng, n, (trial // 4) % 4); ridge = trial % 2; perms = allperm(n)
    lam = 10 ** rng.uniform(-3, 0.5) if ridge else 0.0; eta = min(9 / 20, 1 / (4 * n * lam)) if ridge else rng.uniform(0.02, 1) * 2 * (R2 - 1); P = problem(rng, n, d, trial // 16, A, lam)
    x0 = P.xs + rng.normal(size=d) * 10 ** rng.uniform(-2, 2); g = P.gs + (rng.normal(size=(n, d)) if trial % 5 else rng.normal(size=n)[:, None] * P.a)
    xn, G, _ = P.run(x0, g, eta, perms, "F"); Gf = (1 + eta * lam) ** n; om = 2 * Gf + math.sqrt(Gf / 2) if ridge else 2 + 1 / R2
    old = sq(x0 - P.xs) + om * eta ** 2 * sq(g - P.gs); Qp = rows2(G - P.gs).sum(1).mean(); new = rows2(xn - P.xs).mean() + om * eta ** 2 * Qp
    if ridge: w2 = max(w2, new * Gf / old); b2 += 1
    else: w1 = max(w1, (new + eta ** 2 * (2 / eta - 1 - R2) * Qp) / old); b1 += 1
line("go-F(2)", w1 <= 1 + 1e-9 and w2 <= 1 + 1e-9, f"variant F, exact: (a) no ridge, eta L <= 2(sqrt2 - 1) = {2 * (R2 - 1):.4f}: (E Ups+ + eta^2 s E Q')/Ups at most {w1:.4f} ({b1} states); "
     f"(b) ridge, eta = min(9/(20 L), 1/(4 n lam)): (1 + eta lam)^n E Ups+/Ups at most {w2:.4f} ({b2} states)")

# ---------------------------------------------------------------- 3. variant F: function values
w1 = w2 = w3 = w4 = 0.0; Cu = lambda u: max(1.0, 48 * u / (1 / u - 1 - R2))
for trial in range(800):
    n = 2 + trial % 4; A, d = make_rows(rng, n, (trial // 4) % 4); P = problem(rng, n, d, trial // 16, A); eta = rng.uniform(0.02, 0.99) * (R2 - 1); perms = allperm(n); r = np.arange(len(perms))
    x0 = P.xs + rng.normal(size=d) * 10 ** rng.uniform(-1.5, 1.5); g = P.gs + (rng.normal(size=(n, d)) if trial % 5 else rng.normal(size=n)[:, None] * P.a) * 10 ** rng.uniform(-1.5, 1)
    xn, G, pts = P.run(x0, g, eta, perms, "F"); D = g - P.gs; Q = sq(D); Qx = Q - n * sq(D.mean(0)); qp = rows2(G - P.gs); Qp = qp.sum(1).mean(); tot = val_ = 0.0; ws = P.a @ P.xs - P.c
    for k in range(n):
        j = perms[:, k]; X = pts[r, j]; W = X @ P.a.T - P.c; B = P.phi(W) - P.phi(ws) - ((X - P.xs) @ P.gs.T)       # phi_i(e_K) for all rows i
        Ak = B[r, j].mean(); gap = B.mean(); tot += Ak; val_ += gap; w2 = max(w2, gap / (2 * Ak + 16 * eta ** 2 * (Qx / n + qp[r, j].mean() + Qp / n)))
    gx = P.d12(P.a @ x0)[0][:, None] * P.a - P.gs; F0 = P.F(x0) - P.F(P.xs); w3 = max(w3, sq(gx) / (2 * n * F0) if F0 > 1e-6 else 0.0)                 # table taken at x_0
    w1 = max(w1, (rows2(xn - P.xs).mean() + 2 * eta * tot + eta ** 2 * (1 + 1 / eta - 1 / R2) * Qp) / (sq(x0 - P.xs) + eta ** 2 * (2 + 1 / R2) * Q)); w4 = max(w4, eta * val_ / (Cu(eta) * (sq(x0 - P.xs) + eta ** 2 * (2 + 1 / R2) * Q) + 16 * eta ** 3 * Q))
far_ = lambda n, u: Cu(u) * (1 / (u * n) + (2 + 1 / R2) * u) + 16 * u * u                     # bound (c) in units of L |x_0 - x*|^2 / N, table taken at x_0
first = next(n for n in range(2, 99) if min(far_(n, u) for u in np.geomspace(1e-3, 0.4, 2000)) < 3 / R2)
line("go-F(3)", max(w1, w2, w4) <= 1 + 1e-9 and w3 <= 1 + 1e-6 and Cu(0.12) == 1 and Cu(1 / 3) < 27.4 and first == 6, f"variant F, eta L < sqrt2 - 1, exact: inequality with the function values, largest left/right {w1:.4f}; E F(x_K) - F* against 2 A_K + 16 L eta^2 (Q_xi/n + q'_K + Q'/n), "
     f"every K: at most {w2:.4f} (800 states); one pass against (C(u) Ups_0 + 16 u eta^2 Q_0)/(eta n): at most {w4:.4f}, C(0.12) = {Cu(0.12):.3f}, C(1/3) = {Cu(1 / 3):.2f}; table taken at x_0: Q/(2 n L (F(x_0) - F*)) at most {w3:.4f}; "
     f"u = 1/10: constants {Cu(0.1) / 0.1:.1f} L/n and {(2 + 1 / R2 + 1.6) * 0.2:.3f}; in |x_0 - x*|^2 alone below 3/sqrt2 from n = {first} on; x sqrt n at n = 100, 1e6: " + ", ".join(f"{math.sqrt(n) * min(far_(n, u) for u in np.geomspace(1e-4, 0.4, 4000)):.2f}" for n in (100, 10 ** 6)))

# ---------------------------------------------------------------- 3b. explicit steps with the mean frozen during the pass
w0 = w1 = w2 = 0.0; b1 = b2 = 0
for trial in range(1500):
    n = 2 + trial % 4; A, d = make_rows(rng, n, (trial // 4) % 4); mode = trial % 3; perms = allperm(n); beta = rng.uniform(0.3, 5)
    lam = 0.0 if mode == 0 else 10 ** rng.uniform(-3, 0.5, d if mode == 2 else None); eta = rng.uniform(0.02, 1) * 2 / (5 + R2) if mode == 0 else min(1 / 4, 1 / (13 * n * lam)) if mode == 1 else rng.uniform(0.02, 1); P = problem(rng, n, d, trial // 16, A, lam)
    x0 = P.xs + rng.normal(size=d) * 10 ** rng.uniform(-2, 2); g = P.gs + (rng.normal(size=(n, d)) if trial % 5 else rng.normal(size=n)[:, None] * P.a); xn, G, _ = P.run(x0, g, eta, perms, "E")
    G2 = (1 + eta * np.min(lam)) ** (2 * n); D = g - P.gs; X = sq(D - D.mean(0)); Qp = rows2(G - P.gs).sum(1).mean(); en = rows2(xn - P.xs).mean(); e0 = sq(x0 - P.xs)
    w0 = max(w0, (en + eta ** 2 * ((2 / eta - 2) / G2 - 1 / beta) * Qp) / (e0 / G2 + eta ** 2 * (3 + beta / 2) * X))
    if mode < 2:
        om = 3 * G2 + math.sqrt(math.sqrt(G2) ** 2 / 2); rt = G2 * (en + om * eta ** 2 * Qp) / (e0 + om * eta ** 2 * sq(D))
        if mode: w2 = max(w2, rt); b2 += 1
        else: w1 = max(w1, rt); b1 += 1
line("go-E", w0 <= 1 + 1e-9 and w1 <= 1 + 1e-9 and w2 <= 1 + 1e-9, f"explicit steps, mean frozen, any table, three kinds of rows, exact: inequality (E) for eta L <= 1, ridge zero, a number or a diagonal matrix, largest left/right {w0:.4f} (1500 states); potential: no ridge, eta L <= 2/(5 + sqrt2) = {2 / (5 + R2):.4f}, "
     f"ratio at most {w1:.4f} ({b1} states); ridge, eta = min(1/(4 L), 1/(13 n lam)): (1 + eta lam)^(2n) E Ups+/Ups at most {w2:.4f} ({b2} states)")

# ---------------------------------------------------------------- 3c. many rows: the same two inequalities at the largest steps, mean over sampled orders, states moved towards the worst case
res = {}; worst_g = 0.0
for var, u, om in (("F", 2 * (R2 - 1), 2 + 1 / R2), ("E", 2 / (5 + R2), 3 + 1 / R2)):
    top = (0.0, 0.0)
    for trial in range(12):
        n = 40; d = (2, 5, 40)[trial % 3]; A = rng.normal(size=(n, d)); A[:, 0] += (0, 2)[trial % 2] * math.sqrt(d); P = Prob(rng, n, d, ("quad", "hub")[(trial // 2) % 2], A, same=True); worst_g = max(worst_g, np.abs(P.gs.mean(0)).max())
        ords = lambda K: np.argsort(rng.random((K, n)), axis=1); e = rng.normal(size=d); D = rng.normal(size=n)[:, None] * P.a
        for it in range(25):                                                   # iterate the pass itself: the state left by a random pass is close to the slowest direction of the method
            x1, G1, _ = P.run(P.xs + e, P.gs + D, u, ords(1), var); e, D = x1[0] - P.xs, G1[0] - P.gs; c = 1 / math.sqrt(sq(e) + u * u * sq(D)); e, D = e * c, D * c
            if it % 5 == 4:
                xn, G, _ = P.run(P.xs + e, P.gs + D, u, ords(1500), var); v = (rows2(xn - P.xs) + om * u * u * rows2(G - P.gs).sum(1)) / (sq(e) + om * u * u * sq(D)); top = max(top, (v.mean(), v.std() / math.sqrt(len(v))))
    res[var] = top
line("go-many", worst_g < 1e-12 and all(m <= 1 + 3 * se for m, se in res.values()), "n = 40, largest steps without ridge, 60 states each, 1500 sampled orders: largest mean ratio of the potential, implicit " + "{:.4f} +- {:.4f}".format(*res["F"]) + ", explicit " + "{:.4f} +- {:.4f}".format(*res["E"]))

# ---------------------------------------------------------------- 4. least squares, variant F: the bias as a quadratic form, and the weight one
def Smean(P_, idx):                                                            # S(W) = mean over the orders of W of I + P1 + P2 P1 + ... ; S(W) = I + mean_t S(W minus t) P_t
    M = len(idx); d = P_[0].shape[0]; memo = {0: np.eye(d)}
    for mask in range(1, 1 << M):
        ts = [t for t in range(M) if mask >> t & 1]; memo[mask] = np.eye(d) + sum(memo[mask ^ (1 << t)] @ P_[idx[t]] for t in ts) / len(ts)
    return memo[(1 << M) - 1]
err = 0.0; lowest = 9.0; w1 = 0.0
for trial in range(60):
    n = 2 + trial % 4; A, d = make_rows(rng, n, trial % 4); P = Prob(rng, n, d, "quad", A); eta = 10 ** rng.uniform(-1, 2); perms = allperm(n); r = np.arange(len(perms))
    x0 = P.xs + rng.normal(size=d); g = P.gs + rng.normal(size=(n, d)); _, G, pts = P.run(x0, g, eta, perms, "F"); xi = g - g.mean(0) - (P.gs - P.gs.mean(0)); P_ = [np.eye(d) - eta * h / (1 + eta * h) * np.outer(a, a) for a, h in zip(P.a, P.h)]
    true = sum(((pts[r, perms[:, k - 1]] - P.xs) * xi[perms[:, k]]).sum(1).mean() for k in range(1, n)); form = 0.0
    for p in perms:                                                            # i = position, l = a later row, W = the other later rows
        e = x0 - P.xs
        for i in range(n - 1):
            z = lambda j: P_[j] @ (e + eta * xi[j]); s = lambda j: P.h[j] * (P.a[j] @ z(j)) * P.a[j]
            for l in p[i + 1:]:
                W = [t for t in p[i + 1:] if t != l]; S = Smean(P_, W); v = xi[p[i]] - xi[l]; form -= eta / (2 * n) * v @ S @ (v - s(p[i]) + s(l)) / (len(perms) * (n - 1 - i)); lowest = min(lowest, np.linalg.eigvalsh((S + S.T) / 2)[0]); err = max(err, np.abs(S - S.T).max())
            e = z(p[i])
    err = max(err, abs(form - true) / (1 + abs(true)))
def pass_mats(A, u, perms, var):                                               # least squares, L_i = 1, table along the rows: matrices of a pass on (e, s), all orders
    n, d = A.shape; N = d + n; K = len(perms); M = np.tile(np.eye(N), (K, 1, 1)); r = np.arange(K); fr = np.zeros((d, N)); fr[:, d:] = A.T
    for t in range(n):
        j = perms[:, t]; a = A[j]; old = M[r, d + j].copy(); Z = M[:, :d] - (u / n) * (fr if var == "F" else A.T @ M[:, d:]) + u * a[:, :, None] * old[:, None, :]
        s = np.einsum('ki,kim->km', a, Z) / (1 + u); M[:, :d] = Z - u * a[:, :, None] * s[:, None, :]; M[r, d + j] = s
    return M
def forms(A, u): n, d = A.shape; N = d + n; E = np.eye(N)[:d]; D = np.zeros((d, N)); D[:, d:] = u * A.T; W = np.diag(np.r_[np.zeros(d), u * u * np.ones(n)]); C = E.T @ D; return np.stack([E.T @ E, C + C.T, D.T @ D, W])
def decrease(A, u, perms, var):                                                # (form - mean of the form after a pass) for |e|^2, 2 eta <e,S>, eta^2 |S|^2, eta^2 Q, in the scaled variables (e, eta s)
    F = forms(A, u); M = pass_mats(A, u, perms, var); T = np.stack([(np.swapaxes(M, 1, 2) @ (f @ M)).mean(0) for f in F]); s = np.r_[np.ones(A.shape[1]), np.ones(len(A)) / u]
    return (F - T) * s[:, None] * s[None], F * s[:, None] * s[None]
low = 9.0
for trial in range(200):
    n = 2 + trial % 4; A, d = make_rows(rng, n, (trial // 4) % 4); A = A / np.linalg.norm(A, axis=1)[:, None]; u = 4.0 if trial % 2 else rng.uniform(0.1, 4); X, _ = decrease(A, u, allperm(n), "F"); low = min(low, np.linalg.eigvalsh(X[0] + X[3])[0])
low8 = 9.0
for trial in range(300):
    M = 3 + trial % 6; d = 2 + trial % 3; a = rng.normal(size=(M, d)) + (0, 2)[trial % 2] * np.eye(d)[0]; a /= np.linalg.norm(a, axis=1)[:, None]; S = Smean([np.eye(d) - rng.uniform(0.5, 1) * np.outer(v, v) for v in a], list(range(M))); low8 = min(low8, np.linalg.eigvalsh((S + S.T) / 2)[0])
line("go-S", err < 1e-9 and lowest > 0 and low > -1e-9 and low8 > 1 - 1e-9, f"variant F, least squares: bias = -(eta/2n) sum E <v, S (v - delta)> with S symmetric (relative error {err:.1e}), smallest eigenvalue of S met {lowest:.4f} (n <= 5), {low8:.4f} with 3 to 8 later rows (300 random sets); "
     f"|e|^2 + eta^2 Q for u <= 4: smallest eigenvalue of the decrease {low:.1e} (200 sets of rows)")

# ---------------------------------------------------------------- 4b. exact worst states (least squares, any table), rows moved by a hill climbing (test of the referee, own code for a pass)
def pass_map(H, eta, lam, order, var):                                         # matrix of a pass on (e, d_1..d_n), d_i in R^d
    n, d = len(H), len(H[0]); N = d * (n + 1); I = np.eye(d); q = 1 / (1 + eta * lam); X = np.eye(N); E = X[:d].copy(); D = [X[d * (i + 1):d * (i + 2)].copy() for i in range(n)]; m = sum(D) / n
    for j in order:
        if var == "E": new = H[j] @ E; E = q * (E - eta * (new - D[j] + m)); D[j] = new
        else: E = np.linalg.solve(I + eta * H[j], q * (E - eta * m) + eta * D[j]); D[j] = H[j] @ E
    return np.vstack([E] + D)
def worst_state(x, n, d, eta, lam, var, om):                                   # largest E Ups_+ / Ups over all states; rank-one rows with L_i <= 1
    T = x.reshape(n, d + 1); a = T[:, :d] / np.linalg.norm(T[:, :d], axis=1)[:, None]; h = np.minimum(1, 0.5 + np.abs(T[:, d])); H = [h[i] * np.outer(a[i], a[i]) for i in range(n)]
    w = np.r_[np.ones(d), np.full(n * d, om * eta ** 2)]; A = sum((M.T * w) @ M for M in (pass_map(H, eta, lam, o, var) for o in itertools.permutations(range(n)))) / math.factorial(n); r = w ** -0.5
    return np.linalg.eigvalsh(A * r * r[:, None])[-1]
def climb(f, dim, its, starts=2):
    best = -9.0
    for _ in range(starts):
        x = rng.normal(size=dim); v = f(x); s = 0.5
        for _ in range(its):
            y = x + s * rng.normal(size=dim) * (rng.random(dim) < 0.5); w = f(y)
            if w > v: x, v = y, w; s = min(1.0, 1.3 * s)
            else: s = max(1e-3, 0.93 * s)
        best = max(best, v)
    return best
ND = ((2, 2), (3, 2)); oF, oE = 2 + 1 / R2, 3 + 1 / R2; val = {}
for tag, var, u, om in (("(a)", "F", 2 * (R2 - 1), oF), ("F u=1", "F", 1.0, oF), ("F u=2", "F", 2.0, oF), ("go-E", "E", 2 / (5 + R2), oE), ("E u=0.4", "E", 0.4, oE), ("E u=0.5", "E", 0.5, oE)): val[tag] = max(climb(lambda x: worst_state(x, n, d, u, 0.0, var, om), n * (d + 1), 150) for n, d in ND)
def ridge_ratio(x, n, d, var):
    lam = 10 ** (2 * math.tanh(x[-1]) - 1); eta = min(9 / 20, 1 / (4 * n * lam)) if var == "F" else min(1 / 4, 1 / (13 * n * lam)); G = (1 + eta * lam) ** n
    return worst_state(x[:-1], n, d, eta, lam, var, 2 * G + math.sqrt(G / 2)) * G if var == "F" else worst_state(x[:-1], n, d, eta, lam, var, 3 * G * G + G / R2) * G * G
for var in "FE": val["ridge " + var] = max(climb(lambda x: ridge_ratio(x, n, d, var), n * (d + 1) + 1, 150) for n, d in ND)
def psi_ratio(x, n, d):                                                        # Theorem go-B, table along the rows, L_i = 1: largest (E Psi_+ + eta^2 s E Q')/Psi when (GR) holds with s >= 0
    A = x[:n * d].reshape(n, d); A = A / np.linalg.norm(A, axis=1)[:, None]; u = 10 ** (2 * math.tanh(x[-1])); C = np.abs(A @ A.T) - np.eye(n); mu = max(np.linalg.eigvalsh(C)[-1], 0); cb = (n - 1) / (2 * n); vn = (n + 1) / (12 * n); om = vn + 3 * mu / 8
    rho = 1 + max(0.0, math.tanh(x[-2])) * (1 / cb - 1) * 0.99; s = min(t * (2 / u + 2 - t - (1 + rho / 2) * mu) for t in (1 - rho * cb, 1 + (2 - rho) * cb)) - rho ** 2 * om
    if s < 0: return s                                                         # pushed back towards the domain of the theorem
    F = forms(A, u); M = pass_mats(A, u, allperm(n), "R"); W1 = F[0] + rho * cb * F[1] + rho ** 2 * cb ** 2 * F[2] + (rho ** 2 * om + s) * F[3]; W0 = F[0] + cb * F[1] + cb ** 2 * F[2] + om * F[3]
    Li = np.linalg.inv(np.linalg.cholesky(W0)); return np.linalg.eigvalsh(Li @ (np.swapaxes(M, 1, 2) @ (W1 @ M)).mean(0) @ Li.T)[-1]
val["go-B"] = max(climb(lambda x: psi_ratio(x, n, d), n * d + 2, 400, 3) for n, d in ((2, 2), (3, 3), (4, 3)))
line("go-worst", all(val[k] <= 1 + 1e-7 for k in ("(a)", "go-E", "ridge F", "ridge E", "go-B")) and val["F u=2"] > 1.2 and val["E u=0.5"] > 1.1, "exact worst state over all tables (go-B: tables along the rows), rows by hill climbing, n = 2, 3 (go-B: 4), least squares: factor of the potential " + ", ".join(f"{k} {v:.4f}" for k, v in val.items()))

# ---------------------------------------------------------------- 5. variant R: one visit in the dual, identities of a pass, variance of the virtual point
e0_ = e1 = e2 = e3 = e4 = 0.0
for trial in range(80):
    n = 2 + trial % 4; P = Prob(rng, n, 1 + trial % 4, ("quad", "hub")[trial % 2]); eta = 10 ** rng.uniform(-2, 2); perms = allperm(n); cb = (n - 1) / (2 * n); vn = (n + 1) / (12 * n)
    x0 = P.xs + rng.normal(size=P.d); g = P.gs + rng.normal(size=(n, P.d)); x1, G1, _ = P.run(x0, g, eta, perms[:, :1], "R")
    e0_ = max(e0_, np.abs(x1 - (x0 + eta * g.sum(0) - eta * g.mean(0) - eta * G1.sum(1))).max() / (1 + eta))          # x+ = y+ - eta sum g+
    k = rng.integers(len(perms)); xn, G, pts = P.run(x0, g, eta, perms, "R"); C = 1 - positions(perms) / n; D = g - P.gs; e0 = x0 - P.xs; et = e0 + eta * C @ D
    e4 = max(e4, abs(rows2(et).mean() - sq(e0 + eta * cb * D.sum(0)) - eta ** 2 * vn * (sq(D) - n * sq(D.mean(0)))) / (1 + rows2(et).mean()))
    c = C[k]; dp = G[k] - P.gs; ep = pts[k] - P.xs; et = et[k]; e1 = max(e1, np.abs(xn[k] - P.xs - et + eta * (1 + c) @ dp).max() / (1 + eta))
    bef = c[None, :] >= c[:, None]; pred = et - eta * ((1 + c[None, :] - c[:, None]) * bef) @ dp - eta * ((1 - c[:, None] + c[None, :]) * ~bef) @ D; e2 = max(e2, np.abs(ep - pred).max() / (1 + eta))
    th = rng.uniform(0.2, 1.8, n); GG = dp @ dp.T; GD = dp @ D.T; T1 = th[:, None] * (th[None, :] - 1 - c[None, :] + c[:, None]) * (c[None, :] > c[:, None]); T2 = th[:, None] * (1 - c[:, None] + c[None, :]) * ~bef
    rhs = sq(et) - 2 * eta * th @ (ep * dp).sum(1) - eta ** 2 * (th * (2 - th)) @ np.diag(GG) + 2 * eta ** 2 * (T1 * GG).sum() - 2 * eta ** 2 * (T2 * GD).sum(); lhs = sq(et - eta * th @ dp); e3 = max(e3, abs(lhs - rhs) / (1 + sq(et) + eta ** 2 * sq(dp)))
line("go-pass", max(e0_, e1, e2, e3, e4) < 1e-9, f"variant R, any table: dual reading of a visit {e0_:.0e}; end of the pass {e1:.0e}, points of the visits {e2:.0e}, identity with any multipliers {e3:.0e}, "
     f"variance of the virtual point over the orders {e4:.0e} (relative errors, 80 states)")

# ---------------------------------------------------------------- 6. variant R: the potential of Theorem A can increase, at every step: rows of common cosine c, exact table, a_i.x_0 = 1
def common(n, u, c):                                                           # factor of the potential, sequences s_k and sigma_k of the proof
    s = np.zeros(n); sg = T = 0.0; sig_ = np.zeros(n)
    for k in range(n): s[k] = (1 - u * c * (sg + T / n)) / (1 + u); sg += s[k]; T += sg; sig_[k] = sg
    y = (2 - np.arange(1, n + 1) / n) * s; Y = y.sum(); x0 = n / (1 + (n - 1) * c)
    return (x0 - 2 * u * Y + u * u * (c * Y * Y + (1 - c) * sq(y)) + (u * u + 2 * u * (1 - 1 / n)) * sq(s)) / x0, s, sig_
e1 = e2 = e3 = e4 = spread = 0.0; incr = True
for n in (2, 3, 4, 5, 8):
    perms = allperm(n) if n < 5 else np.array([rng.permutation(n) for _ in range(40)])
    for u in (0.3, 1.0, 4.9, 40.0):                                             # (5 is exactly the border of (a) for n = 5)
        for c in (0.0, 0.1, 0.5, 0.9):
            P = Prob(rng, n, n, "quad", np.linalg.cholesky(np.full((n, n), c) + (1 - c) * np.eye(n))); P.h[:] = 1.0; P.c[:] = 0; P.xs[:] = 0; P.gs[:] = 0; x0 = np.linalg.solve(P.a, np.ones(n)); val = {}
            for var in "RF": xn, G, _ = P.run(x0, np.zeros((n, n)), u, perms, var); val[var] = (rows2(xn) + (u * u + 2 * u * ((1 - 1 / n) if var == "R" else 1)) * rows2(G).sum(1)) / sq(x0)
            f, s_, sg = common(n, u, c); spread = max(spread, np.ptp(val["R"])); e1 = max(e1, np.abs(val["R"] - f).max()); e2 = max(e2, np.abs(val["F"] - 1).max())
            if c == 0: e3 = max(e3, abs(f - 1 - u * (u * (n - 1) * (2 * n - 1) / (6 * n * n) - (n + 1) / n) / (1 + u) ** 2)); incr &= (f > 1) == (u > 6 * n * (n + 1) / ((n - 1) * (2 * n - 1)))
            else: e4 = max(e4, (sg * u * c).max() - 1, -(sg * u * c).min(), (np.abs(s_ - (1 - u * c / (1 + u)) ** np.arange(n) / (1 + u)) * u * c * n).max() - 1)
far = max(abs(common(20000, u, c)[0] / (1 + 3 * u * (1 - c) / (2 + 2 * u - u * c)) - 1) for u in (0.1, 1.0, 10.0) for c in (0.1, 0.5, 0.9))
def border(n):                                                                 # smallest step at which the factor crosses one, over a grid of cosines
    best = 99.0
    for c in np.geomspace(0.05, 0.95, 30):
        lo, hi = 1e-2, min(60.0, best)
        if common(n, hi, c)[0] <= 1: continue
        for _ in range(22): mid = math.sqrt(lo * hi); lo, hi = (lo, mid) if common(n, mid, c)[0] > 1 else (mid, hi)
        best = min(best, hi)
    return best
bd = [border(n) for n in (2, 3, 4, 5, 6, 7, 8, 20, 100)]
line("go-A", max(e1, e2, e3, spread) < 1e-9 and e4 < 1e-9 and incr and far < 0.002, f"variant R, rows of common cosine c, exact table: potential of Theorem A after / before a pass equals the recursion of the proof ({e1:.0e}) and is the same for all orders ({spread:.0e}); closed form for c = 0 ({e3:.0e}), above one iff u > 6n(n+1)/((n-1)(2n-1)); "
     f"0 <= u c sigma_k <= 1 and |s_k - (1-p)^(k-1)/(1+u)| <= 1/(u c n) (excess {e4:.0e}); n = 20000 against the limit 1 + 3u(1-c)/(2+2u-uc): relative distance at most {far:.4f}; F from the same state: |e|^2 + (eta^2 + 2 eta/L) Q unchanged ({e2:.0e}); increase from u = " + ", ".join(f"{b:.2f}" for b in bd) + " for n = 2..8, 20, 100")

# ---------------------------------------------------------------- 6b. variant R: table errors orthogonal to the rows, any weight; exact table, other weights, few rows among many zero rows
e1 = e2 = 0.0
for n in (2, 3, 4, 5, 9):
    for u in (0.01, 0.3, 3.0, 100.0):
        for w in (0.2, 1.0, 1 + 2 * (1 - 1 / n) / u, 30.0):
            P = Prob(rng, n, 3, "quad", np.c_[rng.normal(size=(n, 2)), np.zeros(n)]); P.h[:] = 1.0; P.c[:] = 0; P.xs[:] = 0; P.gs[:] = 0; dl = np.array([0, 0, 1.0]); x0 = 2 * w * n * u / (n - 1) * dl; g = np.tile(dl, (n, 1))
            pm = np.array([rng.permutation(n) for _ in range(20)]); V = lambda x, G: rows2(x) + w * u * u * rows2(G).sum(1); xn, G, _ = P.run(x0, g, u, pm, "R"); f = V(xn, G) / V(x0[None], g[None]); e1 = max(e1, np.abs(f / (1 + (n - 1) ** 2 / (4 * w * n)) - 1).max())
            if abs(w - 1 - 2 * (1 - 1 / n) / u) < 1e-12: e2 = max(e2, np.abs(f - 1 - (n - 1) ** 2 * u / (4 * (n * u + 2 * (n - 1)))).max() / f.max())
def fam(n, u, c, var="R"):                                                              # states (alpha x_0, eta d_i = t a_i), rows of common cosine c (array): forms |e|^2, 2 eta <e,S>, eta^2 |S|^2, eta^2 Q after and before a pass, by Lemma go-pass
    c = np.atleast_1d(np.asarray(c, float)); C = len(c); cl = 1 - np.arange(1, n + 1) / n; W = np.zeros((2, n, C)); S = np.zeros((2, n, C)); tail = np.r_[np.cumsum(cl[::-1])[::-1][1:], 0.0]
    for b in (0, 1):
        s0 = np.zeros(C); s1 = np.zeros(C)
        for k in range(n):
            if var == "F": s = (1 - b + b * (1 + k * c - (k + 1) / n * (1 + (n - 1) * c)) - c * u * s0) / (1 + u); S[b, k] = u * s; s0 = s0 + s; continue
            s = (1 - b + b * ((1 - c) * cl[k] + c * cl.sum() - c * ((1 - cl[k]) * (n - 1 - k) + tail[k])) - c * u * ((1 - cl[k]) * s0 + s1)) / (1 + u); S[b, k] = u * s; s0 = s0 + s; s1 = s1 + cl[k] * s
        W[b] = b * cl[:, None] - (1 + cl[:, None]) * S[b] if var == "R" else -S[b]
    x2 = n / (1 + (n - 1) * c); A = np.zeros((4, C, 2, 2)); B = np.zeros((4, C, 2, 2)); dot = lambda p, q: c * p.sum(0) * q.sum(0) + (1 - c) * (p * q).sum(0)
    for a in (0, 1):
        for b in (0, 1):
            A[0, :, a, b] = (1 - a) * (1 - b) * x2 + (1 - a) * W[b].sum(0) + (1 - b) * W[a].sum(0) + dot(W[a], W[b]); A[2, :, a, b] = dot(S[a], S[b]); A[3, :, a, b] = (S[a] * S[b]).sum(0)
            A[1, :, a, b] = (1 - a) * S[b].sum(0) + dot(W[a], S[b]) + (1 - b) * S[a].sum(0) + dot(W[b], S[a])
    B[0, :, 0, 0] = x2; B[1, :, 0, 1] = B[1, :, 1, 0] = n; B[2, :, 1, 1] = n * (1 + (n - 1) * c); B[3, :, 1, 1] = n
    return A, B
qf = lambda F, v: np.einsum('a,kab,b->k', v, F, v); e3 = e4 = 0.0; eps = math.exp(-2)
def direct(n, u, c, al, t, order, var="R"):                                             # the same four forms from a run of the method
    M = np.linalg.cholesky((1 - c) * np.eye(n) + c); P = Prob(rng, n, n, "quad", M); P.h[:] = 1.0; P.c[:] = 0; P.xs[:] = 0; P.gs[:] = 0; x0 = al * np.linalg.solve(M, np.ones(n)); g = t * M / u; f = lambda x, G: np.array([x @ x, 2 * u * x @ G.sum(0), u * u * sq(G.sum(0)), u * u * sq(G)])
    xn, G, _ = P.run(x0, g, u, order[None], var); return f(xn[0], G[0]), f(x0, g)
for k_ in range(80):
    n = int(rng.integers(2, 8)); u = 10 ** rng.uniform(-1, 2); c = rng.uniform(0, 0.95); al, t = rng.normal(size=2); A, B = fam(n, u, c, "RF"[k_ % 2]); v = np.array([al, t])
    for F, g in zip((A, B), direct(n, u, c, al, t, rng.permutation(n), "RF"[k_ % 2])): e3 = max(e3, np.abs(qf(F[:, 0], v) - g).max() / (1 + np.abs(g).max()))
n = 4000
for u, c in ((2.0, 0.1), (1.2, 0.05), (10.0, 0.3), (0.3, 0.5)):                # the limits of the proof
    q = u / (2 + 2 * u - u * c); q1 = q * (1 - c); A, B = fam(n, u, c)
    for al, ka in ((1, 0), (1, 1), (1, -2.0), (0, 1.0)):
        v = np.array([al, ka / (c * n)]); e4 = max(e4, np.abs(c * qf(A[:, 0], v) - [4 * q1 * al ** 2, -4 * q1 * al ** 2, eps * (al + ka) ** 2 + q1 * al ** 2, q * al ** 2]).max() * c, np.abs(c * qf(B[:, 0], v) - [al ** 2, 2 * al * ka, ka ** 2, 0]).max() * c)
wt = lambda n, u, cs, w: (lambda A, B: ((A[0, :, 0, 0] + w * A[3, :, 0, 0]) / B[0, :, 0, 0]).max())(*fam(n, u, cs)); wF = 2 + 1 / R2; cg = np.geomspace(0.02, 0.9, 25)
nF = [next(n for n in range(2, 200) if wt(n, u, cg, wF) > 1) for u in (2 * (R2 - 1), 0.6)]; big = [max(common(n, 1e5, c)[0] for c in np.geomspace(1e-3, 0.95, 40)) for n in (5, 100)]
def few(d, u, cs, U):                                                          # d rows of the family among n - d zero rows, n -> infinity: mean factor of the potential of Theorem A over random positions
    t = np.sort(U[:, :d], 1)[:, :, None]; s = np.zeros((len(U), d, len(cs)))
    for k in range(d): s[:, k] = (1 - u * cs * ((1 + t[:, k:k + 1] - t[:, :k]) * s[:, :k]).sum(1)) / (1 + u)
    y = (2 - t) * s; Y = y.sum(1); x2 = d / (1 + (d - 1) * cs); return (((x2 - 2 * u * Y + u * u * (cs * Y * Y + (1 - cs) * (y * y).sum(1)) + (u * u + 2 * u) * (s * s).sum(1)) / x2).mean(0)).max()
fw = []
for d in (1, 4, 20):
    U = (np.arange(2000)[:, None] + rng.random((2000, 1))) / 2000 if d == 1 else rng.random((2000, d)); cs = np.array([0.0]) if d == 1 else np.geomspace(0.03, 0.9, 8); lo, hi = 0.02, 20.0
    for _ in range(12): mid = math.sqrt(lo * hi); lo, hi = (lo, mid) if few(d, mid, cs, U) > 1 else (mid, hi)
    fw.append(hi)
line("go-A(2)", max(e1, e2, e3) < 1e-9 and e4 < 0.01 and abs(fw[0] - 3) < 0.03 and nF[0] == 13, f"variant R: table errors orthogonal to the rows, |e|^2 + w eta^2 Q multiplied by 1 + (n-1)^2/(4wn) in every order ({e1:.0e}, Theorem A {e2:.0e}); four forms on the states (alpha x_0, t a_i), R and F: formulas against runs {e3:.0e}, "
     f"limits of the proof at n = 4000 within {e4:.4f}/c; the potential of Theorem go-F increases over a pass of R at u = 0.828, 0.6 from n = {nF[0]}, {nF[1]} on; largest factor of Theorem A at n = 5, 100: {big[0]:.2f}, {big[1]:.2f}; d = 1, 4, 20 rows among many zero rows: increase from u = " + ", ".join(f"{x:.2f}" for x in fw))

# ---------------------------------------------------------------- 6c. variant R: no potential with four forms above 1/L when n is large
wc = np.zeros(4); n, u = 30, 3.0
for w, (c, X, Y) in zip((0.1437, 0.4749, 0.3814), ((0.1364, -0.9511, 0.3090), (0.1364, -0.9563, 0.2924), (0.18915, -0.9613, 0.2756))):
    a, b = direct(n, u, c, X * math.sqrt((1 + (n - 1) * c) / n), Y / math.sqrt(n), rng.permutation(n)); wc += w * (b - a)      # mean decrease of the four forms over three states
g_ = np.random.default_rng(7); p1 = g_.normal(size=200000) * 3; p2 = p1 ** 2 + np.abs(g_.normal(size=200000)) * 10 ** g_.uniform(-3, 1, 200000); gapD = ((4 - 4 * p1 + p2) / 4 - (1 - eps * p2 - (p1 - eps * p2) ** 2 / ((1 - eps) * p2))).min()
def margin(n, u, cs, var="R"):                                                 # largest delta: decrease >= delta x (size of the state) for one nonnegative potential, on the family (linear program with cuts)
    A, B = fam(n, u, cs, var); D = np.stack([np.sqrt((1 + (n - 1) * cs) / n), np.full(len(cs), 1 / math.sqrt(n))], 1); f = D[None, :, :, None] * D[None, :, None, :]; A, B = A * f, B * f; G = B - A; rows = []; rhs = []
    def cut(i, v): g, h = qf(G[:, i], v), qf(B[:, i], v); rows.extend([[-g[1], -g[2], -g[3], 1.0], [-h[1], -h[2], -h[3], 0.0]]); rhs.extend([g[0], h[0]])
    for i in range(len(cs)):
        for th in np.linspace(0, math.pi, 24, endpoint=False): cut(i, np.array([math.cos(th), math.sin(th)]))
    for it in range(30):
        r = linprog([0, 0, 0, -1], A_ub=np.array(rows), b_ub=np.array(rhs), bounds=[(-n, n), (-n, n), (0, 1e4), (-5, 1)], method="highs"); p = np.r_[1, r.x[:3]]; new = 0
        for i in range(len(cs)):
            for F, low in ((G, r.x[3]), (B, 0.0)):
                w, V = np.linalg.eigh(np.einsum('k,kab->ab', p, F[:, i]))
                if w[0] < low - 1e-7: cut(i, V[:, 0]); new += 1
        if not new: break
    return r.x[3]
cs = np.r_[0, np.geomspace(1e-3, 0.95, 32)]; last = []; mF = [margin(n, u, cs, "F") for n in (30, 300) for u in (1.0, 10.0, 1e2, 1e4)]
for n, lo, hi in ((10, 3.0, 7.0), (30, 1.5, 3.0), (100, 1.1, 2.0), (1000, 1.0, 1.4)):
    ok_ = margin(n, lo, cs) > -1e-9 > margin(n, hi, cs)
    for _ in range(7): mid = (lo + hi) / 2; lo, hi = (mid, hi) if margin(n, mid, cs) > -1e-9 else (lo, mid)
    last.append(hi if ok_ else float("nan"))
line("go-A(3)", abs(wc[1]) < 2e-4 and abs(wc[2]) < 2e-4 and wc[0] < -0.12 and wc[3] < -0.24 and gapD > -1e-12 and all(x > 1 for x in last) and min(mF) > 0, f"variant R, |e|^2 + 2 p1 eta <e,S> + p2 eta^2 |S|^2 + p3 eta^2 Q: n = 30, u = 3, three states whose weighted decreases of the four forms are "
     + ", ".join(f"{x:.4f}" for x in wc) + f" (no p1, p2 and p3 >= 0 can work); inequality of the proof on 2e5 random p: smallest slack {gapD:.1e}; no potential on this family from u = " + ", ".join(f"{x:.2f}" for x in last) + " on for n = 10, 30, 100, 1000; variant F on the same family, n = 30 and 300, u = 1, 10, 1e2, 1e4: smallest margin " + f"{min(mF):.4f}")

# ---------------------------------------------------------------- 7. variant R: Theorem go-B and its cases
w1 = w3 = -1.0; w2 = w4 = w5 = 0.0; cases = npot = 0
for trial in range(1500):
    n = 2 + trial % 4; mode = (trial // 4) % 4; A, d = make_rows(rng, n, mode); P = problem(rng, n, d, trial // 16, A); mu = P.mu; cb = (n - 1) / (2 * n); vn = (n + 1) / (12 * n); perms = allperm(n)
    const = trial % 3 == 0; rho = 1.0 if const else rng.uniform(1, min(2.3, 0.999 / cb)); u = 10 ** rng.uniform(-2, 3)
    if const and mu > 0.25: u = 8 / (9 * mu) * rng.uniform(0.2, 1)                                                     # the constant steps of Corollary go-cases (b)
    if mode == 0 and trial % 3 == 1: rho = (vn + cb ** 2) ** -0.5                                                      # the largest growth of case (a), any step
    eta = u; x0 = P.xs + rng.normal(size=d) * 10 ** rng.uniform(-1, 1); g = P.gs + (rng.normal(size=n) * 10 ** rng.uniform(-1, 1))[:, None] * P.a
    xn, G, _ = P.run(x0, g, eta, perms, "R"); C = 1 - positions(perms) / n; D = g - P.gs; Dp = G - P.gs; e0 = x0 - P.xs; Q = sq(D); eh = sq(e0 + eta * cb * D.sum(0)); om = vn + 3 * mu / 8
    th = 1 + C - rho * cb; new = rows2(xn - P.xs + rho * eta * cb * Dp.sum(1)); lhs = (new + eta ** 2 * (th * (2 / (eta * P.h) + 2 - th - (1 + rho / 2) * mu) * rows2(Dp)).sum(1)).mean()
    rhs = eh + eta ** 2 * om * Q - eta ** 2 * vn * n * sq(D.mean(0)); w1 = max(w1, (lhs - rhs) / (abs(rhs) + 1e-300)); cases += 1; psi = eh + eta ** 2 * om * Q; w4 = max(w4, sq(e0) / psi)
    s = min(t * (2 / u + 2 - t - (1 + rho / 2) * mu) for t in (1 - rho * cb, 1 + (2 - rho) * cb)) - rho ** 2 * om
    if s >= -1e-12: w2 = max(w2, (new.mean() + (rho ** 2 * om + s) * eta ** 2 * rows2(Dp).sum(1).mean()) / psi); npot += 1
    if const or (mode == 0 and trial % 3 == 1): w3 = max(w3, -s)                                                       # the condition holds in the cases of the corollary
line("go-B", w1 < 1e-9 and w2 < 1 + 1e-9 and w3 < 1e-9 and w4 <= 4, f"variant R, table along the rows, exact: inequality of a pass, largest relative excess {w1:.1e} ({cases} states, growth 1 to 2.3); under (GR) (E Psi+ + eta^2 s E Q')/Psi at most {w2:.4f} "
     f"({npot} states); (GR) holds in the cases (a), (b) of the corollary (largest -s {w3:.1e}); |e|^2/Psi at most {w4:.3f} (bound 4); growth allowed on orthogonal rows " + ", ".join(f"{((n + 1) / (12 * n) + ((n - 1) / (2 * n)) ** 2) ** -0.5:.3f}" for n in (2, 3, 4, 5)) + " for n = 2..5")

# ---------------------------------------------------------------- 8. variant R: the same order at every pass
w1 = -1.0
for trial in range(1500):
    n = 2 + trial % 5; A, d = make_rows(rng, n, (trial // 5) % 4); P = problem(rng, n, d, trial // 20, A); eta = 10 ** rng.uniform(-2, 3); order = rng.permutation(n)[None]; c = 1 - positions(order)[0] / n
    x0 = P.xs + rng.normal(size=d); g = P.gs + (rng.normal(size=n) * 10 ** rng.uniform(-1, 1))[:, None] * P.a; xn, G, _ = P.run(x0, g, eta, order, "R"); D = g - P.gs; Dp = G[0] - P.gs
    w = ((c[None, :] > c[:, None]) * (1 - c[None, :] + c[:, None]) * P.M * P.y[None, :] / P.y[:, None]).sum(1)
    lhs = sq(xn[0] - P.xs + eta * c @ Dp) + eta ** 2 * (w + 2 / (eta * P.h) + 1 - P.mu) @ rows2(Dp); rhs = sq(x0 - P.xs + eta * c @ D) + eta ** 2 * w @ rows2(D); w1 = max(w1, (lhs - rhs) / rhs)
line("go-C", w1 < 1e-9, f"variant R, fixed order: W+ <= W - eta^2 sum (2/(eta L_i) + 1 - mubar)|d_i'|^2, largest relative excess {w1:.1e} (1500 passes, n = 2..6)")

# ---------------------------------------------------------------- 9. three rows for which every fixed order diverges
rad = lambda M: float(np.abs(np.linalg.eigvals(M)).max())
C3 = np.array([[1., 1, 1], [1, 1, 2], [1, 2, 2]]); C3 /= np.linalg.norm(C3, axis=1)[:, None]; P3 = allperm(3); us = (10.0, 1e2, 1e4); out = {}; uc = {}
for var in "RF":
    fx = {u: [rad(m) for m in pass_mats(C3, u, P3, var)] for u in us}; rr = [rad(sum(np.kron(m, m) for m in pass_mats(C3, u, P3, var)) / 6) for u in us]; lo, hi = 5.0, 100.0
    for _ in range(50):
        mid = math.sqrt(lo * hi)
        if max(rad(m) for m in pass_mats(C3, mid, P3, var)) > 1: hi = mid
        else: lo = mid
    uc[var] = hi; out[var] = (fx, rr)
def visit_mat(A, u, j):
    n, d = A.shape; N = d + n; M = np.eye(N); Z = np.zeros((d, N)); Z[:, :d] = np.eye(d); Z[:, d:] = -u * A.T / n; Z[:, d + j] += u * A[j]; s = A[j] @ Z / (1 + u); M[:d] = Z - u * np.outer(A[j], s); M[d + j] = s; return M
ii = [rad(sum(np.kron(m, m) for m in (visit_mat(C3, u, j) for j in range(3))) / 3) ** 3 for u in us]; f3 = lambda v: ", ".join(f"{t:.3f}" for t in v)
ok = all(max(out[v][0][10.0]) < 1 < min(out[v][0][1e2]) and max(out[v][1]) < 1 for v in "RF") and max(ii) < 1 and abs(uc["R"] - 19.01) < 0.01
line("go-ex", ok, "rows (1,1,1),(1,1,2),(1,2,2)/norm, u = 10, 1e2, 1e4: radius of a fixed order, smallest over the 6 orders, R " + f3([min(out['R'][0][u]) for u in us]) + ", F " + f3([min(out['F'][0][u]) for u in us]) +
     f"; an order diverges from u = {uc['R']:.2f} (R), {uc['F']:.2f} (F); second moments per pass, random orders R " + f3(out['R'][1]) + ", F " + f3(out['F'][1]) + "; independent draws " + f3(ii))

# ---------------------------------------------------------------- 9b. rows (thousandths) for which the order 1, ..., n diverges at small steps, found by rev_search.py and rev_follow.py
FIX = {3: (16.5, "577 726 375 796 440 416 543 512 665"), 4: (6.0, "299 338 788 418 400 639 525 396 426 470 315 706 326 169 578 729"),
       5: (3.5, "537 594 216 220 514 504 482 563 260 359 358 309 578 587 314 300 314 240 748 442 411 490 16 521 565"),
       6: (2.4, "324 522 -8 475 292 558 422 186 67 561 343 593 462 42 392 545 304 492 405 235 641 443 214 357 308 571 566 358 163 322 267 715 242 374 202 422")}
out = {}
for n, (u, txt) in FIX.items():
    A = np.array(txt.split(), float).reshape(n, n); A /= np.linalg.norm(A, axis=1)[:, None]; one = np.arange(n)[None]; pm = allperm(n)
    out[n] = (u, rad(pass_mats(A, u, one, "R")[0]), rad(pass_mats(A, 0.8 * u, one, "R")[0]), rad(sum(np.kron(m, m) for m in pass_mats(A, u, pm, "R")) / len(pm)) if n < 5 else None)
line("go-fix", all(v[1] > 1.0003 and v[2] <= 1 + 1e-9 for v in out.values()) and all(v[3] < 1 for v in out.values() if v[3]), "variant R, equal L_i, the same order at every pass diverges: " + "; ".join(f"n = {n}, u = {v[0]:g}, radius {v[1]:.4f} ({v[2]:.4f} at 0.8 u" + (f"; second moments in random order {v[3]:.4f})" if v[3] else ")") for n, v in out.items()))

# ---------------------------------------------------------------- 9c. visits evenly spaced as in the final rules (grit_rules.md, Section 5), one visit per row and pass: time 1 - u_i + (U - 1/2)/2 reflected into [0, 1], u_i fixed during the run
def even(A, u, cnt, T, seed):                                                  # growth per pass of a run (geometric mean over T passes) for each line of counters
    n = len(A); pm = allperm(n); M = pass_mats(A, u, pm, "R"); g_ = np.random.default_rng(seed); key = {tuple(p): i for i, p in enumerate(pm)}; code = n ** np.arange(n); tab = np.zeros(n ** n, int)
    for p, i in key.items(): tab[int(np.dot(p, code))] = i
    v = g_.normal(size=(len(cnt), M.shape[1])); lg = np.zeros(len(cnt))
    for t in range(T):
        o = np.argsort(np.abs(1 - np.abs(1 - np.abs(1 - cnt + (g_.random(cnt.shape) - 0.5) / 2))), 1); v = np.einsum('kij,kj->ki', M[tab[o @ code]], v); k = np.sqrt(rows2(v)); v /= k[:, None]; lg += np.log(k) if t >= 100 else 0
    return np.exp(lg / (T - 100))
ev = [even(C3, u, np.tile([1 / 6, 1 / 2, 5 / 6], (20, 1)), 2000, 1) for u in (1e2, 1e4)]; rows_ = {n: (lambda A: A / np.linalg.norm(A, axis=1)[:, None])(np.array(FIX[n][1].split(), float).reshape(n, n)) for n in (3, 5)}
sh = [int((even(rows_[n], 30.0, rng.random((300, n)), 2000, 2) > 1.001).sum()) for n in (3, 5)]
line("go-even", min(ev[0]) > 1.01 and min(ev[1]) > 1.02 and sh[1] == 0, f"variant R, evenly spaced visits: the three rows of go-ex with the counters 1/6, 1/2, 5/6: growth per pass {ev[0].mean():.3f} at u = 1e2, {ev[1].mean():.3f} at u = 1e4 (20 runs of 2000 passes, at least {min(ev[0]):.3f}, {min(ev[1]):.3f}); "
     f"rows of go-fix at u = 30 with random counters: {sh[0]} of 300 draws grow for n = 3, {sh[1]} of 300 for n = 5")

# ---------------------------------------------------------------- 10. orthogonal rows, exact solution
n = 6; us = [0.8, 1.5, 4.0, 4.0, 9.0, 30.0]; P = Prob(rng, n, n, "quad", np.eye(n)); P.h[:] = 1.0; P.c[:] = 0; P.xs[:] = 0; P.gs[:] = 0; ok = True
xr = xf = rng.normal(size=n); gr = gf = np.diag(rng.normal(size=n)); cprev = None
for t, u in enumerate(us):
    o = rng.permutation(n)[None]; c = 1 - positions(o)[0] / n; x1, G1, _ = P.run(xr, gr, u, o, "R"); d0, d1 = np.diag(gr), np.diag(G1[0])
    if t: ok &= np.allclose(d1, d0 * (1 + u * c - us[t - 1] * cprev) / (1 + u)) and np.allclose(x1[0], d1 * (1 - u * c))
    x2, G2, _ = P.run(xf, gf, u, o, "F"); d0 = np.diag(gf); ok &= np.allclose(np.diag(G2[0]), (xf + u * c * d0) / (1 + u)) and np.allclose(x2[0], (xf - u * u * c * d0) / (1 + u)); xr, gr, xf, gf, cprev = x1[0], G1[0], x2[0], G2[0], c
def sig(n): cc = np.arange(max(n, 1)) / max(n, 1); return [float((cc ** k).mean()) if n else 1 / (k + 1) for k in range(5)]
def BR(n, up, u): s = sig(n); return np.array([[s[k] + 2 * u * s[k + 1] + u * u * s[k + 2], -2 * up * s[k] - 2 * u * up * s[k + 1], up * up * s[k]] for k in range(3)]) / (1 + u) ** 2
def BF(n, u): s = sig(n); return np.array([[1, -2 * u * u * s[1], u ** 4 * s[2]], [1, (u - u * u) * s[1], -u ** 3 * s[2]], [1, 2 * u * s[1], u * u * s[2]]]) / (1 + u) ** 2
fr = [rad(BR(120, u, u)) for u in (1, 10, 1e3)]; ff = [rad(BF(120, u)) for u in (1, 10, 1e3)]; fi = [(1 + u * u * (1 - 1 / 120)) / (1 + u) ** 2 for u in (1, 10, 1e3)]; root = max(np.roots([1080, 0, -36, -1]).real)
line("go-orth(1)", ok and abs(root - rad(BR(0, 1e9, 1e9))) < 1e-6, "orthogonal rows: formulas of a visit and of the end of a pass for R (growing steps) and F on runs of the method; factor per pass of the mean square, n = 120, u = 1, 10, 1e3: R "
     + f3(fr) + ", F " + f3(ff) + ", independent draws " + f3(fi) + f"; n, u -> inf: R {root:.5f} (root of 1080 l^3 - 36 l - 1), F {rad(BF(0, 1e7)):.4f}")
worst = worst2 = -1.0
for n_ in (2, 3, 4, 7, 50, 0):
    s = sig(n_); tau = (n_ + 1) * (2 * n_ + 1) / (6 * n_ * n_) if n_ else 1 / 3
    for u_ in np.exp(np.linspace(math.log(1e-3), math.log(1e6), 200)):
        f = lambda a: (a * a + 2 * s[1] * u_ * a + s[2] * u_ ** 2) / (1 + u_) ** 2; kap = max(f(1.0), f(1 - u_)); worst = max(worst, max(f(1 - v * u_) for v in np.linspace(0, 1, 21)) - kap, kap - 1)
        worst2 = max(worst2, kap - (max(tau, 7 / 12) if u_ >= 1 else (1 + u_ + u_ * u_ / 3) / (1 + u_) ** 2))
def theta_star(n_):
    s = sig(n_); f = lambda th: th * th * rad(np.array([[s[k + 2], -2 / th * s[k + 1], s[k] / th ** 2] for k in range(3)])); lo, hi = 1.0, 10.0
    for _ in range(50): mid = (lo + hi) / 2; lo, hi = (mid, hi) if f(mid) < 1 else (lo, mid)
    return lo
ths = [theta_star(n_) for n_ in (2, 3, 10, 0)]
def geo(th, T=60, n_=50):
    s = sig(n_); m = np.array([1.0, s[1], s[2]]); u = 1.0
    for _ in range(T): m = BR(n_, u, u * th) @ m; u *= th
    return m[0], m[0] - 2 * u * m[1] + u * u * m[2]
a, b = geo(2.0), geo(3.2); fall = [max((lambda a_: (a_ * a_ + 2 * sig(4000)[1] * 1e6 * a_ + sig(4000)[2] * 1e12) / (1 + 1e6) ** 2)(1 - th * 1e6 * c_) for c_ in np.arange(4000) / 4000) for th in (2.0, 5.0)]
line("go-orth(2)", worst < 1e-12 and worst2 < 1e-12 and abs(ths[3] - 2.6922) < 1e-3 and a[1] < 1e-6 < 1e3 < b[1], f"R, random orders, non-decreasing steps: E[d'^2 | past] <= kappa_n(u) d^2, kappa_n < 1, <= (1+u+u^2/3)/(1+u)^2 for u <= 1 and <= max((n+1)(2n+1)/(6n^2), 7/12) for u >= 1 (excess {worst:.0e}, {worst2:.0e}); "
     f"step x theta per pass: the last point converges iff theta < " + f3(ths) + f" (n = 2, 3, 10, inf; limit of large steps); n = 50, 60 passes, exact moments of the last point: {a[1]:.0e} for theta = 2, {b[1]:.0e} for 3.2; after a fall of the step by 2, 5 the mean of r^2 reaches {fall[0]:.2f}, {fall[1]:.2f} (theta^2 - theta + 1/3 = 2.33, 20.33)")

# ---------------------------------------------------------------- 11. is there a quadratic potential that does not depend on the rows? linear program with cuts (infeasible = certified by finitely many states)
def lp(n, u, var, ns=60, seed=1):
    g_ = np.random.default_rng(seed); perms = allperm(n); DP = []
    for k in range(ns):
        d = 3 if k % 2 else max(n, 2); m = k % 5; A = g_.normal(size=(n, d))
        if m == 1: A = 1 + g_.uniform(0.02, 1) * A
        elif m == 2: B = np.zeros((n, d)); B[:, 0] = 1; B[:, 1] = A[:, 1] * g_.uniform(0.01, 1); A = B
        elif m == 3: A *= 0.1 * g_.uniform(); A[:, :3] += np.array([[1., 1, 1], [1, 1, 2], [1, 2, 2]])[g_.integers(3, size=n)] if d >= 3 else 0
        elif m == 4: A = g_.uniform(0, 1.5) * A; A[np.arange(n), np.arange(n) % d] += 1
        DP.append(decrease(A / np.linalg.norm(A, axis=1)[:, None], u, perms, var))
    cuts = []; p = np.array([1, 0, 0, 1.0])
    for it in range(200):
        v = 0.0
        for XY in DP:
            for Z in XY:
                w, V = np.linalg.eigh(np.einsum('k,kij->ij', p, Z)); v = min(v, w[0])
                if w[0] < -1e-9: cuts.append(np.einsum('i,kij,j->k', V[:, 0], Z, V[:, 0]))
        if v > -1e-9: return "found", p
        C = np.array(cuts); nn = np.linalg.norm(C[:, 1:], axis=1)
        r = linprog([0, 0, 0, -1], A_ub=np.hstack([-C[:, 1:] / nn[:, None], np.ones((len(C), 1))]), b_ub=C[:, 0] / nn, bounds=[(-1e3, 1e3)] * 3 + [(None, 1)], method="highs"); p = np.r_[1, r.x[:3]]
        if r.x[3] < -1e-6: return "none", p
    return "undecided", p
res = [(var, n, u, lp(n, u, var)[0]) for var, n, u in (("R", 3, 48.), ("R", 3, 64.), ("R", 4, 16.), ("R", 4, 32.), ("F", 3, 64.), ("F", 3, 1e3), ("F", 4, 64.))]
line("go-lp", [r[3] for r in res] == ["found", "none", "found", "none", "found", "none", "found"], "potential |e|^2 + 2 p1 eta <e,S> + p2 eta^2 |S|^2 + p3 eta^2 Q with p independent of the rows, least squares, random orders, 60 sets of rows: " + "; ".join(f"{v} n={n} u={u:g} {s}" for v, n, u, s in res))
print(f"{'ALL OK' if ALL[0] else 'SOME CHECK FAILED'} ({skipped[0]} problems replaced) in {time.time() - T0:.1f} s"); sys.exit(0 if ALL[0] else 1)
