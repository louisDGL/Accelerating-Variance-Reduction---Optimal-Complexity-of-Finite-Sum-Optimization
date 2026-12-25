"""Numerical checks of the note T11 (growing step of the row method).  python3 check_growing_step.py   (under a minute, one process)
Every expectation over the row drawn is computed exactly (enumeration of the rows, of all sequences of rows, or of all orders).
One line per checked statement: OK / FAIL, the name used in the note, the worst case found."""
import itertools, math, sys, time
import numpy as np
T0 = time.time(); FAILS = []
def line(ok, name, text):
    if not ok: FAILS.append(name)
    print(f"{'OK  ' if ok else 'FAIL'} {name:34s} {text}", flush=True)
sig = lambda s: 0.5 * (1 + np.tanh(0.5 * s))                           # the logistic function, without overflow
class Prob:
    """Rows f_i(x) = phi_i(a_i.x): 'quad' phi = (h/2)(s-b)^2 (least squares, L_i = h|a|^2 exact), 'logi' phi = c(log(1+e^s) - t s) (L_i = c|a|^2/4)."""
    def __init__(self, rng, n, d, kind, lam):
        self.n, self.d, self.kind, self.lam = n, d, kind, lam; self.a = rng.normal(size=(n, d)); self.a2 = (self.a ** 2).sum(1)
        if kind == "quad": self.h = rng.uniform(0.3, 3, n); self.b = rng.normal(size=n); self.L = self.h * self.a2
        else: self.c = rng.uniform(0.5, 4, n); self.t = rng.uniform(0.1, 0.9, n); self.L = self.c * self.a2 / 4
        x = np.zeros(d)
        for _ in range(200):
            g = self.grad(x); H = (self.a * self.d2(self.a @ x)[:, None]).T @ self.a / n + lam * np.eye(d); x = x - np.linalg.solve(H, g)
        self.xs = x; self.gs = self.d1(self.a @ x)[:, None] * self.a; assert np.abs(self.grad(x)).max() < 1e-11
    def d1(self, s): return self.h * (s - self.b) if self.kind == "quad" else self.c * (sig(s) - self.t)
    def d2(self, s): return self.h + 0 * s if self.kind == "quad" else self.c * sig(s) * (1 - sig(s))
    def val(self, s): return 0.5 * self.h * (s - self.b) ** 2 if self.kind == "quad" else self.c * (np.logaddexp(0, s) - self.t * s)
    def grad(self, x): return self.d1(self.a @ x) @ self.a / self.n + self.lam * x
    def F(self, x): return self.val(self.a @ x).mean() + 0.5 * self.lam * x @ x
    def prox(self, i, z, gam, q=1.0):
        """x+ with q x+ + gam grad f_i(x+) = z; returns x+, grad f_i(x+)."""
        a, a2, az = self.a[i], self.a2[i], self.a[i] @ z
        if self.kind == "quad": s = (az + gam * a2 * self.h[i] * self.b[i]) / (q + gam * a2 * self.h[i]); r = self.h[i] * (s - self.b[i])
        else:
            c, t = self.c[i], self.t[i]; lo, hi = (az - gam * a2 * c * (1 - t)) / q, (az + gam * a2 * c * t) / q; s = 0.5 * (lo + hi)
            for _ in range(200):
                m = q * s + gam * a2 * c * (sig(s) - t) - az
                if m > 0: hi = s
                else: lo = s
                ns = s - m / (q + gam * a2 * c * sig(s) * (1 - sig(s)))
                if not (lo < ns < hi): ns = 0.5 * (lo + hi)
                if abs(ns - s) < 1e-15 * (1 + abs(s)): s = ns; break
                s = ns
            r = c * (sig(s) - t)
        return (z - gam * r * a) / q, r * a
def scal(P, i, t0, c):
    """t with t + c phi_i'(t) = t0 (c >= 0); returns phi_i'(t)."""
    if P.kind == "quad": return P.h[i] * ((t0 + c * P.h[i] * P.b[i]) / (1 + c * P.h[i]) - P.b[i])
    cc, tt = P.c[i], P.t[i]; lo, hi = t0 - c * cc * (1 - tt), t0 + c * cc * tt; t = 0.5 * (lo + hi)
    for _ in range(200):
        m = t + c * cc * (sig(t) - tt) - t0
        if m > 0: hi = t
        else: lo = t
        nt = t - m / (1 + c * cc * sig(t) * (1 - sig(t)))
        if not (lo < nt < hi): nt = 0.5 * (lo + hi)
        if abs(nt - t) < 1e-15 * (1 + abs(t)): t = nt; break
        t = nt
    return cc * (sig(t) - tt)
def rho(var, el):                                                       # ridge factor of one step, el = eta lam
    return (1 - el) ** 2 if var == "E" else 1 / (1 + 2 * el) if var == "D" else (1 + el) ** -2
def step(P, var, x, g, j, eta, p):
    """One visit of row j. Returns x+, table+, the drifted point v."""
    gam = eta / (P.n * p[j]); gb = g.mean(0); lam = P.lam
    if var == "E": v = x - eta * (gb + lam * x); xp, gp = P.prox(j, v + gam * g[j], gam)
    elif var == "D": v = (x - eta * gb) / (1 + eta * lam); xp, gp = P.prox(j, v + gam * g[j], gam)
    else: v = x - eta * gb; xp, gp = P.prox(j, v + gam * g[j], gam, 1 + eta * lam)
    g2 = g.copy(); g2[j] = gp; return xp, g2, v
def alpha(P, var, eta, p):                                              # weights of the table in the potential, at a step of size eta
    gam = eta / (P.n * p); w = gam ** 2 + (1 - p) * 2 * gam / P.L; return w if var == "J" else w / rho(var, eta * P.lam)
def beta(P, eta, p):
    gam = eta / (P.n * p); return gam ** 2 + 2 * gam / P.L
def next_eta(P, var, eta, p, margin=1.0):
    """Largest eta' allowed by the growth condition (G) after a step of size eta (bisection), times margin."""
    b = beta(P, eta, p) * (rho(var, eta * P.lam) if var == "J" else 1.0); lo, hi = 0.0, eta
    ok = lambda e: (e * P.lam < 1 or var != "E") and np.all(alpha(P, var, e, p) <= b)
    while ok(hi): hi *= 2
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if ok(mid): lo = mid
        else: hi = mid
    return lo * margin
def pot(P, var, x, g, eta, p): return ((x - P.xs) ** 2).sum() + (alpha(P, var, eta, p) * ((g - P.gs) ** 2).sum(1)).sum()
rng = np.random.default_rng(20261225)

# ---- 1. the two inequalities of one implicit step, and the exact mean of |z - z*|^2 (Lemma 1) ----
w1 = w2 = w3 = 0.0
for trial in range(300):
    kind = ("quad", "logi")[trial % 2]; var = "EDJ"[trial % 3]; lam = (0.0, 0.3)[(trial // 6) % 2]
    P = Prob(rng, 4, 3, kind, lam); p = rng.dirichlet(np.ones(4) * 3); eta = 10 ** rng.uniform(-2, 2) * (0.9 / max(lam, 1e-9) if var == "E" and lam else 1) ** 0; n = P.n
    if var == "E" and lam: eta = min(eta, 0.95 / lam)
    x = P.xs + rng.normal(size=3); g = P.gs + rng.normal(size=(4, 3)); e = x - P.xs; dd = g - P.gs; db = dd.mean(0); gam = eta / (n * p); q = 1 + eta * lam
    mean = 0.0
    for j in range(n):
        xp, g2, v = step(P, var, x, g, j, eta, p); ep = xp - P.xs; dp = g2[j] - P.gs[j]
        zz = ((ep * (q if var == "J" else 1) + gam[j] * dp) ** 2).sum()                 # |z_j - z_j*|^2
        low = (q * q if var == "J" else 1) * (ep ** 2).sum() + (gam[j] ** 2 + 2 * (q if var == "J" else 1) * gam[j] / P.L[j]) * (dp ** 2).sum()
        w1 = max(w1, (low - zz) / zz); mean += p[j] * zz
        if kind == "quad": w3 = max(w3, abs(low - zz) / zz)
    tab = (p * gam ** 2 * (dd ** 2).sum(1)).sum()
    if var == "E": ex = (1 - eta * lam) ** 2 * (e ** 2).sum() + tab - eta ** 2 * (db ** 2).sum()
    elif var == "J": ex = (e ** 2).sum() + tab - eta ** 2 * (db ** 2).sum()
    else: a_ = (e - eta * db) / (1 + eta * lam); ex = (e ** 2).sum() / (1 + 2 * eta * lam) + tab - eta ** 2 * ((lam * a_ - db) ** 2).sum() / (1 + 2 * eta * lam)
    w2 = max(w2, abs(mean - ex) / ex)
line(w1 < 1e-9, "L1a implicit step inequality", f"max (lower bound - |z-z*|^2)/|z-z*|^2 = {w1:.1e} over 1200 row steps (must be <= 0)")
line(w3 < 1e-9, "L1a equality, least squares", f"max relative gap {w3:.1e}: the inequality is an identity for least-squares rows")
line(w2 < 1e-9, "L1b mean of |z-z*|^2", f"max relative error of the exact formula {w2:.1e} (three ways of taking the ridge)")

# ---- 2. Theorem A, one step: E Phi_{k+1} <= Phi_k - bonus with the largest step allowed by (G); identity for least squares; 5 % above (G) fails ----
worst = -1e9; ident = 0.0; viol = 0; cnt = 0
for trial in range(240):
    kind = ("quad", "logi")[trial % 2]; var = "EDJ"[trial % 3]; lam = (0.0, 0.05, 0.5)[(trial // 6) % 3]
    P = Prob(rng, 4, 3, kind, lam); n = P.n; p = rng.dirichlet(np.ones(4) * 3); eta = 10 ** rng.uniform(-2.5, 1.5)
    if lam and var == "E": eta = min(eta, 0.5 / lam)
    for margin in (1.0, 1.05):
        eta2 = next_eta(P, var, eta, p, margin); x = P.xs + rng.normal(size=3); g = P.gs + rng.normal(size=(4, 3)) * 10 ** rng.uniform(-1, 1)
        if margin > 1: g = P.gs + (g - P.gs) - (g - P.gs).mean(0)                         # mean of the table errors = 0: no bonus hides the excess
        e = x - P.xs; db = (g - P.gs).mean(0); r = rho(var, eta * lam); phi0 = pot(P, var, x, g, eta, p); phi1 = 0.0; mid = 0.0
        for j in range(n):
            xp, g2, v = step(P, var, x, g, j, eta, p); phi1 += p[j] * pot(P, var, xp, g2, eta2, p) / r
            mid += p[j] * (((xp - P.xs) ** 2).sum() + beta(P, eta, p)[j] * ((g2[j] - P.gs[j]) ** 2).sum())
        bonus = eta ** 2 * (db ** 2).sum() / (r if var == "E" else 1) if var != "D" else eta ** 2 * ((lam * (v - P.xs) - db) ** 2).sum()
        if margin == 1.0:
            worst = max(worst, (phi1 + bonus - phi0) / phi0); cnt += 1
            if kind == "quad" and var != "J":                                             # Lemma 2 is an identity for least-squares rows
                gam = eta / (n * p); right = r * (e ** 2).sum() + (p * gam ** 2 * ((g - P.gs) ** 2).sum(1)).sum() - bonus * r
                ident = max(ident, abs(mid - right) / right)
        elif phi1 > phi0 * (1 + 1e-9): viol += 1
line(worst < 1e-9, "TA one step, exact mean", f"max (E Phi_k+1 + bonus - Phi_k)/Phi_k = {worst:.1e} over {cnt} states, steps at equality in (G)")
line(ident < 1e-9, "L2 is an identity", f"least-squares rows: E[|e+|^2 + beta_j|d_j+|^2] = rho|e|^2 + sum p_i gamma_i^2|d_i|^2 - bonus, up to {ident:.1e}")
line(viol > 0, "TA: (G) cannot be relaxed", f"with a step 5 % above (G) the potential increases in {viol} of 240 states drawn with mean table error 0")

# ---- 3. the sequence of largest steps (lam = 0, uniform): closed-form bounds, geometric then linear phase ----
bad = 0.0; rep = []
for n in (2, 10, 1000):
    for u0 in (1e-3, 0.1, 1.0, 10.0):
        p = 1 / n; u = u0; s0 = u0 + math.log(u0)
        for k in range(1, 60 * n + 1):
            un = -(1 - p) + math.sqrt((1 - p) ** 2 + u * u + 2 * u)                       # u_k^2 + 2(1-p)u_k = u_{k-1}^2 + 2u_{k-1}
            assert un >= u and un <= u / (1 - p) * (1 + 1e-12); u = un; psi = u + math.log(u)
            bad = max(bad, s0 + k * p - psi, psi - s0 - k / (n - 1) if n > 1 else 0)
            if n == 1000 and k in (n, 10 * n, 60 * n): rep.append(f"u0={u0:g} T={k//n}: {u:.3f}")
line(bad < 1e-9, "C2 bounds on u + ln u", f"u0 + ln u0 + k/n <= u_k + ln u_k <= u0 + ln u0 + k/(n-1): worst violation {bad:.1e} (n = 2, 10, 1000; 60 passes)")
print("     largest step x L, n = 1000:  " + ";  ".join(rep))

# ---- 4. ridge: saturation of the largest steps (uniform, explicit ridge) and the linear rate ----
ok = True; rep = []
for n, c in ((50, 1e4), (200, 1e2), (200, 1e-1), (20, 1.0)):                             # c = L/(n lam)
    L = 1.0; lam = L / (n * c); p = 1 / n; g = 1e-3 / L; gsat = 1 / (n * lam * (1 + math.sqrt(1 + c)))
    f = lambda t: t * lam * (2 - t * lam) * (t * L + 2) - 2 / n                           # stationary steps: f <= 0
    lo, hi = gsat, 1 / lam
    for _ in range(200):
        mid = 0.5 * (lo + hi); lo, hi = (mid, hi) if f(mid) <= 0 else (lo, mid)
    gbar = lo; mono = True
    for k in range(3000 * n):                                                              # largest step: g'^2 + (1-p)(2/L)g' = (1 - g' lam)^2 (g^2 + 2g/L)
        b = g * g + 2 * g / L; A_ = 1 - lam * lam * b; B_ = (1 - p) * 2 / L + 2 * lam * b; gn = (-B_ + math.sqrt(B_ * B_ + 4 * A_ * b)) / (2 * A_)
        mono &= gn >= g * (1 - 1e-13); g = gn
    ok &= f(gsat) <= 1e-15 and mono and abs(g - gbar) < 1e-6 * gbar and gsat <= gbar * (1 + 1e-12) and gbar <= gsat / (1 - gbar * lam / 2) * (1 + 1e-9)
    rep.append(f"L/(n lam)={c:g}, n={n}: limit x sqrt(n lam L) = {g * math.sqrt(n * lam * L):.4f}, formula {gsat * math.sqrt(n * lam * L):.4f}, factor per pass {(1 - g * lam) ** (2 * n):.4f}")
line(ok, "C3 saturation with a ridge", "steps increase to the largest stationary step gbar; gamma_sat = 1/(n lam (1 + sqrt(1 + L/(n lam)))) <= gbar <= gamma_sat/(1 - gbar lam/2)")
print("     " + "\n     ".join(rep))

# ---- 5. Theorem A over whole runs: exact mean over all sequences of rows (3 rows, 7 steps: 2187 sequences) ----
def runs(P, var, p, etas, x0, g0):
    """All sequences of rows: yields (probability, list of (x_k, g_k, v_k) for k = 0..K) through a depth-first walk."""
    K = len(etas) - 1
    def rec(k, x, g, w, hist):
        if k == K: yield w, hist + [(x, g, None)]; return
        for j in range(P.n):
            xp, g2, v = step(P, var, x, g, j, etas[k], p); yield from rec(k + 1, xp, g2, w * p[j], hist + [(x, g, v)])
    yield from rec(0, x0, g0, 1.0, [])
worst = 0.0; rep = []
for trial, (kind, var, lam) in enumerate([("quad", "E", 0.0), ("logi", "E", 0.0), ("logi", "E", 0.2), ("quad", "D", 0.2), ("logi", "J", 0.2), ("logi", "J", 0.0)]):
    P = Prob(rng, 3, 2, kind, lam); p = np.array([0.5, 0.3, 0.2]) if trial % 2 else np.ones(3) / 3; K = 7; etas = [0.3 / P.L.max()]
    for k in range(K): etas.append(next_eta(P, var, etas[-1], p))
    x0 = P.xs + rng.normal(size=2); g0 = np.zeros((3, 2)); phi0 = pot(P, var, x0, g0, etas[0], p); A = np.cumprod([1] + [1 / rho(var, e * lam) for e in etas[:-1]])
    EK = sum(w * A[K] * pot(P, var, h[K][0], h[K][1], etas[K], p) for w, h in runs(P, var, p, etas, x0, g0)); worst = max(worst, EK / phi0)
    rep.append(f"{kind}/{var}/lam={lam:g}: {EK / phi0:.3f}")
line(worst <= 1 + 1e-9, "TA whole run, exact mean", "E Phi_7 / Phi_0 (table = 0 at the start):  " + "  ".join(rep))

# ---- 6. the gap inequality of one step (Proposition G) and its sum over a run; the value at the mean of the averaged drifted point ----
def lag(P, x, pts):                                                      # L(x, y) with y_i = grad f_i(pts_i): f_i*(y_i) = <pts_i, y_i> - f_i(pts_i)
    s = np.einsum("ij,ij->i", P.a, pts); y = P.d1(s)[:, None] * P.a; return (y @ x - (np.einsum("ij,ij->i", pts, y) - P.val(s))).mean() + 0.5 * P.lam * x @ x, y
worst = -1e9
for trial in range(200):
    kind = ("quad", "logi")[trial % 2]; lam = (0.0, 0.2)[(trial // 2) % 2]; P = Prob(rng, 4, 3, kind, lam); n = P.n; p = rng.dirichlet(np.ones(4) * 3); eta = 10 ** rng.uniform(-2, 1.5)
    if lam: eta = min(eta, 0.9 / lam)
    gam = eta / (n * p); x = rng.normal(size=3); g = rng.normal(size=(4, 3)); xr = rng.normal(size=3); Ly, y = lag(P, np.zeros(3), rng.normal(size=(4, 3)) * 2)
    v = x - eta * (g.mean(0) + lam * x); hat = np.zeros((4, 3)); lhs = 0.0
    for j in range(n):
        xp, g2, _ = step(P, "E", x, g, j, eta, p); hat[j] = xp; lhs += p[j] * (((xp - xr) ** 2).sum() + ((gam ** 2 + gam / P.L) * ((y - g2) ** 2).sum(1)).sum())
    Lv = Ly + y.mean(0) @ v + 0.5 * lam * v @ v; Lr, _ = lag(P, xr, hat)
    rhs = (1 - eta * lam) * ((x - xr) ** 2).sum() + ((gam ** 2 + (1 - p) * gam / P.L) * ((y - g) ** 2).sum(1)).sum() - (1 - eta * lam) * ((x - v) ** 2).sum()
    worst = max(worst, (2 * eta * (Lv - Lr) + lhs - rhs) / (abs(rhs) + lhs))
line(worst < 1e-9, "PG gap inequality, one step", f"max (left - right)/scale = {worst:.1e} over 200 states, any reference (x, y), explicit ridge")
def next_eta_gap(P, eta, p):
    gam = eta / (P.n * p); b = gam ** 2 + gam / P.L; lo, hi = 0.0, eta * 4
    for _ in range(200):
        mid = 0.5 * (lo + hi); gm = mid / (P.n * p)
        if mid * P.lam < 1 and np.all(gm ** 2 + (1 - p) * gm / P.L <= (1 - mid * P.lam) * b): lo = mid
        else: hi = mid
    return lo
rep = []; ok = True
for kind, lam in (("logi", 0.0), ("quad", 0.0), ("logi", 0.1)):
    P = Prob(rng, 3, 2, kind, lam); p = np.ones(3) / 3; K = 7; etas = [1.0 / P.L.max()]
    for k in range(K): etas.append(next_eta_gap(P, etas[-1], p))
    A = np.cumprod([1] + [1 / (1 - e * lam) for e in etas]); wts = np.array([A[k + 1] * etas[k] for k in range(K)]); S = wts.sum()
    x0 = P.xs + rng.normal(size=2) * 2; g0 = np.zeros((3, 2)); mv = np.zeros(2); EF = 0.0; tot = {}
    for w, h in runs(P, "E", p, etas, x0, g0):
        vb = sum(wts[k] * h[k][2] for k in range(K)) / S; mv += w * vb; EF += w * P.F(vb)
    Fm = P.F(mv); _, ym = lag(P, mv, np.tile(mv, (3, 1))); gam0 = etas[0] / (3 * p)
    psi0 = ((x0 - P.xs) ** 2).sum() + A[1] * ((gam0 ** 2 + (1 - p) * gam0 / P.L) * ((ym - g0) ** 2).sum(1)).sum(); bound = psi0 / (2 * S)
    ok &= Fm - P.F(P.xs) <= bound * (1 + 1e-9); rep.append(f"{kind}/lam={lam:g}: F(E vbar)-F* = {Fm - P.F(P.xs):.3e} <= {bound:.3e}; E F(vbar)-F* = {EF - P.F(P.xs):.3e}")
line(ok, "CG value at the mean point", "7 steps, all 2187 sequences:  " + "   ".join(rep))

# ---- 7. visits: the law that equalises the growth allowed to every row is the best one; linear phase: square roots ----
n = 60; L = np.exp(rng.normal(size=n) * 1.2); ok = True; rep = []
for eta in (0.01, 1.0, 100.0, 1e5):
    h = lambda p: n * p * p / (n * p + eta * L); lo, hi = 0.0, 1.0
    for _ in range(200):
        eps = 0.5 * (lo + hi); p = eps / 2 + np.sqrt(eps * eps / 4 + eps * eta * L / n); lo, hi = (eps, hi) if p.sum() < 1 else (lo, eps)
    best = h(p).min(); ok &= abs(p.sum() - 1) < 1e-9 and np.ptp(h(p)) < 1e-9 * best
    for _ in range(2000):
        q = np.abs(p * np.exp(rng.normal(size=n) * 10 ** rng.uniform(-3, 0))); q /= q.sum(); ok &= h(q).min() <= best * (1 + 1e-12)
    rep.append(f"eta={eta:g}: gain over uniform {best / h(np.ones(n) / n).min():.2f}")
L12 = np.sqrt(L).mean() ** 2; ok &= abs(best * eta * n * L12 - 1) < 1e-2
line(ok, "PV visits law", f"equalising law beats 2000 other laws at each step size; " + ", ".join(rep) + f"; limit L_max/(mean sqrt L)^2 = {L.max() / L12:.2f}")

# ---- 8. is slope one the largest? Orthogonal least-squares rows (exact second moments of one coordinate) ----
def separable(n, s, marks, u0=1.0):
    """f_i(x) = x_i^2/2 (L = 1), x_i = 1 and table 0 at the start; exact second moments (xx, xg, gg) of (x_i, g_i); step u0 + s k/n."""
    p = 1 / n; xx, xg, gg = 1.0, 0.0, 0.0; out = {}
    for k in range(max(marks) * n):
        u = u0 + s * k / n; a = 1 / (1 + u); b = u * (1 - p) / (1 + u); z2 = a * a * xx + 2 * a * b * xg + b * b * gg     # visit: x+ = g+ = (x + u(1-p)g)/(1+u)
        c = -u * p; d0, d1, d2 = xx + 2 * c * xg + c * c * gg, xg + c * gg, gg                                           # no visit: x - u p g
        xx, xg, gg = p * z2 + (1 - p) * d0, p * z2 + (1 - p) * d1, p * z2 + (1 - p) * d2
        if (k + 1) % n == 0 and (k + 1) // n in marks: out[(k + 1) // n] = (gg, xx, xx + (u * u + 2 * u) * gg)
    return out
rep = []; ok = True
for s_ in (0.5, 1.0, 2.0, 4.0):
    o = separable(2000, s_, (80, 240)); eg = math.log(o[240][0] / o[80][0]) / math.log(3); ex = math.log(o[240][1] / o[80][1]) / math.log(3)
    pg, px = -(4 / 3 + 2 / (3 * s_)), (2 / 3) * (1 - 1 / s_)
    rep.append(f"slope {s_:g}: table {eg:+.2f} (renewal argument {pg:+.2f}), point {ex:+.2f} ({px:+.2f}), potential x {o[240][2] / o[80][2]:.2f}")
    ok &= abs(eg - pg) < 0.25 and abs(ex - px) < 0.25
line(ok, "EX slope one is the border", "exponents of decay between passes 80 and 240, n = 2000, step x L = 1 + slope x passes:\n     " + "\n     ".join(rep))

# ---- 9. the same example with a fresh random order at each pass (exact): the table error contracts much faster ----
rep = []
for u in (1.0, 10.0, 1e3):
    n = 120; q = np.arange(1, n + 1); m = n + q[None, :] - q[:, None]; Kq = ((1 + u * (1 - m / n)) / (1 + u)) ** 2 / n
    rep.append(f"u={u:g}: order {max(abs(np.linalg.eigvals(Kq))):.3f}, draws {(1 + u * u * (1 - 1 / n)) / (1 + u) ** 2:.3f}")
line(True, "EX random orders (information)", "factor of the squared table error, order: per pass; draws: per visit of the row (per pass: check_growing_step_past.py):  " + ";  ".join(rep))

# ---- 10. random orders: the potential of Theorem A over one pass, exact mean over all orders. Random states: no increase; adverse states: increases ----
def one_pass(P, x, g, eta):
    p = np.ones(P.n) / P.n; phi1 = 0.0
    for order in itertools.permutations(range(P.n)):
        xx, gg = x, g
        for j in order: xx, gg, _ = step(P, "E", xx, gg, j, eta, p)
        phi1 += pot(P, "E", xx, gg, eta, p) / math.factorial(P.n)
    return phi1 / pot(P, "E", x, g, eta, p)
worst = -1e9; cnt = 0
for trial in range(60):
    kind = ("quad", "logi")[trial % 2]; n = 3 + trial % 2; P = Prob(rng, n, 3, kind, 0.0); eta = 10 ** rng.uniform(-1.5, 2) / P.L.max()
    r = one_pass(P, P.xs + rng.normal(size=3), P.gs + rng.normal(size=(n, 3)) * 10 ** rng.uniform(-1, 1), eta); worst = max(worst, r); cnt += r > 1 + 1e-9
worst2 = -1e9; cnt2 = 0
for trial in range(150):                                                  # adverse: point far from x*, table almost exact (errors along the rows, of mean zero), large steps
    n = 4; P = Prob(rng, n, 2, "quad", 0.0); eta = 10 ** rng.uniform(1.5, 3) / P.L.max(); dd = (rng.normal(size=n) * 10 ** rng.uniform(-2, -1))[:, None] * P.a
    r = one_pass(P, P.xs + rng.normal(size=2) * 10 ** rng.uniform(0, 1), P.gs + dd - dd.mean(0), eta); worst2 = max(worst2, r); cnt2 += r > 1 + 1e-9
line(cnt2 > 0, "PERM counter-example", f"constant step, lam = 0, all orders of one pass: E Phi_after/Phi_before <= {worst:.3f} on 60 random states ({cnt} increases), "
     f"but up to {worst2:.3f} on 150 adverse states (point far, table almost exact, steps of 30 to 1000 / L_max; {cnt2} increases): no per-pass version of Theorem A with this potential")

# ---- 11. blocks: a fixed partition is Theorem A for the block functions; rows drawn afresh in blocks: only a bounded step ----
worst = -1e9; worst2 = -1e9
for trial in range(100):
    n, B, d = 6, 2, 3; P = Prob(rng, n, d, "quad", 0.0); blocks = [(0, 1), (2, 3), (4, 5)]; nb = 3
    H = [sum(P.h[i] * np.outer(P.a[i], P.a[i]) for i in S) / B for S in blocks]; LS = np.array([np.linalg.eigvalsh(h)[-1] for h in H]); c = [sum(P.h[i] * P.b[i] * P.a[i] for i in S) / B for S in blocks]
    GS = np.array([H[s] @ P.xs - c[s] for s in range(nb)]); eta = 10 ** rng.uniform(-2, 2); gam = eta; x = P.xs + rng.normal(size=d); G = GS + rng.normal(size=(nb, d))
    al = lambda t: t * t + (1 - 1 / nb) * 2 * t / LS; b0 = gam * gam + 2 * gam / LS; lo, hi = 0.0, 4 * eta + 4 / LS.min()
    for _ in range(100):
        mid = 0.5 * (lo + hi); lo, hi = (mid, hi) if np.all(al(mid) <= b0) else (lo, mid)
    phi0 = ((x - P.xs) ** 2).sum() + (al(gam) * ((G - GS) ** 2).sum(1)).sum(); phi1 = 0.0
    for s in range(nb):
        z = x - eta * G.mean(0) + gam * G[s]; xp = np.linalg.solve(np.eye(d) + gam * H[s], z + gam * c[s]); G2 = G.copy(); G2[s] = H[s] @ xp - c[s]
        phi1 += (((xp - P.xs) ** 2).sum() + (al(lo) * ((G2 - GS) ** 2).sum(1)).sum()) / nb
    worst = max(worst, (phi1 - phi0) / phi0)
    # rows drawn afresh: all 15 pairs, one table entry per row, potential |e|^2 + sum (2 gam/(B L_i)) |d_i|^2, gam <= 2B(n-1)/((n-B) L_max)
    gam = rng.uniform(0.05, 1) * 2 * B * (n - 1) / ((n - B) * P.L.max()); g = P.gs + rng.normal(size=(n, d)); wt = 2 * gam / (B * P.L)
    phi0 = ((x - P.xs) ** 2).sum() + (wt * ((g - P.gs) ** 2).sum(1)).sum(); phi1 = 0.0; pairs = list(itertools.combinations(range(n), B))
    for S in pairs:
        HS = sum(P.h[i] * np.outer(P.a[i], P.a[i]) for i in S) / B; cS = sum(P.h[i] * P.b[i] * P.a[i] for i in S) / B
        z = x - gam * g.mean(0) + gam * g[list(S)].mean(0); xp = np.linalg.solve(np.eye(d) + gam * HS, z + gam * cS); g2 = g.copy()
        for i in S: g2[i] = P.h[i] * (P.a[i] @ xp - P.b[i]) * P.a[i]
        phi1 += (((xp - P.xs) ** 2).sum() + (wt * ((g2 - P.gs) ** 2).sum(1)).sum()) / len(pairs)
    worst2 = max(worst2, (phi1 - phi0) / phi0)
line(worst < 1e-9, "PB blocks, fixed partition", f"Theorem A with the smoothness of each block: max (E Phi+ - Phi)/Phi = {worst:.1e} (100 states, 3 blocks of 2 rows)")
line(worst2 < 1e-9, "PB blocks drawn afresh", f"potential |e|^2 + sum 2 gamma/(B L_i)|d_i|^2, gamma <= 2B(n-1)/((n-B)L_max): max (E Phi+ - Phi)/Phi = {worst2:.1e} (all 15 pairs of 6 rows)")
# ---- 12. Theorem B: fixed metric M, ridge implicit in the drift (in the metric), blocks of rows treated side by side with the inflation be ----
def block_step(P, M, x, g, S, eta, pi, be):
    """v = (I + eta lam M)^-1 (x - eta M gbar); every row i of S from v: y_i + be gam_i M grad f_i(y_i) = v + be gam_i M g_i; x+ = v + sum_S gam_i M (g_i - g_i+)."""
    gam = eta / (P.n * pi); v = np.linalg.solve(np.eye(P.d) + eta * P.lam * M, x - eta * M @ g.mean(0)); g2 = g.copy(); xp = v.copy(); mv = []
    for i in S:
        a = P.a[i]; s = a @ M @ a; r = scal(P, i, a @ (v + be * gam[i] * M @ g[i]), be * gam[i] * s); w = gam[i] * M @ (g[i] - r * a); g2[i] = r * a; xp = xp + w; mv.append(w)
    return xp, g2, v, mv
def potB(P, M, Mi, LM, x, g, eta, pi, be, mu):                              # |e|^2_{M^-1} + sum_i (a_i/rho) |d_i|^2_M, a_i = be gam^2 + (1 - pi_i)(2/L_i) gam
    gam = eta / (P.n * pi); e = x - P.xs; d = g - P.gs
    return e @ Mi @ e + ((be * gam ** 2 + (1 - pi) * 2 * gam / LM) * (1 + 2 * eta * mu) * np.einsum("ij,jk,ik->i", d, M, d)).sum()
def nextB(P, LM, eta, pi, be, mu):                                          # largest eta' with a_i(eta') <= b_i(eta) / (1 + 2 eta' mu) for all rows
    gam = eta / (P.n * pi); b = be * gam ** 2 + 2 * gam / LM; lo, hi = 0.0, eta
    ok = lambda t: np.all((be * (t / (P.n * pi)) ** 2 + (1 - pi) * 2 * (t / (P.n * pi)) / LM) * (1 + 2 * t * mu) <= b)
    while ok(hi): hi *= 2
    for _ in range(200):
        mid = 0.5 * (lo + hi); lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return lo
res = {"B": -1e9, "cos": -1e9, "H": -1e9}; nH = 0; fail1 = 0; n1 = 0; chk = 0.0
for trial in range(240):
    kind = ("quad", "logi")[trial % 2]; lam = (0.0, 0.05, 0.5)[(trial // 2) % 3]; n, d, B = 6, 3, (2, 3)[(trial // 6) % 2]; P = Prob(rng, n, d, kind, lam)
    if trial % 4 >= 2: P.a[:] = P.a[0] * rng.uniform(0.5, 2, n)[:, None] + 0.3 * rng.normal(size=(n, d))                      # nearly parallel rows
    if trial % 4 >= 2:
        P.a2 = (P.a ** 2).sum(1); x_ = np.zeros(d)
        for _ in range(200): x_ = x_ - np.linalg.solve((P.a * P.d2(P.a @ x_)[:, None]).T @ P.a / n + lam * np.eye(d) + 1e-13 * np.eye(d), P.grad(x_))
        P.xs = x_; P.gs = P.d1(P.a @ x_)[:, None] * P.a
        if np.abs(P.grad(x_)).max() > 1e-9: continue
    Q = rng.normal(size=(d, d)); M = Q @ Q.T + 0.1 * np.eye(d); M *= 10 ** rng.uniform(-1, 1); Mi = np.linalg.inv(M); ev = np.linalg.eigvalsh(M); mu = lam * ev[0]
    sM = np.einsum("ij,jk,ik->i", P.a, M, P.a); LM = (P.h if kind == "quad" else P.c / 4) * sM
    sets = list(itertools.combinations(range(n), B)); q = rng.dirichlet(np.ones(len(sets)) * 2) if trial % 3 else np.ones(len(sets)) / len(sets)
    pi = np.array([sum(q[k] for k, S in enumerate(sets) if i in S) for i in range(n)]); eta = 10 ** rng.uniform(-2, 2) * B / LM.max()
    x = P.xs + rng.normal(size=d); g = P.gs + rng.normal(size=(n, d)) * 10 ** rng.uniform(-1, 1)
    cosm = (P.a @ M @ P.a.T) / np.sqrt(np.outer(sM, sM)); bcos = max(np.linalg.eigvalsh(cosm[np.ix_(S, S)])[-1] for S in sets)
    for name, be in (("B", float(B)), ("cos", bcos), ("H", rng.uniform(1, bcos)), ("one", 1.0)):
        eta2 = nextB(P, LM, eta, pi, be, mu); phi0 = potB(P, M, Mi, LM, x, g, eta, pi, be, mu); phi1 = 0.0; sq = ssq = 0.0
        for k, S in enumerate(sets):
            xp, g2, v, mv = block_step(P, M, x, g, S, eta, pi, be); phi1 += q[k] * potB(P, M, Mi, LM, xp, g2, eta2, pi, be, mu) * (1 + 2 * eta * mu)
            tot = sum(mv); sq += q[k] * tot @ Mi @ tot; ssq += q[k] * sum(w @ Mi @ w for w in mv)
        t_ = lam * (v - P.xs) - (g - P.gs).mean(0); bonus = eta ** 2 * (1 + 2 * eta * mu) / (1 + 2 * eta * lam * ev[-1]) * (t_ @ M @ t_); rel = (phi1 + bonus - phi0) / phi0
        if name in ("B", "cos"): res[name] = max(res[name], rel); chk = max(chk, (sq - be * ssq) / ssq)
        elif name == "H":
            if sq <= be * ssq: res["H"] = max(res["H"], rel); nH += 1
        else: n1 += 1; fail1 += rel > 1e-9
line(max(res.values()) < 1e-9 and chk < 1e-9, "TB metric, ridge in drift, blocks", f"max (E Phi_k+1 + R_k - Phi_k)/Phi_k: inflation = block size {res['B']:.1e}; = largest eigenvalue of the cosines of the block {res['cos']:.1e}; "
     f"smaller inflation in the {nH} states where E|sum w_i|^2 <= be E sum|w_i|^2 holds: {res['H']:.1e}  (random metrics, laws of blocks, all blocks of 2 or 3 rows among 6)")
line(fail1 > 0, "TB: the inflation is needed", f"with inflation 1 the potential increases in exact mean in {fail1} of {n1} states")

# ---- 12b. Theorem B over whole runs: exact mean over all sequences of blocks (4 rows, blocks of 2, 4 steps: 1296 sequences), growing steps ----
worst = 0.0; rep = []
for kind, lam in (("quad", 0.0), ("logi", 0.0), ("logi", 0.3), ("quad", 0.3)):
    n, d, B, K = 4, 2, 2, 4; P = Prob(rng, n, d, kind, lam); Q = rng.normal(size=(d, d)); M = Q @ Q.T + 0.2 * np.eye(d); Mi = np.linalg.inv(M); mu = lam * np.linalg.eigvalsh(M)[0]
    sM = np.einsum("ij,jk,ik->i", P.a, M, P.a); LM = (P.h if kind == "quad" else P.c / 4) * sM; sets = list(itertools.combinations(range(n), B)); pi = np.full(n, B / n)
    cosm = (P.a @ M @ P.a.T) / np.sqrt(np.outer(sM, sM)); be = max(np.linalg.eigvalsh(cosm[np.ix_(S, S)])[-1] for S in sets); etas = [0.5 * B / LM.max()]
    for k in range(K): etas.append(nextB(P, LM, etas[-1], pi, be, mu))
    A = np.cumprod([1] + [1 + 2 * e * mu for e in etas[:-1]]); x0 = P.xs + rng.normal(size=d); g0 = np.zeros((n, d)); phi0 = potB(P, M, Mi, LM, x0, g0, etas[0], pi, be, mu)
    def walk(k, x, g, w):
        if k == K: return w * A[K] * potB(P, M, Mi, LM, x, g, etas[K], pi, be, mu)
        return sum(walk(k + 1, *block_step(P, M, x, g, S, etas[k], pi, be)[:2], w / len(sets)) for S in sets)
    r = walk(0, x0, g0, 1.0) / phi0; worst = max(worst, r); rep.append(f"{kind}/lam={lam:g}: {r:.3f} (inflation {be:.2f}, last step = {etas[K] / etas[0]:.2f} x first)")
line(worst <= 1 + 1e-9, "TB whole run, exact mean", "E Phi_4 / Phi_0, table = 0 at the start, steps at equality in the growth condition:  " + "   ".join(rep))

# ---- 13. the end of the growth (ridge in the drift): constant own steps allowed by the count, guaranteed exponent, exact rate on orthogonal rows ----
bad = 0.0
for trial in range(2000):
    n = int(rng.integers(2, 500)); L = 10 ** rng.uniform(-1, 2); mu = 10 ** rng.uniform(-6, 0); be = rng.uniform(1, 8); pi = rng.uniform(0.2, 1) / n * min(n, 8); gam = 10 ** rng.uniform(-3, 3) / L; eta = n * pi * gam
    lhs = (be * gam ** 2 + (1 - pi) * 2 * gam / L) * (1 + 2 * eta * mu) - (be * gam ** 2 + 2 * gam / L); cond = n * mu * gam * (be * L * gam + 2 * (1 - pi)) - 1    # same sign
    th = (1 - pi) / math.sqrt(be * L / (n * mu)); gs = (math.sqrt(1 + th * th) - th) / math.sqrt(be * n * mu * L)
    bad = max(bad, float((lhs > 0) != (cond > 0) and abs(cond) > 1e-9), abs(n * mu * gs * (be * L * gs + 2 * (1 - pi)) - 1))
line(bad < 1e-9, "C4 constant steps, ridge in drift", "a constant own step g satisfies the growth condition iff n mu g (be L g + 2(1 - pi)) <= 1; largest: (sqrt(1+th^2) - th)/sqrt(be n mu L), th = (1-pi)/sqrt(be L/(n mu))")
def exact_rate(n, kap, c):
    """orthogonal rows f_i = x_i^2/2 (L = 1), ridge mu = 1/(n kap) implicit in the drift, uniform draws, own step c/sqrt(n mu L): factor per pass of the second moments (exact)."""
    mu = 1 / (n * kap); u = c / math.sqrt(n * mu); m = u * mu; p = 1 / n; al = 1 / (1 + m); bt = al * u / n; c1 = al / (1 + u); c2 = u * (1 - al / n) / (1 + u)
    Mx = (1 - p) * np.array([[al * al, -2 * al * bt, bt * bt], [0, al, -bt], [0, 0, 1.0]]) + p * np.array([[c1 * c1, 2 * c1 * c2, c2 * c2]] * 3)
    gua = max(1 / (1 + 2 * m), 1 / (1 + 2 * u / (n * u * (u + 2 * (1 - p)))))                 # guaranteed factor per step: 1/(1 + 2 g mu'), mu' = min(mu, 1/(n g (L g + 2(1-p))))
    return max(abs(np.linalg.eigvals(Mx))) ** n, gua ** n
rep = []; ok = True
for kap in (1e2, 1e4):
    row = []
    for c in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
        ex, gu = exact_rate(1000, kap, c); ok &= ex <= gu * (1 + 1e-9); row.append(f"{c:g}: {ex:.4f} ({gu:.4f})")
    cs = np.exp(np.linspace(math.log(0.05), math.log(50), 600)); best = cs[int(np.argmin([exact_rate(1000, kap, c)[0] for c in cs]))]
    rep.append(f"L/(n mu) = {kap:g}: " + "  ".join(row) + f";  best exact at {best:.2f} x 1/sqrt(n mu L)")
line(ok, "C4 exact rate, orthogonal rows", "factor per pass of the squared error, exact (guaranteed), own step = c/sqrt(n mu L), n = 1000:\n     " + "\n     ".join(rep))
print(f"{'ALL OK' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}   ({time.time() - T0:.1f} s)")
sys.exit(1 if FAILS else 0)
