"""Numerical checks of the section r10_value.tex (the rate in function value of the row method).  python3 check_value.py [author | referee | second]   (one process; no argument: the three parts)
Part I (author), Part II (hostile referee) and Part III (second reader), each with its own code written from the statements only, share the function that prints a line (Part III also takes `biggest` from Part II).
Row method (beta = 1) and relaxed row method (beta > 1), no ridge, uniform draws:
  v = x - eta gbar;  w = prox_{beta eta f_j}(v + beta eta g_j);  g_j+ = grad f_j(w);  x+ = v + eta (g_j - g_j+).
Every expectation is exact: enumeration of the row, of all sequences of rows, second moments (least squares), or their limit for many rows (an ODE); except in t_huber, t_lower and t_block (independent runs).
One line per checked statement: OK / FAIL (a proved statement), NUM (numerical only), the label used in the text, the worst case found."""
import itertools, math, sys, time
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eigh
T0 = time.time(); FAILS = []
def line(ok, name, text):
    if not ok: FAILS.append(name)
    print(f"{'OK  ' if ok else 'FAIL'} {name:30s} {text}", flush=True)
sig = lambda s: 0.5 * (1 + np.tanh(0.5 * s))

# ------------------------------------------------------------------ rows f_i(x) = phi_i(a_i.x), convex and smooth
class Rows:
    """'quad': phi = (h/2)(s-b)^2, L_i = h|a|^2.   'logi': phi = c(log(1+e^s) - t s), L_i = c|a|^2/4."""
    def __init__(self, rng, n, d, kind):
        self.n, self.d, self.kind = n, d, kind; self.a = rng.normal(size=(n, d)); self.a2 = (self.a ** 2).sum(1)
        if kind == "quad": self.h = rng.uniform(0.3, 3, n); self.b = rng.normal(size=n); self.Li = self.h * self.a2
        else: self.c = rng.uniform(0.5, 4, n); self.t = rng.uniform(0.1, 0.9, n); self.Li = self.c * self.a2 / 4
        self.L = self.Li.max(); x = np.zeros(d)
        for _ in range(300):
            s = self.a @ x; H = (self.a * self.d2(s)[:, None]).T @ self.a / n; x = x - np.linalg.solve(H, self.d1(s) @ self.a / n)
        self.xs = x; self.gs = self.d1(self.a @ x)[:, None] * self.a; self.Fs = self.F(x); assert np.abs(self.gs.mean(0)).max() < 1e-10
    def d1(self, s): return self.h * (s - self.b) if self.kind == "quad" else self.c * (sig(s) - self.t)
    def d2(self, s): return self.h + 0 * s if self.kind == "quad" else self.c * sig(s) * (1 - sig(s))
    def val(self, s): return 0.5 * self.h * (s - self.b) ** 2 if self.kind == "quad" else self.c * (np.logaddexp(0, s) - self.t * s)
    def F(self, x): return self.val(self.a @ x).mean()
    def grads(self, x): return self.d1(self.a @ x)[:, None] * self.a                      # the n gradients at x
    def lag(self, x, xi):                                                                # Lag(x; xi): every row replaced by its tangent plane at xi_i
        s = np.einsum("id,id->i", self.a, xi); return float(np.mean(self.val(s) + self.d1(s) * (self.a @ x - s)))
    def prox(self, i, z, gam):
        """w with w + gam grad f_i(w) = z; returns w, grad f_i(w)."""
        a, a2, az = self.a[i], self.a2[i], self.a[i] @ z
        if self.kind == "quad": s = (az + gam * a2 * self.h[i] * self.b[i]) / (1 + gam * a2 * self.h[i]); r = self.h[i] * (s - self.b[i])
        else:
            c, t = self.c[i], self.t[i]; lo, hi = az - gam * a2 * c * (1 - t), az + gam * a2 * c * t; s = 0.5 * (lo + hi)
            for _ in range(200):
                m = s + gam * a2 * c * (sig(s) - t) - az
                if m > 0: hi = s
                else: lo = s
                ns = s - m / (1 + gam * a2 * c * sig(s) * (1 - sig(s)))
                if not (lo < ns < hi): ns = 0.5 * (lo + hi)
                if abs(ns - s) < 1e-15 * (1 + abs(s)): s = ns; break
                s = ns
            r = c * (sig(s) - t)
        return z - gam * r * a, r * a

def would(P, x, g, eta, beta):
    """drifted point v and, for every row i, the point w_i and the gradient ghat_i that a visit of row i would give."""
    v = x - eta * g.mean(0); W = np.zeros_like(g); Gh = np.zeros_like(g)
    for i in range(P.n): W[i], Gh[i] = P.prox(i, v + beta * eta * g[i], beta * eta)
    return v, W, Gh

def largest(u, n):                                                                       # largest own step (times L) allowed after u by (G_beta)
    c = 1 - 1.0 / n; return 0.5 * (-c + math.sqrt(c * c + 4 * (u * u + u)))
def sched(u0, sigma, n, K):                                                              # own steps (times L) of the schedule (S): u+ = u + min(u/2, sigma)/n
    u = [u0]
    for _ in range(K - 1): u.append(u[-1] + min(u[-1] / 2, sigma) / n)
    return np.array(u)

# ------------------------------------------------------------------ 1. the gap inequality of one step (Proposition gv-gap)
def check_gap(rng):
    worst = -np.inf; cnt = 0
    for trial in range(240):
        n, d = int(rng.integers(2, 6)), int(rng.integers(1, 5)); kind = "quad" if trial % 2 else "logi"
        if d > n: d = n
        P = Rows(rng, n, d, kind); L = P.L; beta = [1.0, 1.3, 2.0, 5.0][trial % 4]; eta = float(np.exp(rng.uniform(-3, 3))) / L
        x = P.xs + rng.normal(size=d) * np.exp(rng.uniform(-2, 2)); g = P.gs + rng.normal(size=(n, d)) * np.exp(rng.uniform(-2, 2))
        xr = P.xs + rng.normal(size=d); xi = rng.normal(size=(n, d)) * 2; y = np.array([P.grads(xi[i])[i] for i in range(n)])
        v, W, Gh = would(P, x, g, eta, beta)
        ce, cb = beta * eta ** 2 + eta / L, beta * eta ** 2 + (1 - 1 / n) * eta / L
        mean_next = 0.0
        for j in range(n):
            xp = v + eta * (g[j] - Gh[j]); gp = g.copy(); gp[j] = Gh[j]
            mean_next += (np.sum((xp - xr) ** 2) + ce * np.sum((y - gp) ** 2)) / n
        lhs = 2 * eta * (P.lag(v, xi) - P.lag(xr, W)) + mean_next + np.sum((x - v) ** 2) + (beta - 1) * eta ** 2 / n * np.sum((g - Gh) ** 2)
        rhs = np.sum((x - xr) ** 2) + cb * np.sum((y - g) ** 2)
        worst = max(worst, (lhs - rhs) / (abs(lhs) + abs(rhs))); cnt += 1
    line(worst < 1e-9, "gv-gap (a), one step", f"{cnt} random states, rows quad and logistic, beta in 1..5: largest (left - right)/scale = {worst:.1e}")

# ------------------------------------------------------------------ 2. all sequences of rows (Proposition gv-gap (c))
def enum_master(rng, n, d, K, kind, beta, tag):
    P = Rows(rng, n, d, kind); L = P.L
    u = [float(np.exp(rng.uniform(-1.5, 1.0)))]
    for _ in range(K - 1): u.append(largest(u[-1], n))                                 # the largest steps allowed: the inequality is tested on its border
    eta = np.array(u) / (beta * L); c = beta * eta ** 2 + eta / L; c0p = beta * eta[0] ** 2 + (1 - 1 / n) * eta[0] / L
    S = eta.sum(); qK = (beta * eta + 1 / L).max()
    x0 = P.xs + rng.normal(size=d) * 1.5; g0 = P.gs + rng.normal(size=(n, d)) * float(np.exp(rng.uniform(-1, 1))) if tag else np.zeros((n, d))
    R02, D0 = np.sum((x0 - P.xs) ** 2), np.sum((g0 - P.gs) ** 2)
    acc = dict(G=0.0, psi=0.0, cross=0.0, W=0.0, cs=0.0, V=0.0); leaves = [0]
    def rec(k, x, g, sv, M, Wp, prob, val=0.0):
        if k == K:
            vb = sv / S; G = P.F(vb) - P.Fs; y = P.grads(vb)
            acc["G"] += prob * G; acc["psi"] += prob * (R02 + c0p * np.sum((y - g0) ** 2)); acc["cross"] += prob * (-2 * np.sum((y - P.gs) * M))
            acc["W"] += prob * Wp; acc["V"] += prob * val; acc["cs"] += prob * (2 * L * n * G - np.sum((y - P.gs) ** 2)); leaves[0] += 1; return
        v, W, Gh = would(P, x, g, eta[k], beta); Dl = Gh - g; Wn = Wp + eta[k] ** 2 / n * np.sum(Dl ** 2)
        for j in range(n):
            gp = g.copy(); gp[j] = Gh[j]; Mn = M - c[k] / n * Dl; Mn[j] = Mn[j] + c[k] * Dl[j]
            rec(k + 1, v + eta[k] * (g[j] - Gh[j]), gp, sv + eta[k] * v, Mn, Wn, prob / n, val + eta[k] * (P.F(v) - P.Fs))
    rec(0, x0, g0, np.zeros(d), np.zeros((n, d)), 0.0, 1.0)
    EG, W = acc["G"], acc["W"]
    r1 = (2 * S * EG + (beta - 1) * W) - (acc["psi"] + acc["cross"])                 # master inequality (a), must be <= 0
    worst2 = -np.inf
    for alpha in [qK ** 2 / max(beta - 1, 1e-3), S / (2 * L * n), 0.1 * S / (L * n), 3 * qK ** 2]:
        lhs = 2 * (S - L * n * (alpha + 2 * c0p)) * EG + (beta - 1 - qK ** 2 / alpha) * W; rhs = R02 + 2 * c0p * D0
        worst2 = max(worst2, (lhs - rhs) / (abs(lhs) + rhs))
    elem = max(2 * S * EG, 2 * acc["V"]) / (R02 + (1 + beta * u[-1]) * W)                # (d): E F(vbar) and the weighted mean of the E F(v_k), against |x0-x*|^2 + (1 + beta u_{K-1}) W_K
    return r1 / (acc["psi"] + abs(acc["cross"]) + 2 * S * EG), worst2, acc["cs"], leaves[0], elem

def check_master(rng):
    w1 = w2 = -np.inf; cs = np.inf; tot = 0; cases = 0; el = 0.0
    for (n, d, K) in [(2, 2, 8), (2, 1, 8), (3, 2, 6), (3, 3, 6), (4, 2, 5)]:
        for kind in ("quad", "logi"):
            for beta in (1.0, 2.0):
                for tag in (0, 1):
                    r1, r2, c_, lv, e_ = enum_master(rng, n, d, K, kind, beta, tag); el = max(el, e_); w1, w2, cs = max(w1, r1), max(w2, r2), min(cs, c_); tot += lv; cases += 1
    line(w1 < 1e-9, "gv-gap (c), random reference", f"{cases} problems, {tot} sequences, largest steps: largest (left - right)/scale = {w1:.1e}")
    line(w2 < 1e-9, "gv-gap (c), four alphas", f"same problems: largest (left - right)/scale = {w2:.1e};  2Ln(F-F*) - sum|y_i-g_i*|^2 >= {cs:.1e}")
    line(el <= 1, "gv-gap (d), no lower end on T", f"same problems: 2 sum eta_k E[F(v_k)-F*] / (|x0-x*|^2 + (1 + beta u_(K-1)) W_K) <= {el:.3f}")

# ------------------------------------------------------------------ 3. least-squares rows: exact second moments of (e, table, sum of drifted points)
class LS:
    """f_i(x) = (h_i/2)(a_i.x - c_i)^2, |a_i| = 1, L = max h_i.  State z = (e = x - x*, delta_i with g_i - g_i* = delta_i a_i, s = sum_k eta_k (v_k - x*))."""
    def __init__(self, rng, n, d, cond=None, equal=False):
        a = rng.normal(size=(n, d))
        if cond is not None: a = a @ np.diag(np.exp(rng.uniform(-cond, 0, d)))          # badly conditioned directions
        self.a = a / np.linalg.norm(a, axis=1)[:, None]; self.n, self.d = n, d
        self.h = np.ones(n) if equal else rng.uniform(0.3, 1.0, n); self.h[int(rng.integers(n))] = 1.0; self.L = 1.0
        self.H = (self.a * self.h[:, None]).T @ self.a / n; self.D = 2 * d + n
    def maps(self, eta, beta, lam=0.0):
        n, d, D, a, h = self.n, self.d, self.D, self.a, self.h; rho = beta * eta
        V = np.zeros((d, D)); V[:, :d] = (1 - eta * lam) * np.eye(d); V[:, d:d + n] = -eta / n * a.T   # v - x*
        tau = (a @ V) ; tau[:, d:d + n] += rho * np.eye(n); tau /= (1 + rho * h)[:, None] # a_j.(w_j - x*)
        Dl = h[:, None] * tau; Dl[:, d:d + n] -= np.eye(n)                                 # change of delta_j if row j is visited
        B0 = np.zeros((D, D)); B0[:d] = V; B0[d:d + n, d:d + n] = np.eye(n); B0[d + n:] = eta * V; B0[d + n:, d + n:] = np.eye(d)
        C = np.zeros((n, D)); C[:, :d] = -eta * a; C[:, d:d + n] = np.eye(n)              # B_j = B0 + outer(C_j, Dl_j)
        return B0, C, Dl
    def run(self, z0, etas, beta, marks):
        """forward second moments; returns {K: (E[F(vbar_K)-F*], F(E vbar_K)-F*, W_K, S_K)}"""
        n, d = self.n, self.d; M = np.outer(z0, z0); m = z0.copy(); W = S = 0.0; out = {}
        for k, eta in enumerate(etas):
            B0, C, Dl = self.maps(eta, beta); X = B0 @ M @ Dl.T; q = np.einsum("ij,jk,ik->i", Dl, M, Dl)
            W += eta ** 2 / n * q.sum(); M = B0 @ M @ B0.T + (C.T @ X.T + X @ C + (C.T * q) @ C) / n; m = B0 @ m + C.T @ (Dl @ m) / n; S += eta
            if k + 1 in marks:
                Mss = M[d + n:, d + n:]; ms = m[d + n:]; out[k + 1] = (0.5 * np.sum(self.H * Mss) / S ** 2, 0.5 * ms @ self.H @ ms / S ** 2, W, S)
        return out

def check_ls(rng):
    worst_thm = worst_mv = worst_b1 = worst_w1 = worst_bias = -np.inf; nthm = 0; tight = 0.0
    for trial in range(36):
        n, d = int(rng.integers(2, 8)), int(rng.integers(1, 6)); P = LS(rng, n, d, cond=None if trial % 3 else 3.0); L = P.L
        z0 = np.concatenate([rng.normal(size=d), rng.normal(size=n) * float(np.exp(rng.uniform(-2, 1))) * (trial % 4 > 0), np.zeros(d)])
        R02, D0 = np.sum(z0[:d] ** 2), np.sum(z0[d:d + n] ** 2); T = 70; K = n * T; marks = set(n * t for t in (1, 2, 4, 8, 16, 24, 32, 48, 70))
        for beta, sigma, u0 in [(2.0, 0.125, 0.25), (2.0, 0.2, 0.05), (3.0, 0.25, 1.0), (1.5, 0.08, 0.3), (1.0, 0.25, 0.25), (1.0, 0.125, 1.0)]:
            u = sched(u0, sigma, n, K); eta = u / (beta * L); c0p = beta * eta[0] ** 2 + (1 - 1 / n) * eta[0] / L
            assert all(u[k + 1] ** 2 + (1 - 1 / n) * u[k + 1] <= u[k] ** 2 + u[k] + 1e-13 for k in range(K - 1))
            out = P.run(z0, eta, beta, marks)
            for Kk, (EG, BG, W, S) in out.items():
                qK = (u[Kk - 1] + 1) / L; psi = R02 + 2 * c0p * D0
                worst_bias = max(worst_bias, BG * 2 * (S - 2 * c0p * L * n) / psi - 1) if S > 2 * c0p * L * n else worst_bias
                if beta > 1:
                    worst_mv = max(worst_mv, (beta - 1) * W / (R02 + c0p * D0) - 1)
                    den = 2 * (S - L * n * (qK ** 2 / (beta - 1) + 2 * c0p))
                    if den > 0: nthm += 1; worst_thm = max(worst_thm, EG * den / psi - 1); tight = max(tight, EG * den / psi)
                else:
                    alpha = S / (2 * L * n) - 2 * c0p
                    Phi0 = R02 + (eta[0] ** 2 + (1 - 1 / n) * 2 * eta[0] / P.h) @ (z0[d:d + n] ** 2)
                    worst_w1 = max(worst_w1, W / (2 * R02 + 4 * (Kk / n) * Phi0) - 1)
                    if alpha > 0: worst_b1 = max(worst_b1, S * EG / (psi + qK ** 2 * W / alpha) - 1)
    line(worst_thm < 1e-9, "gv-relax (value)", f"least squares, 36 problems x 4 schedules, {nthm} cases with a positive denominator: largest E[F-F*]/bound = {tight:.3f}")
    line(worst_mv < 1e-9, "gv-gap (b), moves", f"(beta-1) W_K <= |e0|^2 + c0' D0: largest left/right = {1 + worst_mv:.3f}")
    line(worst_b1 < 1e-9 and worst_w1 < 1e-9, "gv-gap (c), beta = 1", f"S_K E[F-F*] <= Psi + q^2 W_K/alpha: largest left/right = {1 + worst_b1:.3f};  W_K <= (2+4T) Phi_0: {1 + worst_w1:.3f}")
    line(worst_bias < 1e-9, "cor:gs-value (mean point)", f"F(E vbar_K)-F* <= Psi'/(2(S_K - 2 c0' L n)), all beta: largest left/right = {1 + worst_bias:.3f}")

# ------------------------------------------------------------------ 4. orthogonal rows: the bound at half slope is false for the mean value
def orth(n, T, beta, mode, marks):
    """f_i = x_i^2/2, x0 = ones, table 0: one coordinate, exact second moments of (x, g, s). mode 'max': largest own steps from 1/2; else slope."""
    z0 = np.array([1.0, 0.0, 0.0]); M = np.outer(z0, z0); m = z0.copy(); S = W = 0.0; out = {}; p = 1.0 / n; u = 0.5; c0p = None
    for k in range(n * T):
        if k: u = largest(u, n) if mode == "max" else min(u + mode / n, largest(u, n))
        rho = u; eta = rho / beta
        if c0p is None: c0p = beta * eta ** 2 + (1 - p) * eta
        vrow = np.array([1.0, -eta / n, 0.0]); srow = np.array([eta, -eta * eta / n, 1.0]); wrow = np.array([1 / (1 + rho), (rho - eta / n) / (1 + rho), 0.0])
        drow = wrow - np.array([0.0, 1.0, 0.0]); An = np.array([vrow, [0.0, 1.0, 0.0], srow]); Av = np.array([vrow - eta * drow, wrow, srow])
        W += eta * eta * (drow @ M @ drow); M = p * (Av @ M @ Av.T) + (1 - p) * (An @ M @ An.T); m = p * (Av @ m) + (1 - p) * (An @ m); S += eta
        if (k + 1) % n == 0 and (k + 1) // n in marks:
            den = 2 * (S - c0p * n) / n                                                  # F(E vbar)-F* <= |x0|^2/(2(S_K - c0' L n)), |x0|^2 = n, F = |x|^2/(2n)
            out[(k + 1) // n] = (0.5 * M[2, 2] / S ** 2 * den, 0.5 * m[2] ** 2 / S ** 2 * den, W / n)
    return out

def check_orth():
    marks = (5, 10, 20, 40); o1 = orth(1000, 40, 1.0, "max", (1, 2, 3, 4) + marks); o2 = orth(1000, 40, 2.0, "max", marks); o3 = orth(1000, 40, 1.0, 0.25, marks)
    r = [o1[t][0] for t in marks]; ex = math.log(r[3] / r[1]) / math.log(4)
    line(r[3] > r[2] > r[1] > 1 and max(o1[t][1] for t in marks) <= 1, "gv-half (b), finite n",
         "orthogonal rows n=1000, largest steps of (G'): E[F(vbar)-F*]/(bound of the mean point) = " + ", ".join(f"{x:.2f}" for x in r) + f" at T=5,10,20,40 (grows like T^{ex:.2f}); the mean point itself: {max(o1[t][1] for t in marks):.3f}")
    print("NUM  gv-half, few passes            the bound |x0|^2/(2(S_K - c0' L n)) is void at T = 1 (S_K < c0' L n); ratios of the mean point at T = 1, 2, 3, 4: " + ", ".join(f"{o1[t][1]:.2f}" for t in (1, 2, 3, 4)) + "; of the mean value: " + ", ".join(f"{o1[t][0]:.2f}" for t in (1, 2, 3, 4)), flush=True)
    line(max(o2[t][0] for t in marks) < 1, "gv-relax, same example", "same ratio: " + ", ".join(f"{o2[t][0]:.3f}" for t in marks) + f";  W_K/|x0|^2 = {o2[40][2]:.3f} (beta=2), {o1[40][2]:.2f} (beta=1)")
    line(o3[40][0] < o3[20][0], "gv-half, slope 1/4 (NUM)", "same ratio: " + ", ".join(f"{o3[t][0]:.3f}" for t in marks) + f";  W_K/|x0|^2 = {o3[40][2]:.2f} (numerical: the ratio decreases)")

# ------------------------------------------------------------------ 5. the schedules and the constants of Theorem gv-relax and Corollary gv-visits
def check_sched():
    ok = True; worst = np.inf
    for n in (2, 3, 7, 50, 1000):
        for sigma in (0.25, 0.125, 0.03):
            for u0 in (1e-4, 0.01, 0.2, 0.5, 3.0):
                u = sched(u0, sigma, n, 40 * n); ok &= bool(np.all(u[1:] ** 2 + (1 - 1 / n) * u[1:] <= u[:-1] ** 2 + u[:-1] + 1e-13 * (1 + u[:-1] ** 2)))
    line(ok, "gv-relax, schedules", "75 schedules, n = 2..1000, sigma <= 1/4, u0 = 1e-4..3: u+^2 + (1-1/n)u+ <= u^2 + u at every step")
    ok = True
    for n in (2, 3, 10, 100, 1000):                                                     # beta = 2, sigma = 1/8, u0 = 1/4, L = 1: denominator >= n T^2/144 for T >= 32
        for T in list(range(32, 80)) + [100, 200, 400, 1000]:
            K = n * T; u = 0.25 + 0.125 * np.arange(K) / n; S = u.sum() / 2; c0p = (0.0625 + (1 - 1 / n) * 0.25) / 2
            den = S - n * ((u[-1] + 1) ** 2 + 2 * c0p); worst = min(worst, den / (n * T * T / 144)); ok &= den >= n * T * T / 144
    line(ok, "gv-relax, constant 72", f"beta=2, sigma=1/8, u0=1/4: S_K - Ln(q_K^2 + 2c0') >= n T^2/(144 L) for T >= 32, n = 2..1000: smallest ratio {worst:.3f}")
    ok = True; worst = np.inf; wk = wr = wv = 0.0
    for n in (2, 3, 10, 100, 1000, 20000):                                              # start u0 <= 1/4: a factor 1 + 1/(2n) per step up to 1/4, then slope 1/8; T' passes counted from K1
        for u0 in (0.25 / n, 0.02, 0.1, 0.2, 0.25):
            if u0 > 0.25: continue
            K1 = 0 if u0 == 0.25 else math.ceil(math.log(0.25 / u0) / math.log(1 + 0.5 / n) - 1e-9); u = u0 * (1 + 0.5 / n) ** K1; c0p = (u0 ** 2 + (1 - 1 / n) * u0) / 2; ok &= 0.25 - 1e-12 <= u <= 0.25 + 0.125 / n + 1e-12
            if u0 == 0.25 / n: wk = max(wk, K1 / ((2 * n + 1) * math.log(n) + 1)); ok &= K1 <= (2 * n + 1) * math.log(n) + 1 and 2 * c0p * n <= 0.25
            for T in (32, 33, 40, 64, 200):                                             # S_K counted on the linear phase only
                Kl = n * T; ul = u + 0.125 * np.arange(Kl) / n; S = ul.sum() / 2; den = S - n * ((ul[-1] + 1) ** 2 + 2 * c0p)
                worst = min(worst, den / (n * T * T / 144)); ok &= den >= n * T * T / 144
        for eps in np.logspace(-9, 0, 19):                                              # Corollary gv-visits, L = R = 1: visits needed by the two bounds against the two closed forms
            for a, b, const, Kf in ((2 * n + 1, math.log(n), 90, 9.5), (16 * n + 1, math.log(4 * n), 408, 20.2)):
                g = 1 + 0.5 / n if const == 90 else 1 + 1 / (16 * n); K1 = math.ceil(b / math.log(g) - 1e-9); T = max(32, math.sqrt(const / (n * eps))); visits = n + K1 + math.ceil(n * T); wv = max(wv, visits / (33 * n + a * b + 2 + Kf * math.sqrt(n / eps)))
            u0 = 0.25 / n; wr = max(wr, 2 * n * (u0 ** 2 + (1 - 1 / n) * u0) / 0.5)
    ok &= wv <= 1 and wr <= 1
    line(ok, "gv-visits", f"u0 = 1/(4n), table filled at x0, n = 2..2e4, eps/(L R^2) = 1e-9..1: visits needed/closed form <= {wv:.3f} (both methods); Psi <= 5/4 R^2 and 3/2 R^2")
    line(ok, "gv-relax, any start <= 1/4", f"starts 1/(4n)..1/4, n = 2..2e4: denominator >= n T'^2/(144 L) for T' >= 32: smallest ratio {worst:.3f};  K1/((2n+1) ln n + 1) <= {wk:.3f} from 1/(4n)")

# ------------------------------------------------------------------ 6. least squares, equal curvature, beta = 1 (Theorem gv-ls)
def unit_rows(rng, n, d, kind):
    if kind == "random": a = rng.normal(size=(n, d))
    elif kind == "flat": a = rng.normal(size=(n, d)) * np.exp(-rng.uniform(0, 5, d))[None, :]
    elif kind == "aligned": a = np.ones((n, 1)) @ rng.normal(size=(1, d)) + 0.05 * rng.normal(size=(n, d))
    elif kind == "chain": a = np.eye(n, n + 1) - np.eye(n, n + 1, 1)
    else: a = np.eye(n)
    return a / np.linalg.norm(a, axis=1)[:, None]
def Vhat(z, Q, p, dl, eta):                                                              # the function Vhat_eta(p, delta) of the proof, G = Q diag(z) Q^T
    th = 1 / (1 + 2 * eta * z); x = Q.T @ p; y = Q.T @ dl
    return float(np.sum(2 * eta ** 2 * th * (x - 2 / 3 * y) ** 2 + (eta ** 3 * (1 - th) + 4 / 3 * eta ** 2 - 8 / 9 * eta ** 2 * th) * y ** 2))
def check_ls_step(rng, trials=2500):
    wid = wn = ws = -np.inf; tight = -np.inf
    for t in range(trials):
        kind = ["random", "flat", "aligned", "chain", "orth"][t % 5]; n = int(rng.integers(2, 9)); a = unit_rows(rng, n, int(rng.integers(1, 7)), kind); d = a.shape[1]
        G = a @ a.T; z, Q = np.linalg.eigh(G); z = np.maximum(z, 0)
        em = float(np.exp(rng.uniform(-5, 6))); eta = em + (1.0 if t % 2 else rng.uniform()) * em / (8 * n * (1 + em))
        e = rng.normal(size=d) * np.exp(rng.uniform(-3, 3)); dl = rng.normal(size=n) * np.exp(rng.uniform(-3, 3))
        if t % 3 == 0: dl = a @ e + rng.normal(size=n) * 0.1
        if t % 7 == 0: e = a.T @ Q[:, 0]; dl = rng.normal() * Q[:, 0]
        v = e - eta / n * a.T @ dl; D = (a @ v - dl) / (1 + eta); V1 = P1 = 0.0; noise = np.zeros(n)
        for r in range(n):
            ep = v - eta * D[r] * a[r]; dp = dl.copy(); dp[r] += D[r]; V1 += Vhat(z, Q, a @ ep, dp, eta) / n; P1 += (ep @ ep + (eta ** 2 + 2 * eta) * dp @ dp) / n
            noise[r] = Vhat(z, Q, -eta * G[:, r], np.eye(n)[r], eta)
        th = 1 / (1 + 2 * eta * z); X, Y = Q.T @ D, Q.T @ dl
        gain = eta ** 2 * np.sum(2 * (1 + eta) * (1 + th / 3) * X ** 2 + (1 - th) * (2 / 3 + eta * z / n) * Y ** 2) - np.sum(D ** 2 * noise)
        V0 = Vhat(z, Q, a @ e, dl, eta); wid = max(wid, abs(n * (V0 - V1) - gain) / (n * (V0 + V1) + abs(gain))); wn = max(wn, noise.max() / (2 * eta ** 3 + 5 / 3 * eta ** 2))
        U0 = 0.5 * (e @ e + (em ** 2 + 2 * em) * dl @ dl) + Vhat(z, Q, a @ e, dl, em); U1 = 0.5 * P1 + V1; w = eta ** 2 / n * np.sum(D ** 2)
        ws = max(ws, (U1 - U0 + w / 3) / U0); tight = max(tight, (U1 - U0) / w)
    line(wid < 1e-9 and wn <= 1 + 1e-12, "gv-ls, step 1 (frozen step)", f"{trials} states: identity n(V - E V+) exact to {wid:.0e}; Vhat of one move / (2 eta^3 + 5/3 eta^2) <= {wn:.3f}")
    line(ws < 1e-10 and tight <= -1 / 3, "gv-ls, one step of U", f"same states, step grown by up to the limit (S): largest (E U+ - U)/(eta^2 |Delta|^2/n) = {tight:.3f} (proved: <= -1/3)")
def check_ls_run(rng):
    wW = wU = wE = 0.0; top = 0.0
    for trial in range(24):
        n, d = int(rng.integers(2, 8)), int(rng.integers(1, 6)); P = LS(rng, n, d, cond=None if trial % 3 == 0 else 4.0, equal=True); T = 64; K = n * T
        e0 = rng.normal(size=d); d0 = [np.zeros(n), P.a @ e0 - 0.0, rng.normal(size=n) * 0.5][trial % 3]; z0 = np.concatenate([e0, d0, np.zeros(d)]); z, Q = np.linalg.eigh(P.a @ P.a.T); z = np.maximum(z, 0)
        for mode in ("S", "lin"):
            u = [1.0 if mode == "lin" else float(np.exp(rng.uniform(-3, 1)))]
            for _ in range(K - 1): u.append(u[-1] + (1 / (16 * n) if mode == "lin" else u[-1] / (8 * n * (1 + u[-1]))))
            u = np.array(u); out = P.run(z0, u, 1.0, set(n * t for t in (1, 2, 4, 8, 16, 32, 48, 64))); R, D0, u0 = e0 @ e0, d0 @ d0, u[0]
            U0 = 0.5 * (R + (u0 ** 2 + 2 * (1 - 1 / n) * u0) * D0) + Vhat(z, Q, P.a @ e0, d0, u0); wU = max(wU, U0 / ((0.5 + 2 * u0) * R + (u0 + 3 * u0 ** 2 + u0 ** 3) * D0)); c0 = u0 ** 2 + (1 - 1 / n) * u0; Psi = R + 2 * c0 * D0
            for Kk, (EG, BG, W, S) in out.items():
                wW = max(wW, W / (3 * U0)); top = max(top, EG * n * (Kk / n) ** 2 / Psi)
                for f in (0.3, 0.5, 0.7):
                    den = 2 * (S * (1 - f) - 2 * n * c0); q = u[Kk - 1] + 1
                    if den > 0: wE = max(wE, EG * den / (Psi + 3 * q * q * n / (f * S) * U0))
                if mode == "lin" and Kk >= 32 * n: wE = max(wE, EG * n * (Kk / n) ** 2 / (272 * Psi))
                if mode == "S" and u0 <= 1 and u[0] >= 1 and Kk >= 32 * n: wE = max(wE, EG * n * (Kk / n) ** 2 / (572 * Psi))
    line(wW <= 1 and wU <= 1, "gv-ls, moves", f"24 problems, 2 schedules, exact second moments, T <= 64: W_K/(3 U_0) <= {wW:.3f};  U_0/(its simple bound) <= {wU:.3f}")
    line(wE <= 1, "gv-ls, value", f"same runs: E[F(vbar)-F*]/bound <= {wE:.3f};  largest n T^2 E[F-F*]/(L Psi) seen {top:.2f} (proved: 272 for T >= 32 with the steps (1 + k/(16n))/L)")
    ok = True; lim = {}; big = 0.0
    for n in (2, 3, 10, 100, 10 ** 4):
        for s in (1 / 16, 1 / 20, 1 / 32, 1 / 100, 1 / 1000):
            for u0 in (0.25 / n, 0.01, 0.1, 0.5, 1.0):                                  # u+ = u + s min(u,1)/n: a factor 1 + s/n per step up to 1, then slope s; T' passes counted from K1; alpha = s T'^2/(4 L^2)
                K1 = 0 if u0 == 1 else math.ceil(math.log(1 / u0) / math.log(1 + s / n) - 1e-9); u = u0 * (1 + s / n) ** K1; c2 = 2 * (u0 ** 2 + (1 - 1 / n) * u0); rU = max(0.5 + 2 * u0, (u0 + 3 * u0 ** 2 + u0 ** 3) / c2); ok &= rU <= 2.5 and 1 - 1e-9 <= u <= 1 + s / n + 1e-9
                ok &= all(s * min(x, 1) <= x / (8 * (1 + x)) + 1e-15 for x in np.logspace(-6, 6, 200))
                for T in [2 / s * f for f in (1, 1.01, 1.1, 1.5, 2, 4, 32, 1e4)]:
                    K = math.ceil(n * T - 1e-9); T = K / n; S = K * u + s * K * (K - 1) / (2 * n); q = 1 + u + s * (K - 1) / n; al = s * T * T / 4; C = n * T * T * (1 + 3 * rU * q * q / al) / (2 * (S - n * (al + c2))); ok &= 0 < C <= 240 + 2 / s; lim[s] = max(lim.get(s, 0), C)
        for u0 in (1.0,):                                                               # the largest steps allowed by (S), from 1: they grow by at least 1/16 and at most 1/8 per pass
            u = [u0]
            for _ in range((200 if n <= 100 else 0) * n): u.append(u[-1] + u[-1] / (8 * n * (1 + u[-1])))
            u = np.array(u); S = np.cumsum(u); c2 = 2 * (2 - 1 / n)
            for T in ([32, 33, 40, 64, 100, 200] if len(u) > 1 else []):
                K = n * T; ok &= u[K - 1] >= 1 + (K - 1) / (16 * n) - 1e-9 and u[K - 1] <= 1 + (K - 1) / (8 * n) + 1e-9; al = T * T / 64; C = n * T * T * (1 + 7.5 * (1 + u[K - 1]) ** 2 / al) / (2 * (S[K - 1] - n * (al + c2))); ok &= 0 < C <= 572; big = max(big, C)
    line(ok, "gv-ls, constants 240 + 2/s, 572", "n = 2..1e4, starts 1/(4n)..1, T' >= 2/s: the bound of the theorem, times nT'^2/(L Psi), at most " + ", ".join(f"{v:.0f} (stated {240 + 2 / s:.0f}, s = 1/{1 / s:.0f})" for s, v in lim.items()) + f"; largest steps of (S) from 1, T' = 32..200: {big:.0f} (stated 572)")

# ------------------------------------------------------------------ 7. half slope (Proposition gv-half): exact formula, limit of many rows
def check_half(rng):
    bad = 0.0
    for _ in range(40):
        n, d = int(rng.integers(2, 9)), int(rng.integers(1, 7)); a = unit_rows(rng, n, d, "random"); e = rng.normal(size=d); dl = rng.normal(size=n); d0 = dl.copy(); u = float(np.exp(rng.uniform(-2, 2))); u0 = u; S = 0.0; s = np.zeros(d); M = np.zeros(n)
        for k in range(60):
            v = e - u / n * a.T @ dl; D = (a @ v - dl) / (1 + u); c = u * u + u; j = int(rng.integers(n)); s += u * v; S += u; M -= c / n * D; M[j] += c * D[j]; e = v - u * D[j] * a[j]; dl[j] += D[j]; cl = c; u = largest(u, n)
        lhs = a @ s / n; bad = max(bad, np.abs(lhs - cl * dl + (u0 * u0 + (1 - 1 / n) * u0) * d0 + M).max() / (np.abs(lhs).max() + np.abs(M).max()))
    line(bad < 1e-11, "gv-half (a), exact formula", f"40 random runs of 60 steps: largest relative error {bad:.0e}")
    def gen(V, x, g, eta):                                                               # generator: x' = -eta g, eta' = eta/(1+2eta), visits at rate 1
        s = eta / (1 + 2 * eta); D = (x - g) / (1 + eta); h = 1e-5
        return (V(x - h * eta * g, g, eta + h * s) - V(x + h * eta * g, g, eta - h * s)) / (2 * h) + V(x - eta * D, g + D, eta) - V(x, g, eta)
    V3 = lambda x, g, e: e * x * x - 2 / 3 * e * x * g + (e ** 3 + 5 / 3 * e * e) * g * g; Qf = lambda x, g, e: x * g + (e - 1) / 2 * g * g; w = 0.0
    for _ in range(1000):
        x, g = rng.normal(size=2) * np.exp(rng.uniform(-1, 1, 2)); e = float(np.exp(rng.uniform(-1, 3))); D = (x - g) / (1 + e); s = e / (1 + 2 * e)
        a3 = s / 3 * ((e * e + e + 1) * D * D + 2 * D * g + (e * e + 6 * e + 1) * g * g); w = max(w, abs(gen(V3, x, g, e) - a3) / (1 + abs(a3) + abs(V3(x, g, e))), abs(gen(Qf, x, g, e) - ((1 + e) / 2 * D * D - (e - s / 2) * g * g)) / (1 + e * (x * x + g * g)))
    line(w < 1e-8, "gv-half (b), generators", f"1000 states: the formulas for the generators of V and Q hold to {w:.0e}")
    M = np.zeros((3, 3)); M[0, 0] = 1.0; y = (M, 0.5, 0.0, 0.0); h = 0.025; r = []; ok = True
    def f(M, eta, S, J):
        q = 1 / (1 + eta); A = np.array([[0, -eta, 0], [0, 0, 0], [eta, 0, 0.0]]); B = np.array([[1 - eta * q, eta * q, 0], [q, 1 - q, 0], [0, 0, 1.0]])
        return A @ M + M @ A.T + B @ M @ B.T - M, eta / (1 + 2 * eta), eta, eta ** 2 * (1 + eta) ** 2 * q * q * (M[0, 0] - 2 * M[0, 1] + M[1, 1])
    for k in range(int(128 / h)):
        k1 = f(*y); k2 = f(*[a + h / 2 * b for a, b in zip(y, k1)]); k3 = f(*[a + h / 2 * b for a, b in zip(y, k2)]); k4 = f(*[a + h * b for a, b in zip(y, k3)]); y = tuple(a + h / 6 * (b + 2 * c + 2 * d + e) for a, b, c, d, e in zip(y, k1, k2, k3, k4)); T = (k + 1) * h
        if T in (8.0, 16.0, 32.0, 64.0, 128.0):
            M, eta, S, J = y; EV = eta * M[0, 0] - 2 / 3 * eta * M[0, 1] + (eta ** 3 + 5 / 3 * eta ** 2) * M[1, 1]; low = 0.5 * ((eta + 5 / 3) ** 2.5 / (1 + eta) ** 1.5 / ((13 / 6) ** 2.5 / 1.5 ** 1.5)) ** (1 / 3)
            EN = M[2, 2] - 2 * eta * (1 + eta) * M[1, 2] + (eta * (1 + eta)) ** 2 * M[1, 1]; ok &= EV >= low and abs(EN / J - 1) < 1e-6; r.append((T * T * M[2, 2] / (2 * S * S), EV / low, M[2, 2] * (S - 0.75) / S ** 2))
    line(ok and all(r[i + 1][0] > r[i][0] for i in range(4)), "gv-half (b), limit n -> inf", "n T^2 E[F(vbar)-F*]/(L|x0|^2) = " + ", ".join(f"{x[0]:.2f}" for x in r) + f" at T = 8..128 (exponent {math.log(r[4][0] / r[2][0]) / math.log(4):.2f}); ratio to the bound of the mean point " + ", ".join(f"{x[2]:.2f}" for x in r) + f"; E V/(proved lower bound) >= {min(x[1] for x in r):.2f}")

# ------------------------------------------------------------------ 8. ridge: last point (Corollary gv-ridge)
def check_ridge(rng):
    w = 0.0
    for trial in range(20):
        n, d = int(rng.integers(2, 8)), int(rng.integers(1, 6)); P = LS(rng, n, d, cond=3.0); lam = float(np.exp(rng.uniform(-7, 0))) / n; eta = 1 / (n * lam * (1 + math.sqrt(1 + 1 / (n * lam)))); e0, d0 = rng.normal(size=d), rng.normal(size=n)
        M = np.outer(np.concatenate([e0, d0, np.zeros(d)]), np.concatenate([e0, d0, np.zeros(d)])); B0, C, Dl = P.maps(eta, 1.0, lam); B0[d + n:] = 0; C[:, d + n:] = 0
        Phi0 = e0 @ e0 + np.sum((eta ** 2 + (1 - 1 / n) * 2 * eta / P.h) * d0 ** 2) / (1 - eta * lam) ** 2
        for k in range(20 * n):
            X = B0 @ M @ Dl.T; q = np.einsum("ij,jk,ik->i", Dl, M, Dl); M = B0 @ M @ B0.T + (C.T @ X.T + X @ C + (C.T * q) @ C) / n
            if (k + 1) % n == 0: w = max(w, 0.5 * np.sum((P.H + lam * np.eye(d)) * M[:d, :d]) / (0.5 * (P.h.mean() + lam) * Phi0 * (1 - 1 / (n + math.sqrt(n * n + n / lam))) ** (2 * (k + 1))))
    line(w <= 1, "gv-ridge, last point", f"20 problems, ridge 1e-3/n..1/n, 20 passes, exact second moments: E[F(x_K)-F*]/bound <= {w:.3f}")

# ------------------------------------------------------------------ 9. numerical: the border of the slope on least squares (many rows, flat mode zeta0 + orthogonal rows)
def border(slopes=(0.5, 0.4, 1 / 3, 0.25, 0.125), z0=0.1, Tmax=256, h=0.05, u0=0.5):
    s = np.array(slopes); m = len(s); rz = math.sqrt(z0); y = np.zeros((m, 2)); y[:, 0] = 1.0; M = np.zeros((m, 2, 2)); W = np.zeros(m); out = {}
    def f(T, y, M):
        eta = u0 + s * T; g = 1 / (1 + eta); D = (rz * y[:, 0] - y[:, 1]) * g; dy = np.stack([-eta * rz * (y[:, 1] + D), D], 1); A = np.zeros((m, 2, 2)); A[:, 0, 0] = -eta * g; A[:, 0, 1] = -eta * (1 - g); A[:, 1, 0] = g; A[:, 1, 1] = -g
        N = g * g * (M[:, 0, 0] - 2 * M[:, 0, 1] + M[:, 1, 1]) + D * D; dM = A @ M; dM = dM + np.swapaxes(dM, 1, 2); dM[:, 0, 0] += N * eta ** 2; dM[:, 0, 1] -= N * eta; dM[:, 1, 0] -= N * eta; dM[:, 1, 1] += N; return dy, dM, eta ** 2 * N
    for k in range(int(round(Tmax / h))):
        T = k * h; a1, b1, w1 = f(T, y, M); a2, b2, w2 = f(T + h / 2, y + h / 2 * a1, M + h / 2 * b1); a3, b3, w3 = f(T + h / 2, y + h / 2 * a2, M + h / 2 * b2); a4, b4, w4 = f(T + h, y + h * a3, M + h * b3)
        y = y + h / 6 * (a1 + 2 * a2 + 2 * a3 + a4); M = M + h / 6 * (b1 + 2 * b2 + 2 * b3 + b4); W = W + h / 6 * (w1 + 2 * w2 + 2 * w3 + w4)
        if (k + 1) * h in (64.0, 128.0, 256.0): out[(k + 1) * h] = W.copy()
    print("NUM  border of the slope            W_K/|x0-x*|^2 at T = 64, 128, 256: " + ";  ".join(f"slope {s[i]:.3f}: " + ", ".join(f"{out[t][i]:.2f}" for t in (64.0, 128.0, 256.0)) for i in range(m)), flush=True)

# ------------------------------------------------------------------ 10. the row method itself, all rows (Proposition gv-all); friction of the slow modes (numerical)
def check_all(rng):
    wW = wE = w = hz = 0.0
    for trial in range(12):
        n, d = int(rng.integers(2, 8)), int(rng.integers(1, 6)); P = LS(rng, n, d, cond=None if trial % 3 == 0 else 4.0); T = 45; K = n * T; z0 = np.concatenate([rng.normal(size=d), rng.normal(size=n) * (trial % 2), np.zeros(d)]); R, D0 = z0[:d] @ z0[:d], z0[d:d + n] @ z0[d:d + n]
        for s in (0.0, 0.03, 0.25):
            u = 1 + s * np.arange(K) / n; Phi0 = R + (1 + 2 * (1 - 1 / n)) * D0; Psi = R + 2 * (2 - 1 / n) * D0
            for Kk, (EG, BG, W, S) in P.run(z0, u, 1.0, set(n * t for t in (1, 4, 18, 30, 45))).items():
                t = Kk / n; Pp = 1 + s * t / 2; wW = max(wW, W / ((2 + 4 / n + 4 * u[Kk - 1]) * Phi0), W / (8 * Pp * Psi))
                if t >= 18: wE = max(wE, EG / (Psi / n * (1 / (t * Pp) + 128 * Pp / t ** 2)))
    for n in (2, 3, 10, 1000):
        for T in (18, 25, 50, 128, 200, 1000, 10 ** 5):
            for s in (0, 1e-3, 0.01, 0.1, 0.25) + ((2 / T * (math.sqrt(T / 128) - 1),) if T >= 128 else ()):
                S = n * (T + s * T * T / 2 - s * T / (2 * n)); al = S / (4 * n); Pp = 1 + s * T / 2; ex = (1 + (2 + s * T) ** 2 / al * 8 * Pp) / (2 * (S - n * (al + 4))); w = max(w, ex / (1 / n * (1 / (T * Pp) + 128 * Pp / T ** 2)))
            if T >= 128: hz = max(hz, ex * n * T ** 1.5)
    line(wW <= 1 and wE <= 1 and w <= 1 and hz <= 23, "gv-all", f"12 problems, 3 slopes, exact second moments: W_K/bound <= {wW:.3f}, value/bound <= {wE:.3f}; exact bound/stated bound (constants 1 and 128) <= {w:.3f}; slope chosen for the horizon: n T^1.5 x bound <= {hz:.1f} (stated 23)")
def friction(z=1e-4, h=0.05, u0=0.5):
    s = np.array([0.5, 0.25, 0.125]); rz = math.sqrt(z); e = np.ones(3); dl = np.zeros(3); E = {}
    def f(T, e, dl): eta = u0 + s * T; D = (rz * e - dl) / (1 + eta); return -eta * rz * (dl + D), D
    for k in range(int(3200 / h)):
        T = k * h; a = f(T, e, dl); b = f(T + h / 2, e + h / 2 * a[0], dl + h / 2 * a[1]); c = f(T + h / 2, e + h / 2 * b[0], dl + h / 2 * b[1]); d = f(T + h, e + h * c[0], dl + h * c[1])
        e = e + h / 6 * (a[0] + 2 * b[0] + 2 * c[0] + d[0]); dl = dl + h / 6 * (a[1] + 2 * b[1] + 2 * c[1] + d[1])
        if k + 1 in (int(800 / h), int(3200 / h)): E[k + 1] = e * e + (u0 + s * (k + 1) * h) ** 2 * dl * dl
    t1, t2 = sorted(E); r = -(np.log(E[t2] / E[t1]) + z * (t2 - t1) * h) / math.log(t2 / t1)
    print("NUM  friction of the slow modes     measured r = " + ", ".join(f"{x:.2f}" for x in r) + " at slopes 1/2, 1/4, 1/8; predicted 1/s - 1 = 1, 3, 7", flush=True)

# ------------------------------------------------------------------ 11. the quadratic form of the proof of Theorem gv-ls, for a slope sigma: n (U - E U+) >= Q(Delta, delta) in every eigen-coordinate
def form(sigma, margin):
    worst = np.inf; at = None
    for n in (2, 3, 10, 100, 10 ** 4, 10 ** 6):
        em = np.logspace(-4, 5, 181)[:, None]; z = np.logspace(-9, math.log10(n), 241)[None, :]; tau = sigma * em / (1 + em); e = em + tau / n; th, tm = 1 / (1 + 2 * e * z), 1 / (1 + 2 * em * z); h = e * z / n; X = e * th * tm + em * tm
        nu = 2 * e ** 3 + 5 / 3 * e ** 2 - e ** 2 / (3 * (1 + 2 * e)); dd = (2 * e ** 2 * (1 + e) * (1 + th / 3) - nu - 2 * tau * X * (1 + e) ** 2) / e ** 2 - margin; cd = -2 * tau * X * (1 + e) * (1 / 3 + h) / e ** 1.5
        cc = (e ** 2 * (1 - th) * (2 / 3 + h) + e - tau * (e + em + 2) / 2 - 2 * tau * X * (1 / 3 + h) ** 2 - 2 * z * tau * (e ** 2 * X + em ** 2 * tm * (e + em)) - 4 / 3 * tau * (e + em) + 8 / 9 * tau * X) / e
        low = (dd + cc) / 2 - np.sqrt((dd - cc) ** 2 / 4 + cd ** 2); i = np.unravel_index(np.argmin(low), low.shape)
        if low[i] < worst: worst, at = low[i], (n, em[i[0], 0], z[0, i[1]])
    return worst, at
def check_form():
    a, _ = form(1 / 8, 1 / 3); b, _ = form(1 / 7, 0.0); c, at = form(1 / 6, 0.0)
    line(a >= 0 and c < 0, "gv-ls, form of the proof", f"grid over n = 2..1e6, step 1e-4..1e5, all eigenvalues: smallest eigenvalue at slope 1/8, after removing eta^2|Delta|^2/3: {a:.3f} (>= 0); at slope 1/7, nothing removed: {b:.3f}; at slope 1/6: {c:.3f} (negative, at n = {at[0]}, step {at[1]:.2g}, eigenvalue {at[2]:.2g})")

# ================================================================== Part II.  The referee's code (written from the statements only; the worst starts are exact: largest generalized eigenvalues)
class QuadGen:                                                       # f_i = 1/2 x'H_i x - b_i'x, 0 <= H_i <= L_i I, any rank, minimizer of F may be non unique
    def __init__(s, rng, n, d, L=1.0, singular=False):
        s.n, s.d = n, d; s.H = []; s.b = []
        for i in range(n):
            Q, _ = np.linalg.qr(rng.normal(size=(d, d))); ev = rng.uniform(0, 1, d) * (rng.uniform(size=d) < 0.7); ev[0] = 1.0 if rng.uniform() < 0.7 else ev[0]
            if singular: ev[-1] = 0 if d > 1 else ev[-1]
            s.H.append(L * Q @ np.diag(ev) @ Q.T)
        s.H = np.array(s.H); s.L = L; xs = rng.normal(size=d); g = rng.normal(size=(n, d))
        # gradients at xs with zero mean, in the range of H_i is not needed (b_i free): grad f_i(xs) = g_i - mean
        g = g - g.mean(0); s.xs = xs; s.b = np.einsum("ijk,k->ij", s.H, xs) - g; s.gs = g
    def val(s, i, x): return 0.5 * x @ s.H[i] @ x - s.b[i] @ x
    def grad(s, i, x): return s.H[i] @ x - s.b[i]
    def prox(s, i, z, gam): return np.linalg.solve(np.eye(s.d) + gam * s.H[i], z + gam * s.b[i])
class Huber:                                                         # f_i(x) = L * huber_{dl_i}(a_i.x - b_i): curvature jumps between 0 and L (extreme smooth convex rows)
    def __init__(s, rng, n, d, L=1.0):                               # the minimizer xs is chosen first: residuals in the kernel of A', some rows saturated, some exactly at the kink
        s.n, s.d, s.L = n, d, L; s.a = rng.normal(size=(n, d)); s.a /= np.linalg.norm(s.a, axis=1)[:, None]; s.xs = rng.normal(size=d)
        U, sv, Vt = np.linalg.svd(s.a.T); ker = Vt[(sv > 1e-12).sum():]; r = ker.T @ rng.normal(size=len(ker)) if len(ker) else np.zeros(n)
        kind = rng.integers(0, 3, n); s.dl = np.where((kind == 0) | (np.abs(r) < 1e-9), np.abs(r) + rng.uniform(0.02, 1, n), np.abs(r)); extra = np.where(kind == 2, rng.uniform(0, 1, n), 0) * (s.dl <= np.abs(r) + 1e-15)
        s.b = s.a @ s.xs - (r + np.sign(r) * extra); s.gs = np.array([s.grad(i, s.xs) for i in range(n)]); assert np.abs(s.gs.mean(0)).max() < 1e-10
    def r(s, i, t): return np.clip(t - s.b[i], -s.dl[i], s.dl[i])
    def val(s, i, x):
        t = s.a[i] @ x - s.b[i]; dl = s.dl[i]; return s.L * (0.5 * t * t if abs(t) <= dl else dl * abs(t) - 0.5 * dl * dl)
    def grad(s, i, x): return s.L * s.r(i, s.a[i] @ x) * s.a[i]
    def prox(s, i, z, gam):
        t = s.a[i] @ z - s.b[i]; q = gam * s.L; r = t / (1 + q); r = np.clip(r, -s.dl[i], s.dl[i]); return z - q * r * s.a[i]
def Fv(P, x): return np.mean([P.val(i, x) for i in range(P.n)])

def biggest(u, n):                                                   # equality in (G'):  (u+ - u)(u+ + u + 1) = u+/n
    c = 1 - 1 / n; return (-c + math.sqrt(c * c + 4 * (u * u + u))) / 2

# ---------------------------------------------------------------- 1. (c) pathwise, all sequences, non-quadratic and full-rank rows
def enum(P, etas, beta, x0, g0, alphas):
    n, L, K = P.n, P.L, len(etas); Fs = Fv(P, P.xs); S = etas.sum(); c = beta * etas ** 2 + etas / L; c0 = beta * etas[0] ** 2 + (1 - 1 / n) * etas[0] / L
    q = (beta * etas + 1 / L).max(); worst_path = -np.inf; EG = W = EM = 0.0; Nmean = 0.0; wa = -np.inf
    R0 = np.sum((x0 - P.xs) ** 2); D0 = np.sum((g0 - P.gs) ** 2)
    st = [(0, x0, g0, np.zeros(P.d), np.zeros((n, P.d)), 0.0, 0.0, 0.0)]; EV = 0.0
    while st:
        k, x, g, sv, M, wp, N, vv = st.pop()
        if k == K:
            vb = sv / S; G = Fv(P, vb) - Fs; y = np.array([P.grad(i, vb) for i in range(n)])
            lhs = 2 * S * G + (beta - 1) * wp; rhs = R0 + c0 * np.sum((y - g0) ** 2) - 2 * np.sum((y - P.gs) * M) + N
            worst_path = max(worst_path, (lhs - rhs) / (abs(lhs) + abs(rhs))); p = n ** (-K); EG += p * G; EV += p * vv; W += p * wp; EM += p * np.sum(M ** 2); Nmean += p * N; continue
        e = etas[k]; v = x - e * g.mean(0); wh = np.array([P.prox(i, v + beta * e * g[i], beta * e) for i in range(n)]); gh = np.array([P.grad(i, wh[i]) for i in range(n)]); D = gh - g
        d = g - P.gs; ex = np.array([np.sum((v - e * D[j] - P.xs) ** 2) for j in range(n)]); loc = np.sum(D ** 2, 1) + 2 * np.sum(D * d, 1); w1 = wp + e * e / n * np.sum(D ** 2); vn = vv + e * (Fv(P, v) - Fs)
        for j in range(n):
            chi = -np.ones(n) / n; chi[j] += 1; g1 = g.copy(); g1[j] = gh[j]
            st.append((k + 1, v - e * D[j], g1, sv + e * v, M + c[k] * chi[:, None] * D, w1, N + ex[j] - ex.mean() + c[k] * chi @ loc, vn))
    Psi = R0 + 2 * c0 * D0; out = -np.inf
    for al in list(alphas) + ([q * q / (beta - 1)] if beta > 1 else []):
        l, r = 2 * (S - L * n * (al + 2 * c0)) * EG, Psi + (q * q / al - (beta - 1)) * W; out = max(out, (l - r) / (abs(l) + abs(r)))
    b = ((beta - 1) * W - (R0 + c0 * D0)) / (R0 + c0 * D0)
    return worst_path, out, b, abs(Nmean) / Psi, EM / (q * q * W) if W > 0 else 0, 2 * max(EV, S * EG) / (R0 + (1 + beta * beta * etas[-1] * L) * W)
def t_enum(rng):
    wp = wa = wb = nm = -np.inf; em = 0; cnt = 0; el = 0.0
    for n, d, K in [(2, 1, 9), (2, 2, 9), (2, 3, 8), (3, 2, 6), (3, 3, 6), (4, 3, 5), (5, 3, 4), (6, 2, 4)]:
        for kind in ("quad", "sing", "hub"):
            for beta in (1.0, 1.05, 2.0, 6.0):
                P = Huber(rng, n, d, 1.7) if kind == "hub" else QuadGen(rng, n, d, 1.7, kind == "sing")
                u = [float(np.exp(rng.uniform(-3, 3)))]
                for _ in range(K - 1): u.append(biggest(u[-1], n))
                sc = float(np.exp(rng.uniform(-2, 2))); x0 = P.xs + rng.normal(size=d) * sc; g0 = P.gs + rng.normal(size=(n, d)) * float(np.exp(rng.uniform(-3, 2)))
                r = enum(P, np.array(u) / (beta * P.L), beta, x0, g0, np.exp(rng.uniform(-3, 4, 5)) / P.L ** 2); wp, wa, wb, nm, em = max(wp, r[0]), max(wa, r[1]), max(wb, r[2]), max(nm, r[3]), max(em, r[4]); el = max(el, r[5]); cnt += 1
    line(wp < 1e-10 and wa < 1e-10 and wb < 1e-10 and nm < 1e-10 and em <= 1 + 1e-12 and el <= 1, "gv-gap (b), (c), (d), all draws", f"{cnt} problems (full rank, singular, Huber rows): pathwise (lhs-rhs)/scale <= {wp:.1e}; (c) in mean, 5-6 alphas <= {wa:.1e}; (b) <= {wb:.2f}; |E sum N|/Psi {nm:.0e}; E|M|^2/(q^2 W) <= {em:.3f}; (d) left/right <= {el:.3f}")

# ---------------------------------------------------------------- 2. least-squares rows: exact worst case over all starts
def ops(a, h, eta, beta):                                            # state (e, delta, s); returns B0, C, D: B_j = B0 + C_j D_j'
    n, d = a.shape; m = 2 * d + n; V = np.zeros((d, m)); V[:, :d] = np.eye(d); V[:, d:d + n] = -eta / n * a.T
    r = beta * eta; Dl = (h[:, None] * (a @ V)); Dl[:, d:d + n] -= np.eye(n); Dl /= (1 + r * h)[:, None]
    B = np.eye(m); B[:d] = V; B[d + n:, :] = 0; B[d + n:, d + n:] = np.eye(d); B[d + n:] += eta * V
    C = np.zeros((n, m)); C[:, :d] = -eta * a; C[:, d:d + n] = np.eye(n); return B, C, Dl
def back(P, B, C, D):                                                # (1/n) sum_j B_j' P B_j
    n = C.shape[0]; X = B.T @ P @ C.T; q = np.einsum("ij,jk,ik->i", C, P, C); return B.T @ P @ B + (X @ D + D.T @ X.T + (D.T * q) @ D) / n
def worst_start(a, h, u, beta, L=1.0, what="value"):
    """largest over all starts of E[F(vbar)-F*]/Psi and of W_K/Psi (quadratic forms), and the matrices themselves."""
    n, d = a.shape; m = 2 * d + n; et = u / (beta * L); S = et.sum(); H = (a * h[:, None]).T @ a / n; c0 = beta * et[0] ** 2 + (1 - 1 / n) * et[0] / L
    Pv = np.zeros((m, m)); Pv[d + n:, d + n:] = H / (2 * S * S); Pw = np.zeros((m, m)); cache = {}
    for e in et[::-1]:
        B, C, D = ops(a, h, e, beta); Pv = back(Pv, B, C, D); Pw = back(Pw, B, C, D) + e * e / n * D.T @ D
    N = np.diag(np.concatenate([np.ones(d), 2 * c0 * np.ones(n)])); k = d + n
    return eigh(Pv[:k, :k], N, eigvals_only=True)[-1], eigh(Pw[:k, :k], N, eigvals_only=True)[-1], Pv[:k, :k], Pw[:k, :k], S, c0, et
def rowsets(rng, n):
    out = {}; d = int(rng.integers(1, min(n, 4) + 1)); a = rng.normal(size=(n, d)); out["random"] = a
    out["flat"] = rng.normal(size=(n, max(d, 2))) * np.exp(-np.linspace(0, rng.uniform(1, 6), max(d, 2)))[None, :]
    out["chain"] = np.eye(n, n + 1) - np.eye(n, n + 1, 1); out["orth"] = np.eye(n); out["same"] = np.ones((n, 1)); b = np.ones((n, 2)); b[:, 1] = 0.02 * rng.normal(size=n); out["aligned"] = b
    return {k: v / np.linalg.norm(v, axis=1)[:, None] for k, v in out.items()}
def rsched(u0, K, n, f):
    u = [u0]
    for _ in range(K - 1): u.append(u[-1] + f(u[-1]) / n)
    return np.array(u)
def t_relax(rng):
    top = 0; tw = 0; t72 = 0; where = None
    for n in (2, 3, 5, 8):
        for name, a in rowsets(rng, n).items():
            h = np.ones(n) if rng.uniform() < 0.5 else rng.uniform(0.02, 1, n); h[0] = 1.0
            for beta, u0, f in [(2.0, 0.25, lambda u: min(u / 2, 1 / 8)), (2.0, 0.01, lambda u: min(u / 2, 1 / 8)), (1.2, 0.5, lambda u: 0.04), (4.0, 1.0, lambda u: 0.3)]:
                for T in (8, 33, 64):
                    u = rsched(u0, n * T, n, f); assert np.all((u[1:] - u[:-1]) * (u[1:] + u[:-1] + 1) <= u[1:] / n + 1e-14)
                    v, w, _, _, S, c0, et = worst_start(a, h, u, beta); q = (beta * et + 1).max(); den = 2 * (S - n * (q * q / (beta - 1) + 2 * c0)); tw = max(tw, (beta - 1) * w)
                    if den > 0: top = max(top, v * den)
                    if beta == 2.0:
                        K1 = int(np.argmax(u >= 0.25 - 1e-15)) if u.max() >= 0.25 - 1e-15 else None
                        if K1 is not None and (n * T - K1) / n >= 32 and v * n * ((n * T - K1) / n) ** 2 > t72: t72 = v * n * ((n * T - K1) / n) ** 2; where = (n, name, u0, T)
    line(top <= 1 and tw <= 1 and t72 <= 72, "gv-relax, worst start", f"value/bound <= {top:.3f}; (beta-1)W/Psi <= {tw:.3f}; n T'^2 E/(L Psi) <= {t72:.2f} (stated 72) at {where}")
def t_ls(rng):
    top = 0; tW = 0; tv = 0; wh = None; t40 = tmx = 0.0
    for n in (2, 3, 5, 8):
        for name, a in rowsets(rng, n).items():
            h = np.ones(n); d = a.shape[1]
            for u0, f, lab in [(1.0, lambda u: min(u, 1) / 40, "s40"), (1.0, lambda u: u / (8 * (1 + u)), "max"), (1.0, lambda u: min(u, 1) / 16, "lin"), (0.25 / n, lambda u: min(u, 1) / 16, "lin"), (0.3, lambda u: u / (8 * (1 + u)), "S"), (6.0, lambda u: u / (8 * (1 + u)), "S"), (1.0, lambda u: 0.0, "const")]:
                for T in (5, 40, 90):
                    u = rsched(u0, n * T, n, f); v, w, Pv, Pw, S, c0, et = worst_start(a, h, u, 1.0); U = np.diag(np.concatenate([(0.5 + 2 * u0) * np.ones(d), (u0 + 3 * u0 ** 2 + u0 ** 3) * np.ones(n)]))
                    wu = eigh(Pw, U, eigvals_only=True)[-1]; tW = max(tW, wu / 3); q = 1 + u[-1]; Nn = np.diag(np.concatenate([np.ones(d), 2 * c0 * np.ones(n)]))
                    for al in np.array([0.1, 0.3, 0.6]) * S / n:
                        den = 2 * (S - n * (al + 2 * c0)); top = max(top, eigh(den * Pv, Nn + 3 * q * q / al * U, eigvals_only=True)[-1])
                    if lab == "s40" and T >= 80: t40 = max(t40, v * n * T * T)
                    if lab == "max" and T >= 32: tmx = max(tmx, v * n * T * T)
                    if lab == "lin" and u.max() >= 1:
                        K1 = int(np.argmax(u >= 1 - 1e-15)); Tp = (n * T - K1) / n
                        if Tp >= 32 and v * n * Tp ** 2 > tv: tv = v * n * Tp ** 2; wh = (n, name, u0, T)
    line(top <= 1 and tW <= 1 and tv <= 272 and t40 <= 320 and tmx <= 572, "gv-ls, worst start", f"W_K/(3U_0) <= {tW:.3f}; value/bound <= {top:.3f}; n T'^2 E/(L Psi) <= {tv:.2f} (stated 272) at {wh}; slope 1/40: {t40:.2f} (320); largest steps of (S): {tmx:.2f} (572)")
def t_ls_step(rng, m=1500):
    """E U_{k+1} - U_k + eta^2/(3n) sum Delta^2 as a quadratic form of the state: its largest eigenvalue must be <= 0, step change at the limit (S)."""
    worst = -np.inf; frac = np.inf; at = None; sl = {}
    for t in range(m):
        n = int(rng.integers(2, 9)); rs = rowsets(rng, n); name = list(rs)[t % len(rs)]; a = rs[name]; d = a.shape[1]; G = a @ a.T
        em = float(np.exp(rng.uniform(-7, 8))); eta = em + em / (8 * n * (1 + em)) * (1.0 if t % 3 else rng.uniform())
        def Vh(e):
            Th = np.linalg.inv(np.eye(n) + 2 * e * G); A = np.zeros((n, d + n)); A[:, :d] = a; A[:, d:] = -2 / 3 * np.eye(n); M = 2 * e * e * A.T @ Th @ A
            M[d:, d:] += e ** 3 * (np.eye(n) - Th) + 4 / 3 * e * e * np.eye(n) - 8 / 9 * e * e * Th; return M
        def Q(e): M = 0.5 * np.eye(d + n); M[d:, d:] = 0.5 * (e * e + 2 * e) * np.eye(n); return M + Vh(e)
        B, C, D = ops(a, np.ones(n), eta, 1.0); k = d + n; B, C, D = B[:k, :k], C[:, :k], D[:, :k]; X = back(Q(eta), B, C, D) - Q(em) + eta ** 2 / (3 * n) * D.T @ D
        sc = np.diag(1 / np.sqrt(np.diag(Q(em)))); X = sc @ (X + X.T) @ sc / 2; lam = np.linalg.eigvalsh(X)[-1]
        if lam > worst: worst, at = lam, (n, name, em)
    line(worst < 1e-10, "gv-ls, one step", f"{m} matrices, largest eigenvalue of (E U+ - U + eta^2|Delta|^2/(3n)), scaled: {worst:.1e} at {at}")
def t_all(rng):
    tw = tv = th = 0; wh = None
    for n in (2, 3, 5):
        for name, a in rowsets(rng, n).items():
            for eq in (0, 1):
                h = np.ones(n) if eq else np.concatenate([[1.0], rng.uniform(0.01, 1, n - 1)])
                for s in (0.0, 0.02, 0.1, 0.25):
                    for T in (1, 4, 18, 40, 100):
                        u = 1 + s * np.arange(n * T) / n; v, w, *_ = worst_start(a, h, u, 1.0); Pp = 1 + s * T / 2
                        if w / (8 * Pp) > tw: tw = w / (8 * Pp); wh = (n, name, s, T)
                        if T >= 18: tv = max(tv, v * n / (1 / (T * Pp) + 128 * Pp / T ** 2))
                for T in (128, 150):
                    s = 2 / T * (math.sqrt(T / 128) - 1); v, *_ = worst_start(a, h, 1 + s * np.arange(n * T) / n, 1.0); th = max(th, v * n * T ** 1.5)
    line(tw <= 1 and tv <= 1 and th <= 23, "gv-all, worst start", f"W_K/(8 P Psi) <= {tw:.3f} at {wh}; value/bound <= {tv:.4f}; horizon slope: n T^1.5 E/(L Psi) <= {th:.3f} (stated 23)")

# ---------------------------------------------------------------- 3. half slope: limit process integrated by my own scheme, finite n, equality used
def t_half(rng):
    def rhs(T, y):                                                   # y = (Exx, Exg, Egg, ExZ, EgZ, EZZ, eta, S, J)
        xx, xg, gg, xz, gz, zz, eta, S, J = y; q = 1 / (1 + eta)      # visit: x+ = (x + eta g) q = g+   (L = 1)
        pp = (xx + 2 * eta * xg + eta * eta * gg) * q * q; pz = (xz + eta * gz) * q; dd = (xx - 2 * xg + gg) * q * q
        return [-2 * eta * xg + pp - xx, -eta * gg + pp - xg, pp - gg, -eta * gz + eta * xx + pz - xz, eta * xg + pz - gz, 2 * eta * xz, eta / (1 + 2 * eta), eta, eta ** 2 * (1 + eta) ** 2 * dd]
    Ts = [1, 2, 4, 8, 16, 32, 64, 128, 512, 2048, 8192]; so = solve_ivp(rhs, (0, Ts[-1]), [1, 0, 0, 0, 0, 0, .5, 0, 0], t_eval=Ts, rtol=1e-10, atol=1e-13, method="LSODA"); R = []; ratio = []; Jr = []; W2 = []
    for i, T in enumerate(Ts):
        y = so.y[:, i]; R.append(T * T * y[5] / (2 * y[7] ** 2)); ratio.append(y[5] / y[7]); eta = y[6]; Jr.append((y[5] - 2 * eta * (1 + eta) * y[4] + (eta * (1 + eta)) ** 2 * y[2]) / y[8]); W2.append(y[0] + (eta * eta + 2 * eta) * y[2])
    print("     R(T):", ", ".join(f"T={T}: {r:.2f} ({r/T**(1/3):.3f} T^1/3, x{q:.2f} of the mean-point bound)" for T, r, q in zip(Ts, R, ratio)))
    ex = [math.log(R[i + 1] / R[i]) / math.log(Ts[i + 1] / Ts[i]) for i in range(len(Ts) - 1)]
    line(all(abs(j - 1) < 1e-5 for j in Jr) and max(W2) <= 1 + 1e-9, "gv-half (b), limit", "E M^2 = J to %.0e; Theorem A bound %.4f <= 1; local exponents %s" % (max(abs(j - 1) for j in Jr), max(W2), ", ".join(f"{e:.3f}" for e in ex)))
    for n in (50, 200, 1000):                                        # finite n
        z = np.zeros((3, 3)); z[0, 0] = 1; mm = np.array([1., 0, 0]); u = .5; S = 0; r = []; bias = []
        for k in range(40 * n):
            if k: u = biggest(u, n)
            v = np.array([1, -u / n, 0]); w = (v + u * np.array([0, 1., 0])) / (1 + u); g = np.array([0, 1., 0]); A0 = np.array([v, g, u * v + [0, 0, 1]]); A1 = np.array([w, w, u * v + [0, 0, 1]])
            z = (1 - 1 / n) * A0 @ z @ A0.T + A1 @ z @ A1.T / n; mm = (1 - 1 / n) * A0 @ mm + A1 @ mm / n; S += u
            if (k + 1) in (5 * n, 10 * n, 20 * n, 40 * n): T = (k + 1) / n; r.append(z[2, 2] / S / S / 2 * 2 * S / n); bias.append(mm[2] ** 2 / S / n)
        print(f"     n = {n}: E[F(vbar)-F*]/(|x0-x*|^2/(2 S_K)) at T = 5,10,20,40: " + ", ".join(f"{x:.2f}" for x in r) + "; mean point: " + ", ".join(f"{x:.3f}" for x in bias))
# ---------------------------------------------------------------- the remarks of the report, one function each
def flat_rows(n, z0):                                                # n unit rows whose Gram matrix has one flat mode z0, the other eigenvalues equal
    G = np.eye(n) * (n - z0) / (n - 1) - ((n - z0) / (n - 1) - z0) * np.ones((n, n)) / n; w, Q = np.linalg.eigh(G); return Q @ np.diag(np.sqrt(np.maximum(w, 0))) @ Q.T
def t_const(rng):                                                    # a constant step satisfies (S) but has the rate 1/T only
    r = [worst_start(flat_rows(2, z), np.ones(2), np.ones(2 * T), 1.0)[0] * 2 * T * T for T, z in ((400, 1e-3), (4000, 1e-4))]
    print(f"NUM  constant step u = 1            n = 2, one flat mode, worst start: n T^2 E[F(vbar)-F*]/(L Psi) = {r[0]:.0f} at T = 400, {r[1]:.0f} at T = 4000: the rate 1/T^2 needs a growing step", flush=True)
def t_huber(rng):                                                    # Huber rows, long runs, 3000 independent runs each: mean + 3 standard errors against the bounds
    def sim(P, u, beta, x0, c0coef, runs):
        n = P.n; e = u / (beta * P.L); X = np.tile(x0, (runs, 1)); C = np.tile(c0coef, (runs, 1)); sv = np.zeros_like(X); A, b, dl, L = P.a, P.b, P.dl, P.L; I = np.arange(runs); W = 0.0
        for ek in e:
            V = X - ek / n * C @ A; j = rng.integers(0, n, runs); r = beta * ek; t = np.einsum("rd,rd->r", V, A[j]) + r * C[I, j] - b[j]; cn = L * np.clip(t / (1 + r * L), -dl[j], dl[j]); W += ek ** 2 * np.mean((cn - C[I, j]) ** 2)
            X = V + (ek * (C[I, j] - cn))[:, None] * A[j]; C[I, j] = cn; sv += ek * V
        t = sv / e.sum() @ A.T - b; val = L * np.where(np.abs(t) <= dl, .5 * t ** 2, dl * np.abs(t) - .5 * dl ** 2).mean(1); return val.mean() + 3 * val.std() / math.sqrt(runs) - Fv(P, P.xs), W
    top = [0, 0, 0]
    for t in range(12):
        n, d = [(2, 1), (3, 2), (6, 3), (12, 4)][t % 4]; P = Huber(rng, n, d, 1.0); sc = [1, 10, 100][t % 3]; x0 = P.xs + rng.normal(size=d) * sc; c0 = np.zeros(n) if t % 2 else np.array([P.a[i] @ P.grad(i, x0) for i in range(n)]); D0 = np.sum((c0 - np.einsum("id,id->i", P.gs, P.a)) ** 2); R2 = np.sum((x0 - P.xs) ** 2)
        G, W = sim(P, rsched(0.25, 33 * n, n, lambda q: min(q / 2, 1 / 8)), 2.0, x0, c0, 3000); Psi = R2 + 2 * (1 / 16 + (1 - 1 / n) / 4) / 2 * D0; top[0] = max(top[0], G * n * 33 ** 2 / (72 * Psi))
        u = 1 + 0.25 * np.arange(20 * n) / n; G, W = sim(P, u, 1.0, x0, c0, 3000); Psi = R2 + 2 * (2 - 1 / n) * D0; Pp = 3.5; top[1] = max(top[1], G * n / (Psi * (1 / (20 * Pp) + 128 * Pp / 400))); top[2] = max(top[2], W / (8 * Pp * Psi))
    line(max(top) <= 1, "gv-relax, gv-all, Huber rows", f"12 problems, 3000 runs each: value/bound <= {top[0]:.3f} (gv-relax, T' = 33), {top[1]:.3f} (gv-all, T = 20); W_K/bound <= {top[2]:.3f}")
def t_ridge(rng):
    w6 = 0
    for t in range(60):
        n = int(rng.integers(2, 8)); a = list(rowsets(rng, n).values())[t % 6]; d = a.shape[1]; h = rng.uniform(0.01, 1, n); h[0] = 1; lam = float(np.exp(rng.uniform(-9, 3))) / n; eta = 1 / (n * lam * (1 + math.sqrt(1 + 1 / (n * lam)))); N = n + math.sqrt(n * n + n / lam); H = (a * h[:, None]).T @ a / n + lam * np.eye(d)
        k = d + n; B = np.eye(k); B[:d, :d] *= 1 - eta * lam; B[:d, d:] = -eta / n * a.T; D = h[:, None] * (a @ B[:d]); D[:, d:] -= np.eye(n); D /= (1 + eta * h)[:, None]; C = np.hstack([-eta * a, np.eye(n)]); M = np.zeros((k, k)); M[:d, :d] = H / 2
        Ph = np.diag(np.concatenate([np.ones(d), (eta ** 2 + (1 - 1 / n) * 2 * eta / h) / (1 - eta * lam) ** 2]))
        for K in range(1, 12 * n + 1):
            M = back(M, B, C, D)
            if K % n == 0 or K < 4: w6 = max(w6, eigh(M, Ph, eigvals_only=True)[-1] / ((h.mean() + lam) / 2 * (1 - 1 / N) ** (2 * K)))
    line(w6 <= 1, "gv-ridge, worst start", f"60 problems, unequal curvatures: E[F(x_K)-F*]/bound <= {w6:.3f}")
def t_visits(rng):
    w = [0, 0]
    for n in (2, 3, 5, 30, 1000, 10 ** 5):
        for ep in np.logspace(-12, 1, 53):
            for q, (g, tgt, cst, lin, co) in enumerate([(1 + .5 / n, n, 90, 2 * n + 1, 9.5), (1 + 1 / (16 * n), 4 * n, 408, 16 * n + 1, 20.2)]):
                K1 = math.ceil(math.log(tgt) / math.log(g) - 1e-12); m = math.ceil(n * max(32, math.sqrt(cst / (n * ep)))); w[q] = max(w[q], (n + K1 + m) / (33 * n + lin * math.log(tgt) + 2 + co * math.sqrt(n / ep)))
    line(max(w) <= 1, "gv-visits, closed forms", f"n = 2..1e5, 53 values of eps: needed/closed form <= {w[0]:.4f} and {w[1]:.4f}")
def t_spdhg(rng):                                                    # the relaxed method is SPDHG (serial uniform draws) with tau_k = eta_k, sigma_k = 1/(n beta eta_k), theta_k = eta_k/eta_{k+1}: tau sigma = p/beta
    w = 0
    for t in range(40):
        n, d = int(rng.integers(2, 7)), int(rng.integers(1, 4)); P = Huber(rng, n, d, 1.0) if t % 2 else QuadGen(rng, n, d, 1.0); be = [1.0, 1.5, 2.0, 5.0][t % 4]; K = 60; e = np.sort(np.exp(rng.uniform(-2, 3, K + 1)))
        x0 = rng.normal(size=d); g = rng.normal(size=(n, d)); x = x0.copy(); X = x0.copy(); y = g / n; yb = y.copy()
        for k in range(K):
            j = int(rng.integers(n)); v = x - e[k] * g.mean(0); X = X - e[k] * yb.sum(0); w = max(w, np.abs(X - v).max())      # X: primal point of SPDHG, v: drifted point of the relaxed method
            q = P.prox(j, v + be * e[k] * g[j], be * e[k]); gn = P.grad(j, q); x = v + (q - v) / be; g = g.copy(); g[j] = gn
            s = 1 / (n * be * e[k]); wj = P.prox(j, X + y[j] / s, 1 / (n * s)); yn = y.copy(); yn[j] = P.grad(j, wj) / n; yb = yn + (e[k] / e[k + 1]) * n * (yn - y); y = yn    # prox of sigma (f_j/n)^* by Moreau, extrapolation with 1/p = n
    line(w < 1e-9, "relaxed method = SPDHG", f"40 runs of 60 steps, beta = 1, 1.5, 2, 5, increasing steps: largest |x_SPDHG - v| = {w:.1e}")
def t_lower(rng):                                                    # the hard rows of XLZ19 (7), (13): the table filled at x_0 = 0 lies in F_1, one draw in n opens the next coordinate; then the count of gv-lower
    def rows(m, n, l0, l1, om):
        B = np.zeros((m, m))
        for l in range(m - 1): B[l, m - 2 - l] = -1; B[l, m - 1 - l] = 1
        B[m - 1, 0] = om; H = []; c = []
        for i in range(1, n + 1):
            Hi = np.zeros((m, m))
            for l in range(1, m + 1):
                if (l - (i - 1)) % n == 0: Hi += 2 * l1 * np.outer(B[l - 1], B[l - 1])
            ci = np.zeros(m); ci[m - 1] = -l0 if i == 1 else 0; H.append(Hi); c.append(ci)
        return H, c
    reach = lambda x: 0 if not (np.abs(x) > 1e-13).any() else len(x) - int(np.nonzero(np.abs(x) > 1e-13)[0][0])
    bad = tot = 0; first = set(); low = np.inf
    for n, m in ((2, 9), (3, 11), (5, 14)):
        xi = math.sqrt(3) / 2 / (m + 1) ** 1.5; H, c = rows(m, n, xi, 0.25, 1.0); xs = 2 * xi * np.arange(1, m + 1); Hb = sum(H) / n; Fx = lambda x: 0.5 * (x - xs) @ Hb @ (x - xs); assert np.abs(Hb @ xs + sum(c) / n).max() < 1e-12 and max(np.linalg.eigvalsh(h)[-1] for h in H) <= 1 + 1e-12 and xs @ xs <= 1
        M = (m - 1) // 2; eps = 1 / (24 * n * (m + 1) ** 2)          # L = R = 1; 9 eps = 3/(8 n (m+1)^2) is their lower bound of min F - F* over F_M
        for beta in (1.0, 2.0):
            acc = 0.0; Kmax = M * n // 4
            for rep in range(200):
                x = np.zeros(m); g = [ci.copy() for ci in c]; k = max(reach(gi) for gi in g); first.add(k); u = 1.0; S = 0.0; sv = np.zeros(m)
                for t in range(12 * n if rep < 20 else Kmax):
                    eta = u / beta; v = x - eta * sum(g) / n; j = int(rng.integers(n)); S += eta; sv += eta * v; w = np.linalg.solve(np.eye(m) + beta * eta * H[j], v + beta * eta * (g[j] - c[j])); gn = H[j] @ w + c[j]; x = v + eta * (g[j] - gn); g[j] = gn; u += 1 / (16 * n)
                    if k < m and (k - j) % n == 0: k += 1
                    bad += max([reach(x), reach(v), reach(w)] + [reach(gi) for gi in g]) > k; tot += 1
                    if t + 1 == Kmax: acc += Fx(sv / S) / 200
            low = min(low, acc / eps)
    line(bad == 0 and first == {1} and low >= 1, "gv-lower", f"hard rows, n = 2, 3, 5, beta = 1, 2: first table in F_k with k = {sorted(first)}; {tot} steps, {bad} violations of the span rule; E[F(vbar_K)-F*]/eps at K = Mn/4 (200 runs) >= {low:.0f}")
def t_fixed(rng):                                                    # the example of Prop. gv-half for FIXED n, T far beyond n; and the loss relative to the bounds for few passes
    I = np.array([0, 1., 0]); J = np.array([0, 0, 1.]); txt = []
    for n, Tm in ((10, 300), (30, 900), (100, 300)):
        z = np.zeros((3, 3)); z[0, 0] = 1; u = .5; S = 0; best = (0, 0)
        for k in range(Tm * n):
            if k: u = biggest(u, n)
            v = np.array([1, -u / n, 0]); w = (v + u * I) / (1 + u); A0 = np.array([v, I, u * v + J]); A1 = np.array([w, w, u * v + J]); z = (1 - 1 / n) * A0 @ z @ A0.T + A1 @ z @ A1.T / n; S += u
            if (k + 1) % n == 0:
                T = (k + 1) // n; r = T * T * z[2, 2] / S ** 2 / 2; best = max(best, (r, T)) if T >= 5 else best
        txt.append(f"n = {n}: {best[0]:.2f} at T = {best[1]}, {r:.2f} at T = {Tm}")
    print("NUM  gv-half, n fixed               largest n T^2 E[F(vbar)-F*]/(L Psi) over T >= 5, then its value at the end: " + "; ".join(txt), flush=True)
def t_slopes(rng):                                                   # orthogonal rows, slope s, limit of many rows: W_K up to T = 65536 (Radau IIA, geometric grid), local exponent against (5s-2)/(3s)
    q = 6 ** .5; Ac = np.array([[(88 - 7 * q) / 360, (296 - 169 * q) / 1800, (-2 + 3 * q) / 225], [(296 + 169 * q) / 1800, (88 + 7 * q) / 360, (-2 - 3 * q) / 225], [(16 - q) / 36, (16 + q) / 36, 1 / 9]]); cc = np.array([(4 - q) / 10, (4 + q) / 10, 1.0]); I = np.eye(12); w = 0; txt = []
    def Mt(s, T): u = 1 + s * T; r = (u / (1 + u)) ** 2; return np.array([[r - 1, 2 * r, r, 0], [-1 + r / u, 2 * r / u - 1 - s / u, r / u, 0], [r / u ** 2, -2 + 2 * r / u ** 2, r / u ** 2 - 1 - 2 * s / u, 0], [r, -2 * u * r, u * u * r, 0]])
    grid = np.concatenate([np.linspace(0, 1, 81)[1:], 2.0 ** (np.arange(1, 961) / 60)])
    for s in (1 / 2, .45, .42, .4, .38, 1 / 3, 1 / 4, 1 / 8):
        z = np.array([1., 1., 1., 0.]); T = 0.; W = []
        for i, Tn in enumerate(grid):
            h = Tn - T; Ms = [Mt(s, T + c * h) for c in cc]; K = np.linalg.solve(I - h * np.block([[Ac[a, b] * Ms[a] for b in range(3)] for a in range(3)]), np.concatenate([m @ z for m in Ms])).reshape(3, 4); z = z + h * (Ac[2] @ K); T = Tn
            if i >= 79 and (i - 79) % 60 == 0: W.append(z[3])
        d = np.diff(W); ex = math.log2(d[-1] / d[-2]); th = (5 * s - 2) / (3 * s); w = max(w, abs(ex - th)); txt.append(f"s = {s:.3f}: {ex:.3f} ({th:.3f}), W(256) = {W[8]:.2f}, W(65536) = {W[16]:.2f}")
    print(f"NUM  orthogonal rows, slope s       growth exponent of W_K (by hand (5s-2)/(3s)), largest difference {w:.4f}: " + "; ".join(txt), flush=True)
def t_flat60(rng):                                                   # one flat mode, n = 60: the figures of the limit of many rows need T much smaller than n
    n, z0 = 60, 0.1; c = (n - z0) / (n - 1); s = np.array([.5, .4, 1 / 3, .25, .125]); m = len(s); zz = np.array([z0, c]); r = np.sqrt(zz); mult = np.array([1.0, n - 1.0]); P = np.zeros((m, 2, 2, 2)); P[:, 0, 0, 0] = 1.0; W = np.zeros(m); out = []
    for k in range(256 * n):
        U = (.5 + s * k / n)[:, None]; A = np.zeros((m, 2, 2, 2)); A[:, :, 0, 0] = 1; A[:, :, 0, 1] = -U * r / n; A[:, :, 1, 1] = 1; d1 = (-U * zz / n - 1) / (1 + U); D = np.stack([r / (1 + U) * np.ones_like(d1), d1], -1); g = np.stack([-U * r, np.ones((m, 2))], -1)
        N = np.einsum("a,sa->s", mult, np.einsum("sai,saij,saj->sa", D, P, D)); W += U[:, 0] ** 2 * N / n; X = np.einsum("saij,sajk,sak->sai", A, P, D); P = np.einsum("saij,sajk,salk->sail", A, P, A) + (X[..., :, None] * g[..., None, :] + g[..., :, None] * X[..., None, :]) / n + (N / n ** 2)[:, None, None, None] * g[..., :, None] * g[..., None, :]
        if k + 1 in (64 * n, 256 * n): out.append(f"T = {(k + 1) // n}: " + ", ".join(f"{x:.2f}" for x in W))
    print("NUM  border of the slope, n = 60    W_K/|x0-x*|^2 at slopes 1/2, .4, 1/3, 1/4, 1/8: " + "; ".join(out), flush=True)
def t_block(rng):                                                    # Algorithm 1 of arXiv:2003.01322v3 (page 7) with the parameters of its Theorem 3.2 (page 8) on the dual of min (1/n) sum phi_i:
    txt = []; ok = True                                              # blocks y_i (the table), f_i = phi_i^*/n, K = (I,..,I)/n, b = 0, g = h = 0; then D(y) = -F(-y)
    for n, d in ((3, 2), (8, 3)):
        P = Huber(rng, n, d, 1.0); Fs = Fv(P, P.xs); marks = [5, 20, 80]; acc = {t: [] for t in marks}; r0 = n / 4.0
        for run in range(8):
            t_ = 1 / n; t0_ = 1 / n; rho = r0; xt = np.zeros((n, d)); xx = xt.copy(); yh = np.zeros(d); yb = np.zeros(d)
            for k in range(80 * n):
                if k: t_ = t_ * (math.sqrt(t_ * t_ + 4) - t_) / 2; rho = rho / (1 - t_)
                be = n * n / (2 * rho); xh = (1 - t_) * xx + t_ * xt; q = yh + rho * xh.mean(0); yb = (1 - t_) * yb + t_ * q; i = int(rng.integers(n)); ga = t0_ * be / t_; c = ga / n
                z = xt[i] - ga * q / n; w = P.prox(i, z / c, 1 / c); xn = xt.copy(); xn[i] = z - c * w; x1 = xh + (t_ / t0_) * (xn - xt); yh = yh + rho / 2 * (x1.mean(0) - (1 - t_) * xx.mean(0)); xx = x1; xt = xn
                if (k + 1) % n == 0 and (k + 1) // n in acc: acc[(k + 1) // n].append(Fv(P, -yb) - Fs)
        M0 = np.sum(P.dl ** 2); F0 = Fv(P, np.zeros(d)) + n * .5 * (2 * r0 / n ** 2 + 1 / n) * M0 + 2 / r0 * np.sum(P.xs ** 2); v = [(t + 2) ** 2 * np.mean(acc[t]) for t in marks]; ok &= max(v) <= 4 * F0; txt.append(f"n = {n}: " + ", ".join(f"{x:.3f}" for x in v) + f" (bound {4 * F0:.1f})")
    line(ok, "block method of 2003.01322", "Huber rows, 8 runs: (T+2)^2 E[F(-ybar)-F*] at T = 5, 20, 80: " + "; ".join(txt))

# ================================================================== Part III.  The second reader's code (written from the statements only) and the checks of what was added after his report
class Quad:
    """f_i(x) = 1/2 x'H_i x - h_i'x. State z = (1, x, g_1..g_n, y), y = running sum of eta_k v_k; exact second moments of the whole state."""
    def __init__(s, H, h): s.H, s.h = np.array(H, float), np.array(h, float); s.n, s.m = s.h.shape; s.Hb, s.hb = s.H.mean(0), s.h.mean(0); s.xs = np.linalg.pinv(s.Hb) @ s.hb; s.Fs = s.F(s.xs); s.N = 1 + (2 + s.n) * s.m
    def F(s, x): return 0.5 * x @ s.Hb @ x - s.hb @ x
    def block(s, i): return slice(1 + s.m * i, 1 + s.m * (i + 1))                         # 0: x, 1..n: table, n+1: y
    def maps(s, eta, beta):
        I = np.eye(s.m); V = np.zeros((s.m, s.N)); V[:, s.block(0)] = I; out = []; own = beta * eta
        for i in range(s.n): V[:, s.block(i + 1)] = -eta / s.n * I
        for j in range(s.n):
            G = np.zeros((s.m, s.N)); G[:, s.block(j + 1)] = I; q = V + own * G; q[:, 0] += own * s.h[j]; g = s.H[j] @ np.linalg.solve(I + own * s.H[j], q); g[:, 0] -= s.h[j]
            A = np.eye(s.N); A[s.block(0)] = V + eta * (G - g); A[s.block(j + 1)] = g; A[s.block(s.n + 1)] += eta * V; out.append(A)
        return out
    def gap(s, S, SK): P = np.zeros((s.m, s.N)); P[:, s.block(s.n + 1)] = np.eye(s.m) / SK; P[:, 0] -= s.xs; return 0.5 * np.trace(s.Hb @ P @ S @ P.T)
def hard_rows(n, m, L, R, equal):
    """rows of Prop. gv-lower: (a) those of XLZ19, numbered so that row i has the b_l with l = i mod n; (b) equal curvatures. Returns the problem and the closed forms of min F on F_k, k = 0..m, of |x*|^2."""
    e = np.eye(m); b = [e[m - l] - e[m - l - 1] for l in range(1, m)] + [e[0]]
    if not equal:
        xi = math.sqrt(3) / 2 * R * L / (m + 1) ** 1.5; H = np.zeros((n, m, m)); h = np.zeros((n, m)); h[0, m - 1] = xi
        for l in range(1, m + 1): H[(l - 1) % n] += L / 2 * np.outer(b[l - 1], b[l - 1])
        return Quad(H, h), [-k * xi ** 2 / (n * L) for k in range(m + 1)], 4 * xi ** 2 / L ** 2 * m * (m + 1) * (2 * m + 1) / 6
    A = np.zeros((n, n - 1)); A[0, m - 1] = 1; t = R * math.sqrt(3 / m); A[1:m, :m] = np.array(b[:-1]).reshape(m - 1, m) / math.sqrt(2); A[m, 0] = 1; A[np.arange(m + 1, n), np.arange(m, n - 1)] = 1; h = np.zeros((n, n - 1)); h[0] = L * t * A[0]
    assert np.abs((A ** 2).sum(1) - 1).max() < 1e-14; f = lambda k: L * t * t / (2 * n * (2 * k + 1)) - L * t * t / (2 * n)                   # the constant L t^2/(2n) of row 1 is left out
    return Quad([L * np.outer(a, a) for a in A], h), [f(k) for k in range(m)] + [L * t * t / (4 * n * m) - L * t * t / (2 * n)], t * t * (4 * m * m - 1) / (12 * m)
def s_lower(rng):
    for equal, name in ((False, "gv-lower (a), rows of XLZ19"), (True, "gv-lower (b), equal curv.")):
        err = 0.0; low = gapM = np.inf; nb = span = 0; Lmax = 0.0; sizes = ((6, 5), (7, 5), (7, 6), (8, 7), (9, 7)) if equal else ((2, 5), (2, 7), (2, 9), (3, 5), (3, 6), (3, 9), (5, 6), (8, 5))
        for n, m in sizes:
            L, R = 10 ** rng.uniform(-1, 1, 2); P, mins, x2 = hard_rows(n, m, L, R, equal); M = (m - 1) // 2; eps = L * R * R / (12 * n * m * m) if equal else L * R * R / (24 * n * (m + 1) ** 2); ev = np.array([np.linalg.eigvalsh(H) for H in P.H]) / L; Lmax = max(Lmax, ev.max(), -ev.min())
            assert x2 <= R * R * (1 + 1e-12); err = max(err, abs(P.xs @ P.xs / x2 - 1))
            for k in range(1, m + 1): i = np.arange(m - k, m); y = np.zeros(P.m); y[i] = np.linalg.solve(P.Hb[np.ix_(i, i)], P.hb[i]); err = max(err, abs(P.F(y) - mins[k]) / abs(mins[m]))
            gapM = min(gapM, (mins[M] - mins[m]) / (9 * eps)); K = M * n // 4; Kl = 40 * n
            for beta, u in ((1, np.full(Kl, 5.0)), (1, 1 + np.arange(Kl) / (16 * n)), (2, .25 + np.arange(Kl) / (8 * n)), (1, 10 ** rng.uniform(-2, 3, Kl)), (3, 10 ** rng.uniform(-2, 3, Kl)), (1, .5 + np.arange(Kl) / (2 * n))):
                z = np.zeros(P.N); z[0] = 1
                for i in range(n): z[P.block(i + 1)] = -P.h[i]                          # table filled at x_0 = 0
                S = np.outer(z, z); SK = 0; k = 1
                for t in range(Kl):
                    A = P.maps(u[t] / (beta * L), beta)
                    if t < max(K, 1): S = sum(a @ S @ a.T for a in A) / n; SK += u[t] / (beta * L); nb += 1; low = min(low, P.gap(S, SK) / eps)
                    row = k if equal else (k - 1) % n; j = row if rng.random() < .3 and k < m else int(rng.integers(n)); z = A[j] @ z; z[P.block(n + 1)] = 0; k += (j == row and k < m); st = np.abs(np.concatenate([z[P.block(i)] for i in range(n + 1)]).reshape(n + 1, P.m)); span += (st[:, :m - k] > 1e-11 * st.max()).any() or (st[:, m:] > 1e-11 * st.max()).any()
        line(err < 1e-9 and gapM >= 1 - 1e-9 and Lmax <= 1 + 1e-9 and span == 0 and low >= 1, name, f"{len(sizes)} problems, 6 step sequences (two of them wild): minima on F_k and |x*|^2 to {err:.0e}; curvatures/L <= {Lmax:.6f}; gap on F_M/(9 eps) >= {gapM:.4f}; span rule: {span} violations; E[F(vbar_K)-F*]/eps >= {low:.1f} at {nb} values of K <= max(1, Mn/4)")
    w = math.inf                                                                       # P(N > Mn/4), N = sum of M geometric times: exact binomial tail
    for n in list(range(2, 40)) + [100, 1000]:
        for M in range(2, 40): K = M * n // 4; w = min(w, sum(math.exp(math.lgamma(K + 1) - math.lgamma(j + 1) - math.lgamma(K - j + 1) - j * math.log(n) + (K - j) * math.log1p(-1 / n)) for j in range(min(M, K + 1))))
    r = np.linspace(1e-3, 5000, 2000001); Mf = lambda m: np.floor((m - 1) / 2); need = lambda M: np.where(M >= 2, 1 + M / 4, 1.0); a = (need(Mf(np.floor(r) - 1)) / (1 + math.sqrt(24) * r)).min(); b = math.inf
    for n in (2, 3, 4, 5, 6, 7, 9, 14, 40, 200, 3000): b = min(b, (need(Mf(np.minimum(np.floor(r), n - 1))) / (1 + np.minimum(math.sqrt(12) * r, n))).min())
    line(w >= 1 / 9 and a >= 1 / 40 and b >= 1 / 28, "gv-lower, constants", f"P(more than Mn/4 visits to leave F_M) >= {w:.3f} (used 1/9); (visits needed)/(n + ...) >= 1/{1 / a:.1f} (stated 1/40) and 1/{1 / b:.1f} (stated 1/28)")
def s_gapd(rng):                                                     # gv-gap (d): Huber rows, arbitrary nondecreasing steps, all sequences of rows; then decreasing steps (hypothesis removed)
    w = dec = 0.0; nb = 0
    for t in range(420):
        n = int(rng.choice([2, 2, 3])); d = int(rng.integers(1, 4)); a = rng.normal(size=(n, d)); h = rng.uniform(.2, 2, n); de = rng.uniform(.2, 1.5, n); p = rng.uniform(-1, 1, n) * h * de * rng.choice([.5, .95, 1.0], n); p[-1] = p[-1] if abs(p[-1]) > .05 else .05
        a[-1] = -(p[:-1, None] * a[:-1]).sum(0) / p[-1]; b = -p / h; a2 = (a ** 2).sum(1); L = (h * a2).max(); phi = lambda s: np.where(np.abs(s - b) <= de, h * (s - b) ** 2 / 2, h * de * (np.abs(s - b) - de / 2)); Fs = phi(np.zeros(n)).mean()       # x* = 0
        beta = float(rng.choice([1, 1, 1.3, 2, 6])); K = 8 if n == 2 else 5; u = np.sort(10 ** rng.uniform(-2, 2, K)); down = t % 7 == 0; u = u[::-1] if down else u; x0 = rng.normal(size=d) * 10 ** rng.uniform(-1, 1); X = x0[None]; G = np.zeros((1, n)) if t % 2 else (h * np.clip(a @ x0 - b, -de, de))[None]; Y = np.zeros((1, d)); SK = W = m = 0
        for k in range(K):
            eta = u[k] / (beta * L); V = X - eta * (G @ a) / n; m += eta * (phi(V @ a.T).mean(1) - Fs).mean(); SK += eta; Y = Y + eta * V; c = beta * eta * a2; r0 = V @ a.T + beta * eta * G * a2 - b; r = np.where(np.abs(r0) <= de * (1 + c * h), r0 / (1 + c * h), r0 - c * h * de * np.sign(r0)); Gh = h * np.clip(r, -de, de); D = Gh - G
            W += eta ** 2 / n * ((D ** 2) * a2).sum(1).mean(); X = np.concatenate([V - eta * D[:, [j]] * a[j] for j in range(n)]); Y = np.concatenate([Y] * n); G = np.concatenate([np.where(np.arange(n) == j, Gh, G) for j in range(n)]); nb += 1
            assert SK * (phi((Y / SK) @ a.T).mean(1) - Fs).mean() <= m * (1 + 1e-9) + 1e-12; v = 2 * m / (x0 @ x0 + (1 + beta * u[k]) * W); dec, w = (max(dec, v), w) if down else (dec, max(w, v))
    line(w <= 1 < dec, "gv-gap (d), Huber rows", f"{nb} exact enumerations: 2 sum eta E[F(v)-F*]/right side <= {w:.3f}; with decreasing steps (hypothesis removed) it reaches {dec:.1f}")
def unit(rng, n, kind):
    if kind == "orth": return np.eye(n)
    if kind == "chain": A = np.zeros((n, n + 1)); A[np.arange(n), np.arange(n)] = 1; A[np.arange(n), np.arange(n) + 1] = -1
    else: A = rng.normal(size=(n, max(2, n // 4) if kind == "low" else n)); A = A * np.logspace(0, -2.5, n) if kind == "steep" else A * .3 + 1 if kind == "mean" else A
    return A / np.linalg.norm(A, axis=1, keepdims=True)
KINDS = ("orth", "low", "square", "chain", "steep", "mean")
def forms(A, u, beta):                                               # exact quadratic forms, in the start (e, delta), of E F(vbar) - F* and of W_K (L = 1), by backward recursion
    n, d = A.shape; N = 2 * d + n; S = u.sum() / beta; e, dl, y = slice(0, d), slice(d, d + n), slice(d + n, N); Q = np.zeros((N, N)); Q[y, y] = A.T @ A / (2 * n * S * S); W = np.zeros((N, N))
    for uk in u[::-1]:
        eta = uk / beta; V = np.zeros((d, N)); V[:, e] = np.eye(d); V[:, dl] = -eta / n * A.T; D = A @ V; D[:, dl] -= np.eye(n); D /= 1 + uk; B = np.eye(N); B[e] = V; B[y] = eta * V; B[y, y] = np.eye(d); C = np.zeros((n, N)); C[:, e] = -eta * A; C[:, dl] = np.eye(n)
        def pull(M): X = B.T @ M; R = X @ C.T @ D; return X @ B + (R + R.T + (D.T * np.einsum("ra,ab,rb->r", C, M, C)) @ D) / n
        Q, W = pull(Q), pull(W) + eta ** 2 / n * D.T @ D
    return Q[:d + n, :d + n], W[:d + n, :d + n]
def s_alltimes(rng):
    """the constants of gv-ls and gv-relax for EVERY T' > 0: exact schedules put in (c), (d) and the bounds of the moves; then exact worst starts, also before T' = 2/s"""
    ok = True; txt = []
    for lab, inc, thr, beta, con in (("s=1/16", lambda x: min(x, 1) / 16, 1., 1, 272), ("s=1/32", lambda x: min(x, 1) / 32, 1., 1, 512), ("s=1/200", lambda x: min(x, 1) / 200, 1., 1, 3200), ("largest", lambda x: x / (8 * (1 + x)), 1., 1, 572), ("relaxed", lambda x: min(x / 2, .125), .25, 2, 121)):
        w = 0; hand = 0
        for n in (2, 3, 7, 100):
            for u0 in (thr, .3 * thr, 1 / (4 * n)):
                u = [u0]
                while u[-1] < thr: u.append(u[-1] + inc(u[-1]) / n)
                K1 = len(u) - 1; m = n * (900 if lab == "s=1/200" else 100)
                for _ in range(m): u.append(u[-1] + inc(u[-1]) / n)
                u = np.array(u); S = np.cumsum(u) / beta / n; K = np.arange(K1 + 1, K1 + m + 1); T = (K - K1) / n; e0 = u0 / beta; c0 = beta * e0 ** 2 + e0 * (1 - 1 / n); q = 1 + u[K - 1]; W = 3 * max(.5 + 2 * u0, (u0 + 3 * u0 ** 2 + u0 ** 3) / (2 * c0)) if beta == 1 else 1.0
                d = (1 + (1 + beta * u[K - 1]) * W) / (2 * S[K - 1]); sl = {"s=1/16": 1 / 16, "s=1/32": 1 / 32, "s=1/200": 1 / 200}.get(lab)
                al = (sl * T * T / 4 if sl else T * T / 64) if beta == 1 else q ** 2; br = S[K - 1] - al - 2 * c0; c = np.where(br > 0, (1 + (q ** 2 / al * W if beta == 1 else 0)) / (2 * np.where(br > 0, br, 1)), np.inf); w = max(w, (np.minimum(c, d) * T * T).max())
        ok &= w <= con; txt.append(f"{lab}: {w:.0f} ({con})")
    r = {}
    for n in (2, 3, 5):
        for kind in KINDS:
            A = unit(rng, n, kind); d = A.shape[1]
            for Tp in (.5, 1, 2, 4, 8, 16, 24):
                for beta, sl, u0 in ((1, 1 / 16, 1.), (2, 1 / 8, .25)): u = u0 + sl * np.arange(math.ceil(n * Tp)) / n; e0 = u0 / beta; Q, _ = forms(A, u, beta); r[beta] = max(r.get(beta, 0), eigh(Q, np.diag(np.r_[np.ones(d), np.full(n, 2 * (beta * e0 ** 2 + e0 * (1 - 1 / n)))]), eigvals_only=True)[-1] * len(u) ** 2 / n)
    line(ok and r[1] <= 272 and r[2] <= 121, "gv-ls, gv-relax, every T' > 0", "nT'^2/(L Psi) x min of (c) and (d), all T' > 0 (stated constant): " + ", ".join(txt) + f"; exact worst starts, T' <= 24: row method {r[1]:.1f} (272), relaxed {r[2]:.1f} (121)")
def s_big(rng):                                                      # gv-ls and gv-relax, worst starts with more rows
    wW = wV = wR = 0
    for n in (8, 16):
        for kind in KINDS:
            A = unit(rng, n, kind); d = A.shape[1]
            for s in (1 / 16, "S"):
                for Tp in (4, 32): 
                    u = [1.0]; f = (lambda x: x / (8 * (1 + x))) if s == "S" else (lambda x: s)
                    while len(u) < n * Tp: u.append(u[-1] + f(u[-1]) / n)
                    Q, W = forms(A, np.array(u), 1); wV = max(wV, eigh(Q, np.diag(np.r_[np.ones(d), np.full(n, 2 * (2 - 1 / n))]), eigvals_only=True)[-1] * n * Tp ** 2 / (572 if s == "S" else 272)); wW = max(wW, eigh(W, np.diag(np.r_[np.full(d, 2.5), np.full(n, 5.0)]), eigvals_only=True)[-1] / 3)
            u = .25 + np.arange(32 * n) / (8 * n); Q, W = forms(A, u, 2); c0 = 2 / 64 + (1 - 1 / n) / 8; wR = max(wR, eigh(Q, np.diag(np.r_[np.ones(d), np.full(n, 2 * c0)]), eigvals_only=True)[-1] * n * 1024 / 72, eigh(W, np.diag(np.r_[np.ones(d), np.full(n, c0)]), eigvals_only=True)[-1])
    line(max(wW, wV, wR) <= 1, "gv-ls, gv-relax, n = 8, 16", f"six kinds of rows, worst starts, T' = 4 and 32: W_K/(3U_0) <= {wW:.3f}, value/bound <= {wV:.4f}; relaxed method, value and moves/bound <= {wR:.3f}")
def s_pot(rng):                                                      # one step of the potential of gv-ls as a quadratic form in (e, delta), up to 10 rows, steps 1e-3..1e4
    def U(A, em, w): n, d = A.shape; G = A @ A.T; I = np.eye(n); Th = np.linalg.inv(I + 2 * em * G); J = np.hstack([A, -2 / 3 * I]); H = 2 * em ** 2 * J.T @ Th @ J; H[d:, d:] += em ** 3 * (I - Th) + 4 / 3 * em ** 2 * I - 8 / 9 * em ** 2 * Th + .5 * w * I; H[:d, :d] += .5 * np.eye(d); return (H + H.T) / 2
    worst = -np.inf
    for t in range(3000):
        n = int(rng.integers(2, 11)); A = unit(rng, n, KINDS[t % 6]); d = A.shape[1]; em = 10 ** rng.uniform(-3, 4); first = t % 5 == 0; e = em if first else em + rng.choice([1, 1, 0, rng.random()]) * em / (8 * n * (1 + em)); U0 = U(A, em, em ** 2 + 2 * em - (2 / n * em if first else 0)); U1 = U(A, e, e ** 2 + 2 * e)
        V = np.hstack([np.eye(d), -e / n * A.T]); D = A @ V; D[:, d:] -= np.eye(n); D /= 1 + e; B = np.vstack([V, np.hstack([np.zeros((n, d)), np.eye(n)])]); C = np.hstack([-e * A, np.eye(n)]); X = B.T @ U1; R = X @ C.T @ D
        X = X @ B + (R + R.T + (D.T * np.einsum("ra,ab,rb->r", C, U1, C)) @ D) / n - U0 + e ** 2 / (3 * n) * D.T @ D; s = 1 / np.sqrt(np.diag(U0)); worst = max(worst, np.linalg.eigvalsh((X * s).T * s)[-1])
    line(worst <= 1e-12, "gv-ls, potential", f"3000 matrices, n <= 10: largest eigenvalue of E U+ - U + eta^2|Delta|^2/(3n), scaled: {worst:.1e}")
def s_figures(rng):
    """figures printed in the text that no other line gives: exponent of the VALUE on orthogonal rows; n = 30 against B_K; flat mode at the largest steps; the slope of gv-all in units of 0.177/sqrt T"""
    def rhs(t, y, s):                                                # limit of many rows, second moments of (x, g, Z) for one coordinate of the orthogonal rows, t = log(1+T)
        xx, xg, gg, zz, zx, zg, S, eta = y; rr = (xx + 2 * eta * xg + eta ** 2 * gg) / (1 + eta) ** 2; zr = (zx + eta * zg) / (1 + eta); return math.exp(t) * np.array([-2 * eta * xg + rr - xx, -eta * gg + rr - xg, rr - gg, 2 * eta * zx, eta * xx - eta * zg + zr - zx, eta * xg + zr - zg, eta, s])
    w = 0; txt = []
    for s in (1.0, .75, .5, .45, .42, .4, .38):
        te = np.log1p([2.0 ** 14, 2.0 ** 18]); y = solve_ivp(rhs, (0, te[-1]), [1, 0, 0, 0, 0, 0, 0, .5], args=(s,), method="LSODA", rtol=1e-10, atol=1e-16, t_eval=te).y; v = y[3] / y[6] ** 2; ex = math.log2(v[1] / v[0]) / 4 + 2; w = max(w, abs(ex - (5 * s - 2) / (3 * s))); txt.append(f"{s:g}: {ex:.4f}")
    print(f"NUM  orthogonal rows, value         exponent of nT^2 E[F(vbar)-F*]/(L Psi) between T = 2^14 and 2^18 at slope s, largest difference with (5s-2)/(3s) {w:.4f}: " + ", ".join(txt), flush=True)
    n = 30; I = np.array([0, 1., 0]); J = np.array([0, 0, 1.]); z = np.zeros((3, 3)); z[0, 0] = 1; u = .5; c0 = .25 + .5 * (1 - 1 / n); S = 0; above = []
    for k in range(300 * n):
        u = biggest(u, n) if k else u; v = np.array([1, -u / n, 0]); x = (v + u * I) / (1 + u); A0 = np.array([v, I, u * v + J]); A1 = np.array([x, x, u * v + J]); z = (1 - 1 / n) * A0 @ z @ A0.T + A1 @ z @ A1.T / n; S += u; T = (k + 1) / n
        if T >= 5 and z[2, 2] / (n * S * S) * (S - c0 * n) > 1: above.append(T)
    print(f"NUM  gv-half, n = 30, against B_K   the mean value exceeds B_K at the passes {above[0]:.2f} to {above[-1]:.2f} only ({len(above)} of {round((above[-1] - above[0]) * n) + 1} visits; T from 5 to 300)", flush=True)
    z0 = .1; rz = math.sqrt(z0); out = {}                                                                 # one flat mode, limit of many rows: mean (e, delta) on this mode, sums (a, b, c) of the variances of (a_i.e, delta_i) over the other modes, W_K
    for lab, ds in (("1/2 + T/2", lambda e: .5), ("largest steps of (G)", lambda e: e / (1 + 2 * e))):
        def f(T, y):
            e, dl, a, b, c, W, eta = y; g = 1 / (1 + eta); D = (rz * e - dl) * g; N = g * g * (a - 2 * b + c) + D * D; A = np.array([[-eta * g, -eta * (1 - g)], [g, -g]]); X = A @ np.array([[a, b], [b, c]]); X = X + X.T
            return [-eta * rz * (dl + D), D, X[0, 0] + N * eta ** 2, X[0, 1] - N * eta, X[1, 1] + N, eta ** 2 * N, ds(eta)]
        out[lab] = solve_ivp(f, (0, 256), [1, 0, 0, 0, 0, 0, .5], method="LSODA", rtol=1e-9, atol=1e-13, t_eval=[64, 256]).y[5]
    print("NUM  border, largest steps          one flat mode 0.1, W_K/|x0-x*|^2 at T = 64, 256: " + "; ".join(f"{k}: {v[0]:.2f}, {v[1]:.2f}" for k, v in out.items()), flush=True)
def s_counts(rng):                                                   # gv-visits, new counts: K1 by its schedule, then nT' = ceil(...)
    w1 = w2 = w3 = 0
    for n in (2, 3, 5, 10, 100, 1000, 10 ** 5):
        K1r = math.ceil(math.log(n) / math.log1p(1 / (2 * n)) - 1e-9); K1l = math.ceil(math.log(4 * n) / math.log1p(1 / (16 * n)) - 1e-9)
        for q in 10.0 ** np.arange(-3, 7, .25):                      # q = R sqrt(nL/eps)
            a = math.ceil(math.sqrt(151.25) * q); b = math.ceil(math.sqrt(408) * q); assert 121 * 1.25 * q * q <= a * a * (1 + 1e-12) and 272 * 1.5 * q * q <= b * b * (1 + 1e-12); c = max(32 * n, math.ceil(math.sqrt(90) * q))
            w1 = max(w1, (n + K1r + a) / (n + (2 * n + 1) * math.log(n) + 2 + 12.3 * q)); w2 = max(w2, (n + K1l + b) / (n + (16 * n + 1) * math.log(4 * n) + 2 + 20.2 * q)); w3 = max(w3, (n + K1r + c) / (33 * n + (2 * n + 1) * math.log(n) + 2 + 9.5 * q))
    line(max(w1, w2, w3) <= 1, "gv-visits, counts", f"n = 2..1e5, R sqrt(nL/eps) = 1e-3..1e7: visits of the proof/stated count <= {w1:.5f} (12.3), {w3:.5f} (9.5), {w2:.5f} (row method, 20.2)")

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "author"):
        rng = np.random.default_rng(20261225)
        check_gap(rng); check_master(rng); check_ls(rng); check_sched(); check_orth(); check_half(rng); check_ls_step(rng); check_ls_run(rng); check_ridge(rng); check_all(rng); check_form(); border(); friction()
    if which in ("all", "referee"):
        print("---- Part II: the referee's own code"); rng = np.random.default_rng(7)
        for f in (t_enum, t_ls_step, t_half, t_relax, t_ls, t_all, t_const, t_huber, t_ridge, t_visits, t_spdhg, t_lower, t_fixed, t_slopes, t_flat60, t_block): f(rng)
    if which in ("all", "second"):
        print("---- Part III: the second reader's own code"); rng = np.random.default_rng(18)
        for f in (s_lower, s_gapd, s_alltimes, s_big, s_pot, s_counts, s_figures): f(rng)
    print(f"{'ALL OK' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}   ({time.time() - T0:.1f} s)")
