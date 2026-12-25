"""Checks of the section "An own step shorter than the drift" (paper/adam/report/theory/r12_fitted.tex and its annex, the last subsection): one line per checked statement, named by its label, about a minute, one process. Standalone: numpy, scipy (sympy for one line).
Notation of the section: drift step eta, own step gamma = theta eta = eta - r/L, u = eta L, a = n eta lambda, cut r. Usage: python3 check_fitted.py [part of a line name]"""
import sys, time, itertools
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm
T0 = time.time(); BAD = []; ONLY = sys.argv[1] if len(sys.argv) > 1 else ""
fit = lambda y: 1 / (1 - np.exp(-y)) - 1 / y
rat = lambda y: (3 + y) / (6 + y)
mxf = lambda y: max(.5, 1 - 1 / y)
fin = lambda y: max(.5, 1 - .6 / y)                                                          # final rule of the method
one = lambda y: 1.
def line(name, ok, text):
    if not ok: BAD.append(name)
    print(f"[{'ok' if ok else 'FAILED'}] {name}: {text}  ({time.time() - T0:.1f} s)", flush=True)

# ---------------------------------------------------------------- a row alone
def alone():
    y = np.exp(np.random.default_rng(0).uniform(-3, 5, 500)); th = fit(y); err = abs((1 - (1 - th) * y) / (1 + th * y) - np.exp(-y)).max()
    line("gf-alone(a)", err < 1e-12, f"the fitted step gives the exact flow of a least-squares row, 500 values of D mu, largest error {err:.1e}")
    g = np.tanh; L = 1.; x0 = 1.3; E = []                                                     # f = log cosh
    for D in (.2, .1, .05):
        gam = fit(D * L) * D; z = x0 - (D - gam) * g(x0); x = z
        for _ in range(60): x = x - (x + gam * g(x) - z) / (1 + gam * (1 - g(x) ** 2))
        E.append(abs(x - np.arcsinh(np.sinh(x0) * np.exp(-D))))                               # flow of x' = -tanh x
    line("gf-alone(b)", 7 < E[0] / E[1] < 9 and 7 < E[1] / E[2] < 9, f"f = log cosh: local error divided by {E[0]/E[1]:.2f}, {E[1]/E[2]:.2f} when D is halved (8 = order two); factor of a row 100 times flatter at D L = 1e6: {(1-(1-fit(1e6))*1e4)/(1+fit(1e6)*1e4):.1e}")
    rng = np.random.default_rng(1); w = -9.
    for _ in range(20000):
        a, D, gam = rng.normal() * 3, np.exp(rng.normal() * 2), np.exp(rng.normal() * 2); b = g(a); w = max(w, ((a - (D - gam) * b) ** 2 - (a + gam * b) ** 2 + D * (2 + 2 * gam - D) * b * b) / (a + gam * b) ** 2)
    line("gf-alone(c)", w < 1e-12, f"20000 random (x, D, gamma), f = log cosh: change of V plus the claimed decrease, largest {w:.1e}")
    ok = True
    for n in (2, 5, 50):
        for u in (.5, 3., 40.):
            for r in ((1 + u / (2 * n)) * .999, (1 + u / (2 * n)) * 1.001):
                if r > u: continue
                m = np.arange(1, 400 * n); p = (1 - 1 / n) ** (m - 1) / n; f = (p * (1 - m * u / n / (1 + u - r)) ** 2).sum(); ok &= (f < 1) == (r < 1 + u / (2 * n))
    y = 5.; D = np.array([1., 2.5, 9.5]); v = (1 - D + fit(y) * y) / (1 + fit(y) * y); line("gf-alone, visits not evenly spaced", np.allclose(v, [.80, .50, -.89], atol=6e-3), f"rule fitted to the mean interval D L = 5, visits after D L = 1, 2.5, 9.5: factors {np.round(v, 2).tolist()}, exact flow {np.round(np.exp(-D), 4).tolist()}")
    X = [max(x / 2 + (1 - n ** -2.) / (24 * x) for x in (.5 + .5 / n, 1.5 - .5 / n)) for n in range(1, 2000)]; U = np.exp(np.linspace(-4, 9, 4000)); mg = min(min(f(v) - 7 / 9 + 1 / v for v in U) for f in (fit, rat, mxf, fin))
    line("gf-alone(d)", ok and max(X) <= 7 / 9 and mg > 0, f"independent draws: border r = 1 + u/(2n) met from both sides; random orders: E D^2/(2 eta E D) at most {max(X):.4f} <= 7/9; least theta - 7/9 + 1/u over the four rules {mg:.3f}")

def unsmoothed():
    """own step eta - r/L on f = full step eta on f^, f = Moreau envelope of parameter r/L of f^: p = x+ - (r/L) g+ is the minimizer of f^(p) + |p - w|^2/(2 eta); f^ computed on a grid from f^(p) = max_x f(x) - |x - p|^2/(2 k)"""
    X = np.linspace(-12, 12, 12001); f = 4 * np.logaddexp(0, X) - 2 * X; G = lambda x: 4 / (1 + np.exp(-x)) - 2; err = 0                  # L = 1
    for r, eta, w in ((1., 3., 2.), (.6, 1.4, -3.), (.9, 8., 5.)):
        g = eta - r; lo, hi = -12., 12.
        for _ in range(80): c = (lo + hi) / 2; lo, hi = (c, hi) if c + g * G(c) < w else (lo, c)
        P = np.linspace(-3, 3, 301); fh = np.array([(f - (X - p) ** 2 / (2 * r)).max() for p in P]); err = max(err, abs(P[np.argmin(fh + (P - w) ** 2 / (2 * eta))] - (lo - r * G(lo))))
    mono = [bool(np.diff(X - r * np.clip(X, -1, 1)).min() >= -1e-12) for r in (.5, 1., 1.05)]                                                # Huber, slope 1 at 0
    line("Border: unsmoothed rows", err < 2.1e-2 and mono == [True, True, False], f"logistic row: minimizer of f^ + |p - w|^2/(2 eta) against x+ - (r/L) g+, gap {err:.1e} (grid 2e-2); f^ convex for r = 0.5, 1, 1.05 (Huber row): {mono}")

# ---------------------------------------------------------------- potentials for convex rows
rng = np.random.default_rng(5)
def scal(kind, t0, w):
    """a scalar convex function of curvature at most 1 (logistic, Huber, one-sided square, square), centred at t0: value and derivative"""
    if kind == 0: f = lambda t: 4 * np.logaddexp(0, t); g = lambda t: 4 / (1 + np.exp(-min(max(t, -500), 500)))
    elif kind == 1: f = lambda t: .5 * t * t if abs(t) <= w else w * abs(t) - .5 * w * w; g = lambda t: min(max(t, -w), w)
    elif kind == 2: f = lambda t: .5 * max(t, 0.) ** 2; g = lambda t: max(t, 0.)
    else: f = lambda t: .5 * t * t; g = lambda t: t
    return (lambda s: f(t0 + s) - f(t0) - g(t0) * s), (lambda s: g(t0 + s) - g(t0))
def prox(gr, k, t):
    lo, hi = min(t, 0) - 1e-12, max(t, 0) + 1e-12
    for _ in range(58):
        c = (lo + hi) / 2
        if c + k * gr(c) > t: hi = c
        else: lo = c
    return (lo + hi) / 2
def ups(e, rho, conj, A, a2, F, r, L, h, c, aA, aB):
    """the function Upsilon of the section; returns it with q, bar d and sum |d_i|^2"""
    n = len(A); D = A.T @ rho / n; q = e - n * r / L * D; z = q + h * D; Fc = 0
    for i in range(n): t = A[i] @ z; k = c * a2[i]; p = prox(F[i][1], k, t) if k > 0 else t; Fc += (F[i][0](p) + ((p - t) ** 2 / (2 * k) if k > 0 else 0)) / n
    return q @ q + 2 * n * r / L * (aA * (conj.mean() - q @ D - h / 2 * D @ D) + aB * Fc), q, D, (rho ** 2 * a2).sum()
def state():
    n = rng.integers(2, 6); d = rng.integers(1, n + 2); A = rng.standard_normal((n, d)) if rng.random() < .5 else np.eye(max(n, d))[:n, :d] + .3 * rng.random() * rng.standard_normal((n, d)); a2 = (A ** 2).sum(1)
    F = [scal(k, rng.normal() * 2, np.exp(rng.normal())) for k in (rng.integers(0, 4, n) if rng.random() < .7 else np.full(n, 3))]; s0 = rng.standard_normal(n) * np.exp(rng.normal() * 2)
    rho = np.array([F[i][1](s0[i]) for i in range(n)]); return n, A, a2, a2.max(), F, rng.standard_normal(d) * np.exp(rng.normal() * 2), rho, np.array([rho[i] * s0[i] - F[i][0](s0[i]) for i in range(n)])
def visits(n, A, a2, F, e, rho, conj, eta, g):
    D = A.T @ rho / n
    for j in range(n):
        v = e - eta * D; s = prox(F[j][1], g * a2[j], A[j] @ v + g * a2[j] * rho[j]); r2 = rho.copy(); r2[j] = F[j][1](s); c2 = conj.copy(); c2[j] = r2[j] * s - F[j][0](s); yield j, v - g * (r2[j] - rho[j]) * A[j], r2, c2
def const(over=1.):
    n, A, a2, L, F, e, rho, conj = state(); u = np.exp(rng.uniform(-2, 4)); lo = max(0., 1 - over / u); th = max(lo + (1 - lo) * rng.choice([0, 0, rng.random(), 1.]), 1e-3); eta = u / L; g = th * eta; r = (1 - th) * u
    om = (eta ** 2 - r / L * (eta + r * g) / (1 + 2 * g * L)) / th; f = lambda e, rho, conj: ups(e, rho, conj, A, a2, F, r, L, n * eta, 2 * g, 1 / th, 1 + 1 / th)
    P0, q, D, S = f(e, rho, conj); P0 += om * S; P1 = mh = 0
    for j, e2, r2, c2 in visits(n, A, a2, F, e, rho, conj, eta, g): x = f(e2, r2, c2); P1 += (x[0] + om * x[3]) / n; mh += r2[j] ** 2 * a2[j] / n
    return (P1 - P0 + eta ** 2 * D @ D + 2 * (1 - r) * eta / L * mh) / abs(P0), (P0 - q @ q - n * n * r * eta / (th * L) * D @ D - th * eta ** 2 * S) / abs(P0), (P1 - P0) / abs(P0)
def grow(over=0., fix=None):
    n, A, a2, L, F, e, rho, conj = state(); r = rng.random(); u0 = r + np.exp(rng.uniform(-3, 2)); s = min(1 - r, (2 * (1 - r) * (u0 + r) - r * (1 - 2 * r) ** 2 / (2 * (u0 - r))) / (2 * u0 + 2 - r))
    if fix is None and (s <= 0 or u0 <= s + s / n or u0 < .5 + s / n): return grow(over)
    s = s * rng.choice([1., rng.random()]) + over
    if fix: r, s, u0 = fix; s += over
    eta = u0 * np.exp(rng.exponential() * rng.choice([0, 1.])) / L; kap = r + 2 * (1 - r) * u0 - s * (2 * u0 + 2 - r)
    def f(e, rho, conj, y): x = ups(e, rho, conj, A, a2, F, r, L, n * y, 2 * y - 1 / L, 1., 2 * y * L / (y * L - s)); return (x[0] + (y * y + (2 - r) * y / L - kap / L ** 2) * x[3],) + x[1:]
    old = eta - s / (n * L); P0, q, D, S = f(e, rho, conj, old); P1 = sum(f(e2, r2, c2, eta)[0] for j, e2, r2, c2 in visits(n, A, a2, F, e, rho, conj, eta, eta - r / L)) / n
    return (P1 - P0 + (eta ** 2 + n * r * s / L ** 2) * D @ D) / abs(P0), (P0 - q @ q - n * n * r * old / L * D @ D - old ** 2 * S) / abs(P0), (P1 - P0) / abs(P0)
def potentials():
    for nm, f, bad, N in (("gf-const (constant step)", const, 1.3, 150), ("gf-grow (growing step)", grow, .5, 130)):
        R = np.array([f() for _ in range(N)]); Q = np.array([f(bad) for _ in range(N)])
        line(nm, R[:, 0].max() < 1e-10 and R[:, 1].min() > -1e-10, f"{N} random states of convex rows (exact mean over the row): largest (E Phi+ - Phi + claimed decrease)/Phi {R[:,0].max():.1e}, least (Phi - lower bound)/Phi {R[:,1].min():.1e}; beyond the condition Phi grows in {100*(Q[:,2]>1e-9).mean():.0f} % of the states, by up to {Q[:,2].max():.2g}")
def finalrule():
    """cut 3/5, slope 1/3: start condition, potential from its root on, explicit value of Phi_0 for a table of zeros (then sum d_i = 0)"""
    r, s = .6, 1 / 3; root = (5 + 85 ** .5) / 20; c = lambda u: 2 * (1 - r) * (u + r) - r * (1 - 2 * r) ** 2 / (2 * (u - r)) - s * (2 * u + 2 - r)
    R = np.array([grow(0., (r, s, root)) for _ in range(120)])
    line("gf-rule, final rule", abs(c(root)) < 1e-12 and c(root - 1e-3) < 0 < c(root + 1e-3) and R[:, 0].max() < 1e-10 and R[:, 1].min() > -1e-10, f"start condition vanishes at u0 = {root:.4f}; from there, 120 random states of convex rows: largest (E Phi+ - Phi + claimed decrease)/Phi {R[:,0].max():.1e}, least (Phi - lower bound)/Phi {R[:,1].min():.1e}")
    w = -9.; small = False
    for _ in range(150):
        n, A, a2, L, F, e, rho, conj = state(); d = A.shape[1]
        if n <= d: continue
        rho = np.linalg.svd(A.T)[2][d:].T @ rng.standard_normal(n - d) * np.exp(rng.normal())                                   # sum rho_i a_i = 0
        f0 = [scal(3, 0., 1.) if rng.random() < .5 or abs(x) > .9 * W else scal(1, 0., W) for x, W in zip(rho, np.exp(rng.normal(size=n) + 1))]; conj = rho ** 2 / 2   # square or Huber row, minimum value 0
        r = .95 * rng.random(); s = (1 - r) * rng.random(); u0 = max(r, .5 + s / n, s + s / n) + np.exp(rng.uniform(-3, 2)); kap = r + 2 * (1 - r) * u0 - s * (2 * u0 + 2 - r); y = (u0 - s / n) / L; om = y * y + (2 - r) * y / L - kap / L ** 2
        x = ups(e, rho, conj, A, a2, f0, r, L, n * y, 2 * y - 1 / L, 1., 2 * y * L / (y * L - s)); F0 = np.mean([f0[i][0](A[i] @ e) for i in range(n)]); b = e @ e + n * r / (u0 - s - s / n) * min(e @ e, 4 * y * F0) + 2 * r / L * conj.sum() + om * x[3]; small = small or 4 * y * F0 < e @ e; w = max(w, (x[0] + om * x[3] - b) / b)
    line("gf-rule, table of zeros", w < 1e-10 and small, f"random convex rows with sum d_i = 0: largest (Phi_0 - bound)/bound {w:.1e}")
def unequal():
    """rows of unequal curvature: slope seen by a row, potential for own cuts and any probabilities, exponents with many other rows (Poisson visits), paths on orthogonal rows"""
    R = np.random.default_rng(21); c = np.exp(R.uniform(-9, 5, 2000)); T = np.exp(R.uniform(0, 7, 2000)); v = lambda T: 1 / (2 * T) + np.sqrt(1 / (4 * T * T) + c); s = 1 / 3; u = lambda T: s * T * c / v(T); h = 1e-5 * T; g = (u(T + h) - u(T - h)) / (2 * h) / v(T)
    line("gf-own, slope seen by a row", max(abs(u(T) - s * (T * v(T) - 1)).max() / u(T).max(), abs(g - s * (1 - 1 / (2 * T * v(T) - 1))).max()) < 1e-6 and g.max() <= s + 1e-7, f"2000 pairs (L_i/mean, pass): u_i = s (T v_i - 1), growth per visit s (1 - 1/(2 T v_i - 1)), largest {g.max():.4f} for s = 1/3")
    c = np.exp(R.uniform(-12, np.log(2500), 4000)); T = np.exp(R.uniform(0, 7, 4000)); o = R.random(4000); V = lambda T: np.clip(1 / (2 * T) + np.sqrt(1 / (4 * T * T) + c), .25, 50); U = lambda T: s * (T - o) * c / V(T); h = 1e-6 * T; g2 = (U(T + h) - U(T - h)) / (2 * h) / V(T); b = s * 1e4 / 50 ** 2
    line("gf-own, slope with the clip", g2.max() <= s + 1e-7 and b > s, f"visits clipped to [1/4, 50], step s (T - c), 0 <= c < 1, curvature up to 2500 times the mean, 4000 cases: largest growth per visit {g2.max():.4f}; at 10000 times the mean {b:.2f} > s")
    Om = lambda u, r, s: u * u + (1 - r + s) * u - r + .5 * s * (1 - r + s); W = [-9., 9.]; bad = 0; N = 1500
    for k in range(2 * N):
        n, d = R.integers(1, 7), R.integers(1, 5); A = R.normal(size=(n, d)) * 10 ** R.uniform(-2, 2, (n, 1))
        if k % 2: A = np.outer(10 ** R.uniform(-2, 2, n), R.normal(size=d)) + 10 ** R.uniform(-3, 0) * A
        L = (A * A).sum(1); p = np.maximum(R.dirichlet(np.ones(n) * R.choice([.3, 1, 5])), 1e-4); p /= p.sum(); s = R.uniform(0, .95, n) * (R.random() < .7); r = R.uniform(0, 1, n) * (1 - s) / 2 * .98
        u0 = (2 * r * (1 - r) + .5 * s * (1 - r + s)) / (1 - 2 * r - s) * (1 + R.exponential(1, n) * (R.random() < .7)) + 1e-9; tau = (u0 * p / L).max(); u = tau * L / p
        if k >= N: r = np.minimum(r + .4, .999 * u)
        o = np.maximum(u - s * p * R.random(n) ** (R.random() < .5), 0); gam = tau / p - r / L; e = R.normal(size=d) * 10 ** R.uniform(-2, 2); rho = R.normal(size=n) * 10 ** R.uniform(-2, 2, n); D = A.T @ rho
        V = e @ e + (Om(o, r, s) * rho ** 2 / L).sum(); w = Om(u, r, s) / L; x = e - tau * D; sg = (A @ x - rho) / (1 + gam * L); E = x[None] - (gam * sg)[:, None] * A
        ch = (p @ ((E * E).sum(1) + (w * rho ** 2).sum() + w * ((rho + sg) ** 2 - rho ** 2)) - V + tau ** 2 * D @ D) / V
        if k < N: W = [max(W[0], ch), min(W[1], (V - e @ e - ((o / L) ** 2 * L * rho ** 2).sum()) / V)]
        else: bad += ch > 1e-9
    line("gf-own, potential", W[0] < 1e-12 and W[1] > -1e-12, f"{N} random least-squares states, unequal curvatures, cuts, slopes, probabilities (exact mean): largest (E V+ - V + tau^2 |D|^2)/V {W[0]:.1e}, least (V - lower bound)/V {W[1]:.1e}; cut larger by 0.4: V grows in {100 * bad / N:.0f} % of the states")
    def expo(A, r, s, T):
        n, d = A.shape; m = n + d; L = (A * A).sum(1); v = 1 / (2 * T) + np.sqrt(1 / (4 * T * T) + L); y = s * T / v; g = np.maximum(y / 2, y - r / L); c = 1 / (1 + g * L); I = np.eye(m); K = np.zeros((m, m)); K[:d, d:] = -(v[:, None] * A).T; K[range(d, m), range(d, m)] = (1 + 1 / (2 * v * T - 1)) / T; S = np.kron(K, I) + np.kron(I, K)
        for i in range(n): J = I.copy(); J[:d, :d] -= c[i] * g[i] * np.outer(A[i], A[i]); J[:d, d + i] += c[i] * g[i] / y[i] * A[i]; J[d + i, :d] = y[i] * c[i] * A[i]; J[d + i, d + i] = 1 - c[i]; S += v[i] * (np.kron(J, J) - np.eye(m * m))
        return T * np.linalg.eigvals(S).real.max(), (y * L).min()
    O = np.diag([.4, 1., 2.]); E = [(expo(O, r, s, 1e4)[0], 2 / 3 * (1 - (1 - r) / s), r, s) for r, s in ((.6, 1 / 3), (.75, .25), (1., 1 / 3), (.6, .5), (0., .5))]; b = -9.; k = 0
    while k < 400:
        A = R.normal(size=(2, 2)) if k % 2 else np.eye(2) + 10 ** R.uniform(-3, 0) * R.normal(size=(2, 2)); A /= np.sqrt((A ** 2).sum(1))[:, None]
        if np.linalg.svd(A, compute_uv=False).min() < .3: continue
        k += 1; x, y = expo(A * 10 ** R.uniform(-1.5, 1.5, (2, 1)), .6, 1 / 3, 1e4); b = max(b, x if y > 100 else -9.)
    line("gf-own, exponents", max(abs(x[0] - x[1]) for x in E) < .01 and b < -.12, "orthogonal rows of curvature .16, 1, 4, measured / predicted: " + ", ".join(f"r={r:.2f} s={s:.2f}: {x:.3f}/{q:.3f}" for x, q, r, s in E) + f"; 400 random pairs of correlated rows, final rule: largest {b:.3f}")
    u = np.exp(R.uniform(-4, 9, 4000)); w = -9.
    for f in (fit, mxf, fin):
        th = np.array([f(x) for x in u]); D = 2 * u * R.random(4000) ** .3; w = max(w, (abs(1 - D + th * u) / (1 + th * u)).max())
    line("Orthogonal rows, any path", w <= 1, f"4000 steps, drift since the last visit at most twice the present step, fitted, maximum and final rule: largest factor {w:.6f}")
def algebra():
    try: import sympy as sp
    except ImportError: return print("[skipped] algebra: sympy not installed")
    eta, r, A, c, s, n, x, d, y, u0 = sp.symbols("eta r A c s n x d y u0", positive=True); g = eta - r; mu = (eta + A * r) / g; N = A * (c + 1) - (1 + A) * eta; Z = []
    Z += [(A + mu) * g - (1 + A) * eta, A * (eta - s / 2) - A * eta + A * s / 2]; D = x - d
    form = eta * (2 * r - eta) * x**2 - 2 * r * eta * d * x + eta**2 * d**2 + 2 * r * A * (-g * D * (x - y) - c * y * (y - d) - (x - y)**2 / 2 - (y - d)**2 / 2 + eta / 2 * D**2) + 2 * r * mu * (-g * D * (x - y) + c * y * (x - y) - (x - y)**2) - 2 * eta * x**2
    a3 = 2 * r * (A + mu) * (c + 1); N2 = 2 * r * N; N1 = 2 * r * (A + mu) * (c + 2) - N2; t = eta**2 + r * A * (eta - 1); p = t + 2 * eta * (eta + A * r) / g; Z.append(form - (-p * x**2 + t * d**2 - a3 * y**2 + (N1 * x + N2 * d) * y))
    Q = t + r * N * (c + 2) / (2 * (c + 1)); P = Q + 2 * eta * (eta + A * r) / g - r * (1 + A) * eta * (c + 2)**2 / (2 * g * (c + 1)); k = (c + 2) / (4 * (c + 1)); Z += [P - p + N1 * k, Q - t - N2 * k]
    f = {A: eta / g, c: 2 * g}; om = eta / g * (eta**2 - r * (eta + r * g) / (1 + 2 * g)); Z += [(P - Q).subs(f) - 2 * eta * (1 - r) * (1 + 2 * g + r) / (1 + 2 * g), Q.subs(f) - om, om + r * eta * (1 - 2 * eta) / (eta + g) - eta * g - eta * (r * (1 - r) + r**3 + 2 * g * r * (1 + 2 * g + r)) / ((eta + g) * (1 + 2 * g))]
    f = {A: 1, c: 2 * eta - 1}; O = lambda v: v**2 + (2 - r) * v - r - 2 * (1 - r) * u0 + s * (2 * u0 + 2 - r); G = lambda v: 2 * (1 - r) * (v + r) - r * (1 - 2 * r)**2 / (2 * (eta - r))
    Z += [P.subs(f) - Q.subs(f) - G(eta), O(eta) - Q.subs(f) - n * (O(eta) - O(eta - s / n)) - 2 * (1 - r - s) * (eta - u0) - s**2 / n, P.subs(f) - O(eta) - G(u0) + s * (2 * u0 + 2 - r), O(eta) + r * (1 + s - eta) - eta**2 - 2 * (1 - r) * (eta - u0) - 2 * s * (1 + u0)]
    u, R, H = sp.symbols("u R H", positive=True); th = 1 - r / u; O2 = lambda v: v**2 + (1 - r + s) * v - r + s * (1 - r + s) / 2; m = (1 - r - s) * u - r * (1 - r) - s * (1 - r + s) / 2
    Z += [u * (2 * H * ((1 - th) * R + th * H) + (u - r) * (H - R) * (2 * R + th * (H - R))) - O2(u) * (H**2 - R**2) - s * sp.diff(O2(u), u) * R**2 - m * (R**2 + H**2) - 2 * r * (1 + u - r) * R * H, m - r * (1 + u - r) - (1 - 2 * r - s) * u + 2 * r * (1 - r) + s * (1 - r + s) / 2]
    a, t, ep = sp.symbols("a t ep", positive=True); t1 = t - ep / 2; t2 = t + ep / 2                      # signs of the two potentials of the annex; the half step in the condition of gf-own
    Z += [a * (1 - t * (1 - ep * a / 2) - ep * (1 + t1 * a)) + 1 + t1 * a - (1 - ep * a / 2)**2 - a * (1 - ep / 2 * (1 + t1 * a)), a * (1 + t * u - t - t * ep * a / 2) + 1 + t2 * a - (1 + ep * a / 2)**2 - a * (1 + t * u - ep / 2 * (1 + t2 * a))]
    Z += [((1 - 2 * r - s) * u - 2 * r * (1 - r)).subs(r, u / 2) + u**2 / 2 + s * u]
    H = {A: 1, c: 2 * eta - 1, r: eta / 2}; W2 = lambda v: -v**2 / 2 + sp.Rational(7, 2) * v - sp.Rational(1, 2); de = sp.symbols("de", positive=True); gp = lambda v: 4 * v - 2 * v**2 - sp.Rational(1, 2) - s * (sp.Rational(7, 2) - v + s / n)      # gf-half
    Z += [P.subs(H) - W2(eta), (P - Q).subs(H) - (4 * eta - 2 * eta**2 - sp.Rational(1, 2)), gp(sp.Rational(1, 2) + s / n) - (1 + 2 * s / n - 2 * s**2 / n**2 - 3 * s)]
    H0 = {A: 1, c: 0, r: eta / 2}; f6 = {A: 1, c: 2 * eta - 1, r: sp.Rational(3, 5)}; Z += [Q.subs(H0) - eta**2 / 2, (P - Q).subs(H0) - 2 * eta, P.subs(f6) - (eta**2 + sp.Rational(3, 5) * (eta - 1) + sp.Rational(4, 5) * (eta + sp.Rational(3, 5)) - sp.Rational(3, 250) / (eta - sp.Rational(3, 5)))]
    z = [sp.simplify(v) for v in Z]; line("gf-one, gf-const, gf-grow, gf-half, gf-own, gf-lev: algebra", all(v == 0 for v in z), f"{len(z)} identities of the proofs simplified to zero by symbolic computation")
    ok = [(.75, .25, 2.25), (.7, .25, 1.), (.5, .25, 1.)]; v = [2 * (1 - r) * (u + r) - r * (1 - 2 * r) ** 2 / (2 * (u - r)) - s * (2 * u + 2 - r) for r, s, u in ok]; line("gf-grow, examples", min(v) > -1e-12, f"slack of the condition at (cut, slope, start) = {ok}: {np.round(v, 4).tolist()}")
def border():
    def expo(r, s, u0=3., T1=1000., T2=4000.):
        def f(T, M):
            u = u0 + s * T; g = u - r; a, b, c = M[0], M[1] / u, M[2] / u ** 2; new = (a + 2 * g * b + g * g * c) / (1 + g) ** 2; return [-2 * M[1] + new - a, u * (new - b - u * c) + s * b, u * u * (new - c) + 2 * u * s * c]
        o = solve_ivp(f, (0, T2), [1., 0., 0.], rtol=1e-8, atol=1e-30, t_eval=[T1, T2]); return np.log(o.y[0, 1] / o.y[0, 0]) / np.log((u0 + s * T2) / (u0 + s * T1))
    P = [(0., .5), (0., 1.), (.25, .5), (.5, .25), (.5, .5), (.6, 1 / 3), (.6, .5), (.75, .25), (.75, .5), (1., .25), (1., 1 / 3), (1., 1.)]; E = [(expo(r, s), 2 / 3 * (1 - (1 - r) / s)) for r, s in P]
    line("gf-border(b)", max(abs(x - y) for x, y in E) < .02, "exponent of the mean square distance on orthogonal rows, measured / predicted: " + ", ".join(f"r={r:.2g} s={s:.2g}: {x:.3f}/{y:.3f}" for (r, s), (x, y) in zip(P, E)) + f"; largest gap {max(abs(x - y) for x, y in E):.4f}")

# ---------------------------------------------------------------- a direction shared by many rows
def roots(a, th):
    d = np.sqrt(complex((a * th) ** 2 / 4 - a)); r1, r2 = -a * th / 2 + d, -a * th / 2 - d; s = (np.exp(r1) - np.exp(r2)) / (r1 - r2) if abs(d) > 1e-8 else np.exp(r1); t = (np.exp(r1) + np.exp(r2) - s).real; q = np.sqrt(complex(t * t / 4 - (np.exp(r1 + r2) - s).real)); return t / 2 + q, t / 2 - q
rad = lambda a, th: max(abs(np.array(roots(a, th))))
def shared():
    R = np.random.default_rng(3); d = 3; h, th = 2.5, .6; out = []
    for n in (50, 200, 800):
        A = R.standard_normal((n, d)); A /= np.sqrt((A ** 2).sum(1)).max(); b = R.standard_normal(n); e0 = R.standard_normal(d); H = A.T @ A / n; D0 = A.T @ b / n; M = np.zeros((2 * d + 1, 2 * d + 1)); M[:d, :d] = -h * th * H; M[:d, d:2 * d] = -h * np.eye(d); M[:d, -1] = h * th * D0; M[d:2 * d, :d] = H; M[d:2 * d, -1] = -D0
        lim = expm(M) @ np.r_[e0, D0, 1.]; m = 400; e = np.tile(e0, (m, 1)); D = np.tile(D0, (m, 1)); pi = np.argsort(R.random((m, n)), 1); eta = h / n; a2 = (A ** 2).sum(1)
        for k in range(n): j = pi[:, k]; v = e - eta * D; dr = ((A[j] * v).sum(1) - b[j]) / (1 + th * eta * a2[j]); e = v - th * eta * dr[:, None] * A[j]; D = D + dr[:, None] * A[j] / n
        out.append(n * (((e - lim[:d]) ** 2).sum(1) + ((D - lim[d:-1]) ** 2).sum(1)).mean() / (e0 @ e0 + (b ** 2).mean()))
    line("gf-pass(a)", max(out) < 10 * min(out) and max(out) < 5, f"n x mean square distance to the limit after a pass, n = 50, 200, 800 (400 random orders): {np.round(out, 3).tolist()} (bounded)")
    def mean(a, th, n):                                                                       # n equal rows: exact mean of a pass, matrix on (w, m)
        M = np.zeros((2, 2)); g = th * a / n
        for c in range(2):
            w, m = float(c == 0), float(c == 1); J = m
            for k in range(n): v = w - a / n * J; x = (v + g * m) / (1 + g); w = v - g * (x - m); J += (x - m) / n
            M[:, c] = w, J
        return max(abs(np.linalg.eigvals(M)))
    E = [[n * (mean(a, th, n) - rad(a, th)) for n in (200, 400, 800)] for a, th in ((.5, 1.), (3., .5), (30., .5), (100., .75))]
    line("gf-pass(b)", all(abs(e[2] - e[1]) < .1 * abs(e[2]) + 1e-3 for e in E), "n x (exact largest modulus with n equal rows - closed form), n = 200, 400, 800: " + "; ".join(str(np.round(e, 3).tolist()) for e in E) + " (error of order 1/n)")
    A = np.exp(np.linspace(np.log(1e-3), np.log(1e6), 3000)); w = [roots(a, th) for th in np.linspace(.5, 1, 21) for a in A]
    line("gf-pass(c)", all(abs(x.imag) + abs(y.imag) == 0 and 0 < x.real < 1 and -1 < y.real < 0 for x, y in w if x.real < 1 - 1e-13), f"theta = 0.5 to 1, a = 1e-3 to 1e6 ({len(w)} points): two real eigenvalues of opposite signs, least one {min(y.real for x, y in w):.3f}")
    c = [(-np.log(roots(1e-3, th)[0].real) - 1e-3) / 1e-6 for th in (.5, .75, 1.)]; b = [-np.log(rad(1e7, th)) for th in (.5, .75, 1.)]; sl = [-max(np.roots([1, 1 + th * 1e-3, 1e-3]).real) for th in (.5, 1.)]
    n, lam = 20000, []
    for a, th in ((2., .5), (5., .75)):
        ep = 1 / n; V = np.array([[1., -ep * a], [0, 1.]]); X = np.array([[1 - th * ep * a, th * ep * a], [ep, 1 - ep]]) @ V; lam.append(abs(n * np.log(max(abs(np.linalg.eigvals(X)))) - max(np.roots([1, 1 + th * a, a]).real)))
    line("gf-pass(d), (e)", max(abs(x - 7 / 12 + t) for x, t in zip(c, (.5, .75, 1.))) < 2e-3 and max(abs(x * t - 1) for x, t in zip(b, (.5, .75, 1.))) < 1e-3 and max(abs((x - 1e-3) / 1e-6 - 1 + t) for x, t in zip(sl, (.5, 1.))) < 5e-3 and max(lam) < 1e-3,
         f"second-order coefficient {np.round(c, 4).tolist()} (7/12 - theta); decay at a = 1e7: {np.round(b, 3).tolist()} (1/theta); independent draws: slow root to {max(lam):.0e}")
    tab = {.5: "0.101 0.306 0.991 1.022 0.767 0.730 0.895 1.440 1.925 1.962", .75: "0.098 0.281 0.729 0.938 0.905 1.007 1.219 1.254 1.297 1.321", 1.: "0.096 0.260 0.594 0.769 0.839 0.876 0.913 0.943 0.978 0.993"}; a = (.1, .3, 1, 2, 3, 4, 6, 10, 30, 100)
    ok = all(" ".join(f"{-np.log(rad(x, th)):.3f}" for x in a) == v for th, v in tab.items()); G = np.exp(np.linspace(np.log(.01), np.log(1e4), 6000)); f = lambda th: np.array([rad(x, th) - rad(x, 1.) for x in G]); d = f(.5); k = G[d > 0]
    line("Annex, table of decays", ok and max(f(.75)) < 0, f"the 30 numbers of the table; theta = 1/2 slower than theta = 1 for a in [{k.min():.2f}, {k.max():.2f}]; theta = 3/4 faster at all 6000 points of [0.01, 1e4]")

def beyond_pass():
    A = np.exp(np.linspace(np.log(1e-2), np.log(1e4), 6000)); lo, hi = .01, .5
    for _ in range(14): c = (lo + hi) / 2; lo, hi = (lo, c) if max(rad(a, c) for a in A) < 1 else (c, hi)
    line("gf-pass, one half is not a border", .09 < hi < .11, f"least theta for which the closed form is stable at 6000 values of a in [1e-2, 1e4]: {hi:.3f}")
    a, th = 3., .5; f = lambda l: l * l - a * (((np.exp(l) - 1) / l) ** 2 - 1) * (1 - th * l); Z = set()                         # w = exp(-l t); ages of the stored gradients: triangle on [0, 2]
    for x in np.linspace(-1, 4, 26):
        for y in np.linspace(0, 12, 49):
            l = complex(x, y + 1e-3)
            for _ in range(60):
                h = 1e-6; g = (f(l + h) - f(l - h)) / (2 * h)
                if g == 0 or abs(l) > 60: break
                l -= f(l) / g
            if abs(l) < 60 and abs(l) > 1e-3 and abs(f(l)) < 1e-8: Z.add((round(float(l.real), 3), round(float(abs(l.imag)), 3)))
    Z = sorted(Z); real = [z[0] for z in Z if z[1] == 0]; line("Annex, delay equation", Z[0] == (1.285, 3.263) and abs(-np.log(rad(a, th)) - .767) < 1e-3, f"a = 3, theta = 1/2: slowest roots of the delay equation (decay per pass, frequency) {Z[:3]}, real roots {real[:3]}; decay of the exact limit of a pass {-np.log(rad(a, th)):.3f}")

# ---------------------------------------------------------------- least-squares rows of equal curvature: exact identities
def leverage():
    R = np.random.default_rng(7); W = [0, 0]; low = [9, 9]
    for ex in (0, 1):
        for _ in range(250):
            n = R.integers(2, 7); d = R.integers(1, 6); A = R.standard_normal((n, d)); L = np.exp(R.normal()); A *= np.sqrt(L / (A ** 2).sum(1))[:, None]; ep = 1 / n; eta = R.uniform(.05, 1.5) / L if ex else np.exp(R.normal() * 2) / L; th = R.uniform(ep, 1.) if ex else R.uniform(ep / 2, 1.2); u = eta * L; H = A.T @ A / n; lam, V = np.linalg.eigh(H); I = np.eye(d)
            K = np.linalg.inv(I + (th + (-ep if ex else ep) / 2) * n * eta * H); g = th * eta; ch = 1. if ex else 1 / (1 + th * u)
            def w(e, r):
                D = A.T @ r / n
                if not ex: return (r ** 2).mean() + e @ H @ K @ e - 2 * e @ K @ (I + eta / 2 * H) @ D + n * eta * D @ K @ ((1 + th * u - th) * I - th * eta / 2 * H) @ D
                return (r ** 2).mean() + e @ H @ K @ e - 2 * e @ K @ (I - eta / 2 * H) @ D + n * eta * D @ (K @ (I - th * (I - eta / 2 * H)) - ep * I) @ D
            e = R.standard_normal(d); r = R.standard_normal(n); D = A.T @ r / n; v = e - eta * D; W0 = w(e, r); W1 = loss = 0
            for j in range(n):
                s = A[j] @ (e if ex else v); t = s - r[j]; r2 = r.copy(); r2[j] += ch * t; W1 += w(v - g * ch * t * A[j], r2) / n; l = eta * A[j] @ K @ A[j]; loss += ch * (1 - l - ((th - ep) * u if ex else 0)) * t * t / n ** 2
            W[ex] = max(W[ex], abs(W1 - W0 + loss) / abs(W0)); low[ex] = min(low[ex], W0 / ((r ** 2).mean() + e @ H @ e))
    line("Annex, gf-lev, implicit and explicit", max(W) < 1e-12 and min(low) > 0, f"250 random data sets each: largest relative error of the identity {W[0]:.1e} (implicit), {W[1]:.1e} (explicit); least W/(Sigma + e'He) {low[0]:.1e}, {low[1]:.1e}")
    x = [((np.sqrt(1 + 4 * t * t) - 1) / (2 * t * t) if t else 1.) for t in (0., .5, 1.)]; line("Annex, gf-lev, explicit border", abs(x[1] - .828) < 1e-3 and abs(x[2] - .618) < 1e-3, f"theta^2 u^2 + u = 1 at theta = 0, 1/2, 1: u = {np.round(x, 3).tolist()}")

# ---------------------------------------------------------------- tests asked by the review: all states of quadratic rows at once
def quadr(M):
    """rows f_i = x'M_i x/2, 0 <= M_i <= 1 (L = 1); state X = (e, y_1..y_n), d_i = M_i y_i. Returns Phi(eta, r, om, h, c, A, B) as a matrix and the maps of the visits"""
    n, d = M.shape[:2]; N = d * (n + 1); I = np.eye(N); E = I[:d]; Y = I[d:].reshape(n, d, N); G = M @ Y; D = G.mean(0); S = sum(y.T @ g for y, g in zip(Y, G)) / (2 * n); T = sum(g.T @ g for g in G)
    def Phi(r, om, h, c, A, B):
        q = E - n * r * D; z = q + h * D; F = z.T @ sum(m @ np.linalg.inv(np.eye(d) + c * m) for m in M) @ z / (2 * n); P = q.T @ q + 2 * n * r * (A * (S - q.T @ D - h / 2 * D.T @ D) + B * F) + om * T; return (P + P.T) / 2
    def maps(eta, g):
        out = []
        for j in range(n): J = I.copy(); J[:d] = np.linalg.solve(np.eye(d) + g * M[j], E - eta * D + g * G[j]); J[d * (j + 1):d * (j + 2)] = J[:d]; out.append(J)
        return out
    return Phi, maps, D
def top(Q, P):
    w, V = np.linalg.eigh(P); k = w > 1e-11 * w[-1]; V = V[:, k] / np.sqrt(w[k]); return np.linalg.eigvalsh(V.T @ (Q + Q.T) / 2 @ V)[-1], w[0] / w[-1]
def rows(R):
    n, d = int(R.integers(2, 4)), int(R.integers(1, 3)); M = np.zeros((n, d, d)); k = R.integers(0, 3)
    for i in range(n):
        Q = np.linalg.qr(R.standard_normal((d, d)))[0]; M[i] = Q @ np.diag(np.r_[1, R.random(d - 1) * (k == 1)]) @ Q.T if k < 2 else np.eye(d) * (1. if R.random() < .7 else R.random())
    return M
def review(NR=600):
    R = np.random.default_rng(31); W = [-9., -9.]; gc = lambda r, u: ((u * u - r * (u + r * (u - r)) / (1 + 2 * (u - r))) * u / (u - r), 2 * (u - r), u / (u - r), 1 + u / (u - r))
    for _ in range(NR):
        M = rows(R); n = len(M); u = np.exp(R.uniform(-2, 4)); r = min(1., u * R.random()) if R.random() < .5 else min(1., .999 * u); om, c, A, B = gc(r, u); Phi, maps, D = quadr(M); P = Phi(r, om, n * u, c, A, B); W[0] = max(W[0], top(sum(J.T @ P @ J for J in maps(u, u - r)) / n - P + u * u * D.T @ D, P)[0])
        r = R.random(); u0 = max(r, .5) + np.exp(R.uniform(-2, 2)); s = min(1 - r, (2 * (1 - r) * (u0 + r) - r * (1 - 2 * r) ** 2 / (2 * (u0 - r))) / (2 * u0 + 2 - r))
        if s <= 0 or u0 <= s + s / n or u0 < .5 + s / n: continue
        f = lambda y: Phi(r, y * y + (2 - r) * y - r - 2 * (1 - r) * u0 + s * (2 * u0 + 2 - r), n * y, 2 * y - 1, 1., 2 * y / (y - s)); y = u0 * np.exp(R.exponential() * R.choice([0, 1.])); P = f(y - s / n); W[1] = max(W[1], top(sum(J.T @ f(y) @ J for J in maps(y, y - r)) / n - P + (y * y + n * r * s) * D.T @ D, P)[0])
    line("gf-const, gf-grow, all states at once", max(W) < 1e-9, f"{NR} sets of quadratic rows, hypotheses often at their border: largest eigenvalue of (E Phi+ - Phi + eta^2 |bar d|^2) relative to Phi {W[0]:.1e} (constant step), {W[1]:.1e} (growing step, largest slope)")
    b = (-9., None); w = 0.; cnt = 0
    for _ in range(NR):
        M = rows(R); n = len(M); u = np.exp(R.uniform(.3, 4)); r = 1 + u / (2 * n) * R.random() * .99
        if r > .98 * u: continue
        om, c, A, B = gc(r, u); Phi, maps, D = quadr(M); P = Phi(r, om, n * u, c, A, B); J = maps(u, u - r); v, low = top(sum(j.T @ P @ j for j in J) / n - P, P)
        if low < -1e-9: continue
        cnt += 1
        if v > 1e-9 and np.linalg.eigvalsh(M.sum(0))[0] > .05:
            x = np.linalg.eigvalsh(P); V = np.linalg.eigh(P)[1][:, x > 1e-11 * x[-1]]; K = [V.T @ j @ V for j in J]; f = max(abs(np.linalg.eigvals(sum(np.kron(k, k) for k in K) / n))); w = max(w, f)
            if v > b[0]: b = (v, (n, round(float(u), 1), round(float(r), 1)), round(float(f), 3))
    line("gf-border, cut between 1 and 1 + u/(2n)", b[0] > .01 and w < 1, f"{cnt} sets of quadratic rows, n = 2, 3: the potential can increase, by up to {100 * b[0]:.0f} % at (n, u, r) = {b[1]}, where the mean square error of the method is multiplied by {b[2]} per visit; largest factor of the method where the potential increases {w:.4f}")
def start():
    """table of zeros, all grad f_i(x*) = 0, least-squares rows, cut 3/5, slope 1/3, u_0 = 6/5: largest E|x_k - x*|^2/|e_0|^2 over e_0 and k <= 10 n (local search over the rows) against the bound"""
    R = np.random.default_rng(2); r, s, u0 = .6, 1 / 3, 1.2; out = {}
    def worst(A):
        n, d = A.shape; q = n + d; I = np.eye(q); B = np.zeros((d * d, q, q)); B[np.arange(d * d), np.repeat(np.arange(d), d), np.tile(np.arange(d), d)] = 1.; L = (A * A).sum(1); u = u0; w = 0.
        for k in range(10 * n):
            N = 0; g = u - r
            for j in range(n): V = I.copy(); V[:d, d:] -= u / n * A.T; dr = (A[j] @ V[:d] - I[d + j]) / (1 + g * L[j]); S = V.copy(); S[:d] -= g * np.outer(A[j], dr); S[d + j] += dr; N = N + S @ B @ S.T / n
            B = N; u += s / n; Q = np.trace(B[:, :d, :d], axis1=1, axis2=2).reshape(d, d); w = max(w, np.linalg.eigvalsh((Q + Q.T) / 2)[-1])
        return w
    for n in (2, 3, 4):
        for _ in range(12):
            d = int(R.integers(1, 3)); A = R.standard_normal((n, d)); A /= np.linalg.norm(A, axis=1, keepdims=True); v = worst(A)
            for _ in range(6):
                Z = A + .4 * R.standard_normal(A.shape); Z /= np.maximum(1, np.linalg.norm(Z, axis=1, keepdims=True)); w = worst(Z)
                if w > v: A, v = Z, w
            out[n] = max(out.get(n, 0), v)
    bd = {n: (1 + r / u0) * (1 + n * r / (u0 - s - s / n)) for n in out}
    line("gf-rule, the factor n of the start", all(out[n] < bd[n] for n in out), "table of zeros, all gradients zero at x*: largest E|x_k - x*|^2/|e_0|^2 found / proved: " + ", ".join(f"n={n}: {out[n]:.3f}/{bd[n]:.1f}" for n in out) + f"; factor of |e_0|^2 in Phi_0 / n for large n: {r / (u0 - s):.3f}")
def oform(y, r, l, om, B, c):
    """orthogonal rows: the potentials separate; form in (e, rho) of one row of curvature l (its part of n bar d is rho), any n, L = 1"""
    q = np.array([1., -r]); d = np.array([0., 1.]); z = q + y * d; o = np.outer; return o(q, q) + 2 * r * (o(d, d) / (2 * l) - (o(q, d) + o(d, q)) / 2 - y / 2 * o(d, d) + B / 2 * l / (1 + c * l) * o(z, z)) + om * o(d, d)
def okron(y, g, n, l):
    """exact mean of a visit on these forms, as a 4 x 4 matrix acting on the right"""
    v = np.array([1., g - y / n]) / (1 + g * l); I = np.array([[1., -y / n], [0, 1.]]); J = np.array([v, l * v]); return (1 - 1 / n) * np.kron(I, I) + np.kron(J, J) / n
def halfgrow(NR=350):
    """half step while the step grows (cut u/2, slope at most 1/3, any start above s/2, up to 6/5), the visit that passes 6/5, then the final rule: potential of gf-half, entry in the potential of gf-grow, weights, start"""
    R = np.random.default_rng(51); k0 = (1 + 3 ** .5) / 2; w = lambda y: -y * y / 2 + 3.5 * y - .5 if y >= .5 else y * y / 2 + 2 * y; cc = lambda y: max(2 * y - 1, 0.); W = [-9., -9., -9., -9., -9.]; rf = 713 / 533; F = {.5: 0., .25: 0.}
    wg = lambda y, u0, r=.6, s=1 / 3: y * y + (2 - r) * y - r - 2 * (1 - r) * u0 + s * (2 * u0 + 2 - r)
    def pick(n, s): return R.choice([min(s / 2 + 10 ** R.uniform(-4, -.5), 1.), .5 - s / n * R.random(), .5, 1.2 - s / n, s / 2 + (1.2 - s / n - s / 2) * R.uniform(.01, 1)])
    def flat():
        n, d = int(R.integers(2, 7)), int(R.integers(1, 5)); A = R.standard_normal((n, d)); A = R.standard_normal(d) + 10 ** R.uniform(-3, 0) * A if R.random() < .3 else A; A /= np.sqrt((A * A).sum(1))[:, None]; A *= np.sqrt(np.r_[1., R.random(n - 1)] if R.random() < .3 else np.ones(n))[:, None]; return A[:, :, None] * A[:, None, :]
    for k in range(NR):
        M = rows(R) if k % 2 else flat(); n = len(M); s = R.choice([1 / 3, R.random() / 3]); old = pick(n, s); y = old + s / n; Phi, maps, D = quadr(M); f = lambda y, s: Phi(y / 2, w(y), n * y, cc(y), 1., 2 * y / (y - s / 2)); g = lambda y: Phi(.6, wg(y, y + 1 / (3 * n)), n * y, 2 * y - 1, 1., 2 * y / (y - 1 / 3)); P = f(old, s)
        W[0] = max(W[0], top(sum(J.T @ f(y, s) @ J for J in maps(y, y / 2)) / n - (1 + k0 * s / (n * old)) * P + (y * y - s * s / 4) * D.T @ D, P)[0])
        nu = R.choice([0., 1 / 3 - 1e-9, R.random() / 3]); old = 1.2 - nu / n; y = old + 1 / (3 * n); W[1] = max(W[1], top(sum(J.T @ g(y) @ J for J in maps(y, y - .6)) / n, f(old, 1 / 3))[0] / (rf * (1 + k0 * nu / (n * old))))
        if k % 6 == 0:                                                                        # the whole phase, then the visit that passes 6/5
            for e0 in F:
                m = int(np.floor((1.2 - e0) * 3 * n + 1e-9)); y = e0 + (m + 1) / (3 * n); Q = sum(J.T @ g(y) @ J for J in maps(y, y - .6)) / n
                for i in range(m, 0, -1): z = e0 + i / (3 * n); Q = sum(J.T @ Q @ J for J in maps(z, z / 2)) / n
                F[e0] = max(F[e0], top(Q, f(e0, 1 / 3))[0])
    for _ in range(120):
        n, A, a2, L, G, e, rho, conj = state(); s = R.choice([1 / 3, R.random() / 3]); old = pick(n, s) / L; y = old + s / n / L
        def f(e, rho, conj, y, s): x = ups(e, rho, conj, A, a2, G, y * L / 2, L, n * y, cc(y * L) / L, 1., 2 * y * L / (y * L - s / 2)); return x[0] + w(y * L) / L ** 2 * x[3], x[2]
        P0, D = f(e, rho, conj, old, s); W[2] = max(W[2], (sum(f(e2, r2, c2, y, s)[0] for j, e2, r2, c2 in visits(n, A, a2, G, e, rho, conj, y, y / 2)) / n - (1 + k0 * s / (n * old * L)) * P0 + (y * y - s * s / 4 / L ** 2) * D @ D) / P0)
        nu = R.random() / 3; old = (1.2 - nu / n) / L; y = old + 1 / (3 * n * L); P0 = f(e, rho, conj, old, 1 / 3)[0]; P1 = 0.
        for j, e2, r2, c2 in visits(n, A, a2, G, e, rho, conj, y, y - .6 / L): x = ups(e2, r2, c2, A, a2, G, .6, L, n * y, 2 * y - 1 / L, 1., 2 * y * L / (y * L - 1 / 3)); P1 += (x[0] + wg(y * L, y * L + 1 / (3 * n)) / L ** 2 * x[3]) / n
        W[4] = max(W[4], P1 / P0 / (rf * (1 + k0 * nu / (n * old * L)))); d = A.shape[1]
        if n > d:                                                                             # table of zeros: sum d_i = 0
            s = 1 / 3; old = R.choice([.25, .5, R.uniform(.25, .5), R.uniform(.5, 1.1)]) / L; rho = np.linalg.svd(A.T)[2][d:].T @ rng.standard_normal(n - d); f0 = [scal(3, 0., 1.)] * n; conj = rho ** 2 / 2; x = ups(e, rho, conj, A, a2, f0, old * L / 2, L, n * old, cc(old * L) / L, 1., 2 * old * L / (old * L - s / 2)); F0 = ((A @ e) ** 2).mean() / 2
            W[3] = max(W[3], (x[0] - e @ e - .75 * n * min(e @ e, 4 * max(old, .5 / L) * F0) - old * conj.sum()) / x[0])
    C = {e: rf * (1.2 / e) ** k0 for e in F}; line("gf-half", max(W[0], W[2], W[3]) < 1e-10 and max(W[1], W[4]) < 1 and C[.5] < 4.5 and C[.25] < 11.5 and F[.5] < 1.1 and F[.25] < 1.37,
        f"{NR} sets of quadratic rows (all states), 120 random states of convex rows, start from s/2 on: largest (E Phi+ - (1 + kappa s/(n u)) Phi + claimed decrease)/Phi {W[0]:.1e}, {W[2]:.1e}; visit that passes 6/5: factor/bound at most {W[1]:.3f}, {W[4]:.3f}; start (Phi_0 - bound)/Phi_0 {W[3]:.1e}; total factor from 1/2: needed {F[.5]:.2f}, proved {C[.5]:.2f}; from 1/4: needed {F[.25]:.2f}, proved {C[.25]:.2f}")
    s = 1 / 3; O = {}
    for e0 in F:
        for n in (2, 8, 1000):
            for l in (1., .7, .3, .05):
                m = int(np.floor((1.2 - e0) * 3 * n + 1e-9)); y = e0 + (m + 1) * s / n; Q = oform(y, .6, l, wg(y, y + s / n), 2 * y / (y - s), 2 * y - 1).reshape(4) @ okron(y, y - .6, n, l)
                for i in range(m, 0, -1): z = e0 + i * s / n; Q = Q @ okron(z, z / 2, n, l)
                O[e0, n] = max(O.get((e0, n), 0.), top(Q.reshape(2, 2), oform(e0, e0 / 2, l, w(e0), 2 * e0 / (e0 - s / 2), cc(e0)))[0])
    line("gf-half, factor needed on orthogonal rows", abs(O[.5, 1000] - 1.18) < .005 and abs(O[.25, 1000] - 1.505) < .005, "from the start to the state after the visit that passes 6/5: " + ", ".join(f"start {e}, n={n}: {x:.3f}" for (e, n), x in O.items()))
    m = [9.] * 4
    for n in list(range(2, 60)) + [100, 1000, 10 ** 5]:
        nu = np.linspace(0, 1 / 3, 401); b = nu / n; a = (s - nu) / n; x = 1.2 - b; y = 1.2 + a; g = 1 + k0 * b / x; B0, B1, B2 = 2 * x / (x - s / 2) - 1, 2 * y / (y - s + nu / 2) - 1, 2 * y / (y - s) - 1; b1 = np.maximum(1, B1 / B0); b2 = B2 / B1; be = b1 * b2; Q = y * y + .6 * (y - 1); P = Q + .8 * (y + .6) - .012 / (y - .6); rc = .6 * (2 * y - 1); w2 = wg(y, y + s / n); wk = -x * x / 2 + 3.5 * x - .5; r1 = g * x * (2 * x - 1) / 2
        left = be * g * wk - b2 * (b1 - 1) * r1 - b2 * ((k0 - 1) * b / 10 + Q / n) - (1 - 1 / n) * ((b2 - 1) * rc + w2); low = .87 / n + (1 - 1 / n) * (.8 - 5.2 * a - .9 * b)
        U = [g * wk - 2.98, .84 - r1, 1.04 - rc, 2.09 - Q, 2.83 + 3.84 * a - w2, be - rf * (1 - .51 * a - .33 * b), rf - be, P - 2.98, P - w2 - .15, left - low]; m = [min(m[0], min(u.min() for u in U)), min(m[1], low.min()), min(m[2], left.min()), min(m[3], (b2 * P - (b2 - 1) * rc - w2).min())]
    line("gf-half, weights at the passage of 6/5", m[0] > -1e-9 and min(m[1:]) > 0, f"the nine numerical bounds of the proof and the lower bound hold (least slack {m[0]:.1e}), n = 2 to 1e5, 401 values of nu; least value of the lower bound {m[1]:.3f}, of what is left {m[2]:.3f}, of the weight of the new gradients {m[3]:.3f}")
def passend():
    """step constant inside a pass and raised at its end: the potential of gf-grow read at the ends of the passes"""
    Ph = lambda Phi, n, r, s, u0, y: Phi(r, y * y + (2 - r) * y - r - 2 * (1 - r) * u0 + s * (2 * u0 + 2 - r), n * y, 2 * y - 1, 1., 2 * y / (y - s))
    a = np.array([-.02, .02, 1.]); Phi, maps, D = quadr((a * a)[:, None, None]); r, s, u0 = 0., .52, 1.1; old = u0 - s / 3; X = np.r_[.03, np.array([-1., 1., -.04]) / a]; V = {}
    for nm, st in (("end", [old + s] * 3), ("each visit", [old + s * k / 3 for k in (1, 2, 3)])): V[nm] = np.mean([(lambda x: x @ Ph(Phi, 3, r, s, u0, old + s) @ x)(maps(st[2], st[2])[k] @ maps(st[1], st[1])[j] @ maps(st[0], st[0])[i] @ X) for i in range(3) for j in range(3) for k in range(3)]) / (X @ Ph(Phi, 3, r, s, u0, old) @ X) - 1
    line("Raised at the end of a pass, three rows", abs(V["end"] - .028) < 5e-4 and V["each visit"] < 0 and s * (2 * u0 + 2) <= 2 * u0, f"27 sequences enumerated: potential {100 * V['end']:+.1f} % over the pass; raised at each visit {100 * V['each visit']:+.1f} %")
    form = lambda y, r, l, om, s: oform(y, r, l, om, 2 * y / (y - s), 2 * y - 1)
    run = lambda Q, y, r, n, l, N: (Q.reshape(4) @ np.linalg.matrix_power(okron(y, max(y - r, y / 2), n, l), N)).reshape(2, 2)      # exact mean of the form after N visits
    grow = lambda y, r, s, u0: y * y + (2 - r) * y - r - 2 * (1 - r) * u0 + s * (2 * u0 + 2 - r); r, s = .6, 1 / 3; C = (1., .7, .3, .05); o = {}
    for n in (6, 7, 8, 20, 1000): y = 1.2 - s / n; o[n] = max(top(run(form(y + s, r, l, grow(y + s, r, s, 1.2), s), y + s, r, n, l, n), form(y, r, l, grow(y, r, s, 1.2), s))[0] for l in C) - 1
    line("Raised at the end of a pass, final rule", o[7] < 0 < o[8] and abs(o[20] - .043) < 1e-3 and abs(o[1000] - .069) < 1e-3, "orthogonal rows, u_0 = 6/5, largest change of the potential over the first pass: " + ", ".join(f"n={n}: {100 * x:+.2f} %" for n, x in o.items())); w = 0.
    for u0 in (.72, 1.2):
        for n in (20, 200, 2000):
            for l in C:
                y = u0 - s / n; P = form(y, r, l, grow(y, r, s, u0), s); K = np.eye(4)
                for T in range(1, 61): z = y + T * s; K = np.linalg.matrix_power(okron(z, max(z - r, z / 2), n, l), n) @ K; w = max(w, top((form(z, r, l, grow(z, r, s, u0), s).reshape(4) @ K).reshape(2, 2), P)[0])
    line("Raised at the end of a pass, 60 passes", 1 < w < 1.1, f"same rows, u_0 = 0.72 and 6/5, n = 20, 200, 2000: largest potential over its start {w:.3f}")
    def J(x):                                                                                 # second moments of (w, rho): (a, b, p) = E(w^2, w rho, rho^2); integral of p over [0, x] from (w0^2, w0, 1), least over w0
        K = np.zeros((4, 4)); K[0, :2] = -1, -2; K[1, 1:3] = -1, -1; K[2, :2] = 1, 2; K[3, 2] = 1; c = expm(K * x)[3, :3]; return (c[2] - c[1] ** 2 / (4 * c[0])) / x
    def border(r, x, y=1000., n=10 ** 6):
        P = lambda e: e * e + (2 - r) * e + r - 2 * r * r - r * (1 - 2 * r) ** 2 / (2 * (e - r)); lo, hi = 1e-3, 1.
        for _ in range(26): c = (lo + hi) / 2; lo, hi = (lo, c) if top(run(form(y + c, r, 1., P(y + c), c), y + c, r, n, 1., round(n * x)), form(y, r, 1., P(y), c))[0] > 1 else (c, hi)
        return lo / x
    B = {(r, x): (border(r, x), (1 - r) * J(x)) for r in (0., .3, .6) for x in (.25, .376, 1.)}
    line("Raised at the end of a pass, slope accepted", max(abs(u - v) for u, v in B.values()) < 1e-3 and abs(J(1.) - .648) < 1e-3 and abs(.4 * J(.376) - 1 / 3) < 1e-3, f"J(1/4), J(0.376), J(1) = {J(.25):.4f}, {J(.376):.4f}, {J(1.):.4f}; exact border at eta L = 1000 / (1-r) J(x): " + ", ".join(f"r={r} x={x}: {u:.4f}/{v:.4f}" for (r, x), (u, v) in B.items()))
    R = np.random.default_rng(4); w = -9.
    for _ in range(300):
        M = rows(R); n = len(M); q = (1 - 1 / n) ** n; s = R.choice([1 / 3, (1 - q) * R.random() * .98]); u = (s * s + 2 * q * s) / (2 * (1 - q - s)) * np.exp(R.exponential() * (R.random() < .3)); Phi, maps, D = quadr(M); f = lambda y: Phi(0., y * y + 2 * y, 0., 0., 1., 1.); Q = f(u + s)
        for _ in range(n): Q = sum(j.T @ Q @ j for j in maps(u + s, u + s)) / n
        w = max(w, top(Q - f(u), f(u))[0])
    q = np.exp(-1.); line("Raised at the end of a pass, no cut", w < 1e-9, f"300 sets of quadratic rows, all states, |e|^2 + (u^2 + 2u) sum |d_i|^2 at the border s^2 + 2qs = 2u(1 - q - s), q = (1-1/n)^n: largest relative increase {w:.1e}; for s = 1/3 and every n it holds from u = {(1 / 9 + 2 * q / 3) / (2 * (2 / 3 - q)):.3f} on")
def spdhg():
    """the row method is Algorithm 1 of Chambolle, Ehrhardt, Richtarik, Schonlieb (g = 0, A_i = I, y_i = g_i/n) with primal step eta, dual step 1/(n gamma), extrapolation gamma/eta"""
    R = np.random.default_rng(41); w = 0.; m = 1e9
    for _ in range(40):
        n, d = R.integers(1, 6), R.integers(1, 4); A = R.standard_normal((n, d)); b = R.standard_normal(n); a2 = (A ** 2).sum(1); hub = R.random() < .5; eta = np.exp(R.uniform(-1, 3)); th = R.uniform(.3, 1); g = th * eta; x = R.standard_normal(d); rho = R.standard_normal(n) * .5
        psi = lambda t, k: np.clip(t / (1 + k), -1, 1) if hub else t / (1 + k)                 # phi'(p) at p + k phi'(p) = t, phi' = t or clip(t, -1, 1)
        X = x - eta * A.T @ rho / n; y = rho[:, None] * A / n; sg = 1 / (n * g); m = min(m, n * eta * sg)
        for k in range(60):
            j = R.integers(0, n); v = x - eta * A.T @ rho / n; new = psi(A[j] @ v + g * a2[j] * rho[j] - b[j], g * a2[j]); x = v - g * (new - rho[j]) * A[j]; rho[j] = new
            c = X + y[j] / sg; yn = y.copy(); yn[j] = psi(A[j] @ c - b[j], a2[j] / (n * sg)) * A[j] / n; X = X - eta * (yn + th * n * (yn - y)).sum(0); y = yn; w = max(w, abs(X - (x - eta * A.T @ rho / n)).max() / (1 + abs(X).max()))
    line("Prior work, primal-dual form", w < 1e-9, f"40 runs of 60 visits, square and Huber rows: gap between the drifted point and the primal point of the published algorithm {w:.1e}; least tau sigma_i/p_i = eta/gamma {m:.2f} > 1")

# ---------------------------------------------------------------- random orders, correlated rows: exact second moments
def enum(A, eta, th, iid=False):
    """exact factor per pass of the mean square error, any least-squares rows (rows of A); th = common share, or a rule applied to each row"""
    n, d = A.shape; q = d + n; S = []
    for j in range(n):
        u = eta * (A[j] @ A[j]); s = th(u) if callable(th) else th; I = np.eye(q); V = I.copy(); V[:d, d:] -= eta * A.T / n; dr = (A[j] @ V[:d] - I[d + j]) / (1 + s * u); M = V.copy(); M[:d] -= s * eta * np.outer(A[j], dr); M[d + j] += dr; S.append(M)
    if iid: return max(abs(np.linalg.eigvals(sum(np.kron(M, M) for M in S) / n))) ** n
    T = 0; P = list(itertools.permutations(range(n)))
    for p in P:
        M = np.eye(q)
        for j in p: M = S[j] @ M
        T = T + np.kron(M, M)
    return max(abs(np.linalg.eigvals(T / len(P))))
def equi(n, u, c, th):
    """factor per pass of the mean square error, rows of equal curvature with cosine c between any two (exchangeability: second moments of (w, RV, PV, RU, PU), V = rows visited, U = not yet, and diagonal sums of (rho^2, rho p, p^2))"""
    M = np.zeros((5, 5, 6)); dV = np.zeros((3, 6)); dU = np.zeros((3, 6)); x = c / (1 - c); M[3, 3, 0] = 1; M[3, 4, 1] = M[4, 3, 1] = 1; M[0, 3, 1] = M[3, 0, 1] = x; M[4, 4, 2] = 1; M[0, 4, 2] = M[4, 0, 2] = x; M[0, 0, 2] = x * x
    for k in range(3): dU[k, 3 + k] = 1.
    ka = 1 / (1 + th * u); b = u * (1 - c) / n; B = np.eye(5); B[0, 1] = B[0, 3] = -u * c / n; B[2, 1] = B[4, 3] = -b; de = np.zeros(7); de[0] = de[6] = ka; de[5] = -ka
    E = np.zeros((7, 7)); E[:5, :5] = np.eye(5); E[0] -= th * u * c * de; E[1, 5] = 1; E[1] += de; E[2, 6] = 1; E[2] -= th * u * (1 - c) * de; E[3, 5] = -1; E[4, 6] = -1; E[5, 5] = 1; E[5] += de; E[6, 6] = 1; E[6] -= th * u * (1 - c) * de; BB = np.kron(B, B); EE = np.kron(E, E)
    for t in range(n):
        m = n - t; M = (BB @ M.reshape(25, 6)).reshape(5, 5, 6)
        for d in (dV, dU): d[2] += -2 * b * d[1] + b * b * d[0]; d[1] -= b * d[0]
        X = np.zeros((7, 7, 6)); X[:5, :5] = M; X[:5, 5] = X[5, :5] = M[:, 3] / m; X[:5, 6] = X[6, :5] = M[:, 4] / m; X[5, 5] = dU[0] / m; X[5, 6] = X[6, 5] = dU[1] / m; X[6, 6] = dU[2] / m
        dU = dU - dU / m if m > 1 else np.zeros_like(dU); Y = (EE @ X.reshape(49, 6)).reshape(7, 7, 6); M = Y[:5, :5]; dV = dV + np.stack([Y[5, 5], Y[5, 6], Y[6, 6]])
    return max(abs(np.linalg.eigvals(np.vstack([M[1, 1], M[1, 2], M[2, 2], dV]))))
def orders():
    gap = max(abs(equi(n, u, c, th) - enum(np.linalg.cholesky((1 - c) * np.eye(n) + c), u, th)) for n, u, c, th in ((3, 20., .3, .5), (4, 1e4, .295, .5), (4, 5., .5, 1.)))
    line("Correlated rows, recursion", gap < 1e-10, f"six-number recursion against the enumeration of all orders, n = 3, 4: gap {gap:.0e}")
    C = np.array([1, 2, 4, 7, 9, 12, 15, 20, 40, 100, 400, 1000.]); worst = lambda n, u, th: max(equi(n, u, c, th) for c in np.unique(np.minimum(np.r_[C / (n * u), .1, .3, .6], .9)))
    h = [worst(100, u, .5) for u in (4., 5., 10., 1000.)]; line("Correlated rows, half step", h[0] < 1 < h[1] < h[2] < h[3], f"n = 100, theta = 1/2, worst cosine: factor per pass {np.round(h, 3).tolist()} at u = 4, 5, 10, 1000: unstable")
    def share(n):
        lo, hi = .5, .75; X = np.exp(np.linspace(np.log(.4), np.log(6.), 14))
        for _ in range(9): c = (lo + hi) / 2; lo, hi = (c, hi) if max(equi(n, 1e5, x / n, c) for x in X if x / n < .9) > 1 else (lo, c)
        return hi
    b = [share(n) for n in (2, 4, 10, 100)]; line("Correlated rows, least constant share", max(abs(x - y) for x, y in zip(b, (.58, .64, .66, .67))) < .008, f"stable for u = 1e5 and every cosine: {np.round(b, 3).tolist()} for n = 2, 4, 10, 100")
    w = max(equi(n, u, c, x + .004) for n, x in zip((2, 4, 10, 100), b) for u in 10. ** np.arange(0, 6.6, .5) for c in np.unique(np.minimum(np.r_[C / (n * u), C / (n * 10), .02, .1, .3, .6], .9))); line("Correlated rows, that share at other steps", w < 1, f"that share + 0.004, u = 1 to 3e6, 28 positive cosines up to 0.9: largest factor {w:.4f}")
    V = {(n, u, c): [round(float(equi(n, u, c, f(u))), 3) for f in (fit, mxf, fin)] for n, u, c in ((2, 1., .99), (3, 1., -.49), (4, .02, 0.))}; line("Correlated rows, slow directions", all(.95 < x < 1 for v in V.values() for x in v), f"outside the range of the next line, factors of the fitted, maximum and final rule at (n, u, cosine): {V}")
    W = {nm: max(worst(n, u, f(u)) for n in (2, 3, 10, 40) for u in (1., 2., 3., 5., 10., 30., 100., 1000.)) for nm, f in (("fitted", fit), ("(3+y)/(6+y)", rat), ("max(1/2,1-1/y)", mxf), ("final", fin), ("one", one))}
    line("Correlated rows, three rules", max(W.values()) < 1, "largest factor per pass, n = 2, 3, 10, 40, u = 1 to 1000, positive cosines up to 0.9: " + ", ".join(f"{k} {v:.3f}" for k, v in W.items()))
    R = np.random.default_rng(9); V = {}
    for _ in range(500):
        n = R.integers(2, 4); A = R.standard_normal((n, R.integers(1, n + 1))); A *= (np.exp(.5 * R.uniform(-2, 9, n)) / np.sqrt((A ** 2).sum(1)))[:, None]
        if np.linalg.svd(A, compute_uv=False).min() < 1e-2: continue
        for nm, f in (("fitted", fit), ("(3+y)/(6+y)", rat), ("max(1/2,1-1/y)", mxf), ("final", fin)):
            for iid in (0, 1): V[nm, iid] = max(V.get((nm, iid), 0), enum(A, 1., f, iid))
    line("Rows with their own theta_i", max(V.values()) < 1, "random data, n = 2, 3, unequal curvatures, largest factor per pass: " + ", ".join(f"{k[0]} {'independent' if k[1] else 'random order'} {v:.4f}" for k, v in V.items()))

if __name__ == "__main__":
    for f in (alone, unsmoothed, algebra, potentials, finalrule, border, unequal, shared, beyond_pass, leverage, orders, review, start, halfgrow, passend, spdhg):
        if ONLY in f.__name__: f()
    print("ALL CHECKS PASSED" if not BAD else f"FAILED: {BAD}", f"({time.time() - T0:.1f} s)"); sys.exit(bool(BAD))
