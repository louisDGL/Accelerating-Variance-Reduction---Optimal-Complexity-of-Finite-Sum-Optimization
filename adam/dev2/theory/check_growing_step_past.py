"""Second check file of theory/t11_growing_step.tex: steps and probabilities CHOSEN FROM THE PAST (Theorem A (ii), (iv)), an inflation that changes along the run (Theorem B),
the value bound by the start alone (Corollary gs-value), the clipped visits (Proposition gs-visits), the factor per pass next to the published ones, and the factors per visit and per pass on
orthogonal rows (Section "random orders").  python3 check_growing_step_past.py   (one process, under two minutes)
All means are exact: enumeration of all sequences of rows or of blocks, or an exact recursion of the moments. Rows: least squares f_i(x) = (h_i/2)(a_i.x - b_i)^2, and flat pieces in the example of Theorem A (iv)."""
import itertools, math, sys, time
import numpy as np
T0 = time.time(); FAILS = []; rng = np.random.default_rng(18)
def line(ok, name, text):
    if not ok: FAILS.append(name)
    print(f"{'OK  ' if ok else 'FAIL'} {name:26s} {text}", flush=True)
class Rows:
    def __init__(s, n, d, lam):
        s.n, s.d, s.lam = n, d, lam; s.a = rng.normal(size=(n, d)); s.h = np.exp(rng.normal(size=n)); s.b = rng.normal(size=n)
        H = (s.a * s.h[:, None]).T @ s.a / n + lam * np.eye(d); s.xs = np.linalg.lstsq(H, (s.h * s.b) @ s.a / n, rcond=None)[0]
        s.gs = (s.h * (s.a @ s.xs - s.b))[:, None] * s.a; s.L = s.h * (s.a ** 2).sum(1)
    def F(s, x): return 0.5 * (s.h * (s.a @ x - s.b) ** 2).mean() + 0.5 * s.lam * x @ x
    def visit(s, x, g, j, eta, p, var):
        """States x (S, d), g (S, n, d): all of them make the visit of row j. Returns x+, g+, drifted point."""
        gam = eta / (s.n * p[j]); gb = g.mean(1); q = 1.0
        if var == "E": v = x - eta * (gb + s.lam * x)
        elif var == "D": v = (x - eta * gb) / (1 + eta * s.lam)
        else: v = x - eta * gb; q = 1 + eta * s.lam
        z = v + gam * g[:, j]; a, h, b = s.a[j], s.h[j], s.b[j]; t = (z @ a + gam * h * b * (a @ a)) / (q + gam * h * (a @ a)); r = h * (t - b)
        g2 = g.copy(); g2[:, j] = r[:, None] * a; return (z - gam * r[:, None] * a) / q, g2, v
def rho(var, t): return (1 - t) ** 2 if var == "E" else 1 / (1 + 2 * t) if var == "D" else (1 + t) ** -2
def bisect(ok, hi):                                                    # largest step for which ok(step) holds (ok is decreasing)
    lo = 0.0
    for _ in range(100):
        m = 0.5 * (lo + hi); lo, hi = (m, hi) if ok(m) else (lo, m)
    return lo
# ---- 1. Theorem A (ii), (iv): one row at a time
def aa(P, eta, p, L, beta=1.0): gam = eta / (P.n * p); return beta * gam ** 2 + (1 - p) * 2 * gam / L
def bb(P, eta, p, L, beta=1.0): gam = eta / (P.n * p); return beta * gam ** 2 + 2 * gam / L
def runA(P, var, x0, g0, eta0, p0, K):
    w0 = lambda e, p: aa(P, e, p, P.L) / (1 if var == "J" else rho(var, e * P.lam))
    Phi0 = ((x0 - P.xs) ** 2).sum() + (w0(eta0, p0) * ((g0 - P.gs) ** 2).sum(1)).sum(); o = np.zeros(3); sup = []
    def rec(k, x, g, eta, p, A, w, S, top):
        if k == K: o[:] += w * A * S, w / A, w * math.sqrt(((x - P.xs) ** 2).sum()); sup.append((top, w)); return
        r = rho(var, eta * P.lam); b = bb(P, eta, p, P.L)
        for j in range(P.n):
            xp, g2, _ = P.visit(x, g, j, eta, p, var); A2 = A / r; e2 = ((xp - P.xs) ** 2).sum(); d2 = ((g2[0] - P.gs) ** 2).sum(1); p2 = 0.7 * rng.dirichlet(np.ones(P.n) * 3) + 0.3 / P.n
            m = bisect(lambda e: np.all(aa(P, e, p2, P.L) <= (r if var == "J" else rho(var, e * P.lam)) * b), 1e6 if P.lam == 0 or var != "E" else (1 - 1e-12) / P.lam)
            e = m * (1.0 if rng.random() < .5 else rng.uniform(.02, 1)); phi = A2 * (e2 + (w0(e, p2) * d2).sum())
            rec(k + 1, xp, g2, e, p2, A2, w * p[j], e2 + (r if var == "J" else 1) * (b * d2).sum(), max(top, phi / Phi0))
    rec(0, x0[None], g0[None], eta0, p0, 1.0, 1.0, 0.0, 1.0); return Phi0, o, sorted(sup, reverse=True)
w1 = w2 = w3 = 0.0
for t in range(60):
    var = "EDJ"[t % 3]; lam = (0.0, .3, 2.0)[(t // 3) % 3]; P = Rows(3, 2, lam); eta0 = 10 ** rng.uniform(-1, .5) / P.L.max(); eta0 = min(eta0, .8 / lam) if var == "E" and lam else eta0
    Phi0, o, sup = runA(P, var, P.xs + rng.normal(size=2), np.zeros((3, 2)), eta0, np.ones(3) / 3, 5); w1 = max(w1, o[0] / Phi0); w2 = max(w2, o[2] ** 2 / (Phi0 * o[1])); c = 0.0
    for top, w in sup: c += w; w3 = max(w3, c * top if top > 1 else 0)
line(w1 <= 1 + 1e-9, "gs-A(ii), from the past", f"60 problems, 243 sequences each, (E), (D), (J), random steps and probabilities: max E[A_K(...)]/Phi_0 = {w1:.4f}")
line(w2 <= 1 + 1e-9 and w3 <= 1 + 1e-9, "gs-A(iv), two bounds", f"max (E|e_K|)^2/(Phi_0 E prod rho) = {w2:.4f}; max over t > 1 of t P(sup Phi_k >= t Phi_0)/Phi_0 = {w3:.4f}")
# ---- 2. Theorem A (iv): E|e_K|^2 <= Phi_0 E prod rho_k is false. n = 2, f_1 = f_2 = min(x, 0)^2/2, lambda = 1/100, x_0 = 1, table (1/2, -1/2), eta_0 = 1/2
lam, eps, K = .01, 1e-7, 4000
def visit1(x, g, j, eta):
    v = x - eta * (.5 * (g[0] + g[1]) + lam * x); z = v + eta * g[j]; x = z if z >= 0 else z / (1 + eta); g = list(g); g[j] = min(x, 0.0); return x, g
okG = lambda e, e2: e2 ** 2 + e2 <= (1 - e2 * lam) ** 2 * (e ** 2 + 2 * e); Phi0 = 1 + 2 * (.5 ** 2 + .5) / (1 - .5 * lam) ** 2 * .25
xb, gb = visit1(1.0, [.5, -.5], 0, .5); xg, _ = visit1(1.0, [.5, -.5], 1, .5); ok = okG(.5, .5) and okG(.5, eps); small = 1e9; A = (1 - .5 * lam) ** -2
for seq in itertools.product((0, 1), repeat=8):                        # after the bad draw: tiny steps eps, eps/2, ...
    x, g, e, AA = xb, gb, eps, A
    for j in seq: x, g = visit1(x, g, j, e); AA /= (1 - e * lam) ** 2; ok &= okG(e, e / 2); e /= 2
    small = min(small, x * x)
ratio = .5 * small / (Phi0 * .5 * (1 / AA + (1 - .5 * lam) ** (2 * K)))
line(ok and ratio > 1.13, "gs-A(iv), false bound", f"x_1 = {xb:.3f} or {xg:.3f}, Phi_0 = {Phi0:.4f}: E|e_K|^2/(Phi_0 E prod rho) >= {ratio:.4f} (> 1)")
# ---- 3. Theorem B: metric, blocks of two rows among four, laws, ridge numbers mu_k and inflation beta_k chosen from the past
BL = list(itertools.combinations(range(4), 2))
def runB(P, M, x0, g0, K):
    Mi = np.linalg.inv(M); LP = P.h * np.einsum("ij,jk,ik->i", P.a, M, P.a); muP = P.lam * np.linalg.eigvalsh(M)[0]; o = [0.0]
    def law(): q = 0.6 * rng.dirichlet(np.ones(6)) + 0.4 / 6; return q, np.array([sum(q[s] for s, S in enumerate(BL) if i in S) for i in range(4)])
    def pot(x, g, wt): e = x - P.xs; d = g - P.gs; return e @ Mi @ e + (wt * np.einsum("ij,jk,ik->i", d, M, d)).sum()
    q0, pi0 = law(); be0 = rng.uniform(2, 5); mu0 = rng.uniform(0, 1) * muP; eta0 = 10 ** rng.uniform(-1, .5) / LP.max(); Phi0 = pot(x0, g0, aa(P, eta0, pi0, LP, be0) * (1 + 2 * eta0 * mu0))
    def rec(k, x, g, eta, q, pi, be, mu, A, w, S):
        if k == K: o[0] += w * A * S; return
        b = bb(P, eta, pi, LP, be); A2 = A * (1 + 2 * eta * mu); gam = eta / (P.n * pi); v = np.linalg.solve(np.eye(P.d) + eta * P.lam * M, x - eta * M @ g.mean(0))
        for s, B in enumerate(BL):
            xp, g2 = v.copy(), g.copy()
            for i in B:
                c = be * gam[i] * P.h[i] * (P.a[i] @ M @ P.a[i]); t = (P.a[i] @ v + be * gam[i] * P.a[i] @ M @ g[i] + c * P.b[i]) / (1 + c); g2[i] = P.h[i] * (t - P.b[i]) * P.a[i]; xp = xp + gam[i] * M @ (g[i] - g2[i])
            q2, pi2 = law(); be2 = rng.uniform(2, 5); mu2 = rng.uniform(0, 1) * muP
            e = bisect(lambda e: np.all(aa(P, e, pi2, LP, be2) * (1 + 2 * e * mu2) <= b), 1e6) * (1.0 if rng.random() < .5 else rng.uniform(.05, 1))
            rec(k + 1, xp, g2, e, q2, pi2, be2, mu2, A2, w * q[s], pot(xp, g2, b))
    rec(0, x0, g0, eta0, q0, pi0, be0, mu0, 1.0, 1.0, 0.0); return o[0] / Phi0
wb = 0.0
for t in range(24):
    P = Rows(4, 3, (0.0, .1, 1.0)[t % 3]); R = rng.normal(size=(3, 3)); wb = max(wb, runB(P, R @ R.T + .2 * np.eye(3), P.xs + rng.normal(size=3), np.zeros((4, 3)), 4))
line(wb <= 1 + 1e-9, "gs-B, beta_k from the past", f"24 problems, 1296 sequences of blocks, beta_k in [2, 5]: max E[A_K(...)]/Phi_0 = {wb:.4f}")
# ---- 4. Corollary gs-value: the bound by the start alone
def value(P, p, etas):                                                 # F(E vbar_K) - F_* and S_K, for K = 1, ..., len(etas); variant (E)
    """For least-squares rows with steps fixed in advance the state (x, g) of a step is affine in the state before it: the means obey an exact recursion, for any n and K."""
    x, g, A, S, m, out, a2 = P.x0, P.g0, 1.0, 0.0, np.zeros(P.d), [], (P.a ** 2).sum(1)
    for eta in etas:
        A /= 1 - eta * P.lam; gam = eta / (P.n * p); v = x - eta * (g.mean(0) + P.lam * x); S += A * eta; m = m + A * eta * v; out.append((P.F(m / S) - P.F(P.xs), S))
        t = (P.a @ v + gam * (P.a * g).sum(1) + gam * P.h * P.b * a2) / (1 + gam * P.h * a2); gh = (P.h * (t - P.b))[:, None] * P.a
        x = v + ((p * gam)[:, None] * (g - gh)).sum(0); g = g + p[:, None] * (gh - g)
    return out
def value_enum(P, p, etas):                                            # the same by enumeration of the n^K sequences
    x = P.x0[None]; g = P.g0[None]; w = np.ones(1); A = 1.0; S = 0.0; m = np.zeros(P.d); out = []
    for eta in etas:
        A /= 1 - eta * P.lam; r = [P.visit(x, g, j, eta, p, "E") for j in range(P.n)]; S += A * eta; m = m + A * eta * (w @ r[0][2]); out.append((P.F(m / S) - P.F(P.xs), S))
        x = np.concatenate([q[0] for q in r]); g = np.concatenate([q[1] for q in r]); w = np.concatenate([w * p[j] for j in range(P.n)])
    return out
def problem(n, d, lam, hard):                                          # hard: curvatures of the mean spread over six decades, start far along the flat directions, table zero or arbitrary
    P = Rows(n, d, lam)
    if hard: P.a = P.a * np.logspace(0, -3, d); H = (P.a * P.h[:, None]).T @ P.a / n + lam * np.eye(d); P.b = P.a @ rng.normal(size=d) + .1 * rng.normal(size=n); P.xs = np.linalg.lstsq(H, (P.h * P.b) @ P.a / n, rcond=None)[0]
    P.gs = (P.h * (P.a @ P.xs - P.b))[:, None] * P.a; P.L = P.h * (P.a ** 2).sum(1); P.x0 = P.xs + rng.normal(size=d) * (np.logspace(0, 3, d) if hard else 1)
    P.g0 = np.zeros((n, d)) if rng.random() < .7 else P.gs + rng.normal(size=(n, d)); return P
v0 = v1 = v2 = v3 = 0.0; used = 0
for t in range(6):
    P = problem(2 + t % 2, 2, (0.0, .3)[t // 3], False); p = 0.6 * rng.dirichlet(np.ones(P.n)) + 0.4 / P.n; es = .3 / P.L.max() * (1 + .1 * np.arange(8)); es = np.minimum(es, .5 / P.lam) if P.lam else es
    v0 = max(v0, max(abs(q[0] - r[0]) / (1e-9 + abs(r[0])) for q, r in zip(value(P, p, es), value_enum(P, p, es))))
for t in range(60):
    n = (2, 5, 20, 100)[t % 4]; P = problem(n, 2 + t % 7, 0.0, t % 3 > 0); L = P.L.max(); u = [1.0]
    while len(u) < 60 * n: u.append(math.sqrt((1 - 1 / n) ** 2 + u[-1] ** 2 + 2 * u[-1]) - (1 - 1 / n))
    e0 = .5 / L; c = e0 ** 2 + (1 - 1 / n) * e0 / P.L; Psi = ((P.x0 - P.xs) ** 2).sum() + 2 * (c * ((P.g0 - P.gs) ** 2).sum(1)).sum()
    for K, (gap, S) in enumerate(value(P, np.ones(n) / n, [q / (2 * L) for q in u]), 1):
        T = K / n
        if T >= 5: v1 = max(v1, gap * n * (T * T + T - 2 * T * math.log(1 + 2 * T) - 6) / (2 * L * Psi))
        if T >= 8: v2 = max(v2, gap * n * T * T / (8 * L * Psi))
for t in range(60):                                                    # any probabilities, a ridge, steps allowed by (G')
    n = (2, 5, 20)[t % 3]; lam = (0.0, .01, .5)[(t // 3) % 3]; P = problem(n, 2 + t % 5, lam, t % 2 > 0); p = 0.6 * rng.dirichlet(np.ones(n)) + 0.4 / n; es = [10 ** rng.uniform(-1.5, 0) / P.L.max()]
    if lam: es[0] = min(es[0], .5 / lam)
    a1 = lambda e: (e / (n * p)) ** 2 + (1 - p) * e / (n * p) / P.L; b1 = lambda e: (e / (n * p)) ** 2 + e / (n * p) / P.L
    while len(es) < 15 * n: es.append(bisect(lambda e: np.all(a1(e) <= (1 - e * lam) * b1(es[-1])), 1e6 if lam == 0 else (1 - 1e-12) / lam))
    c = a1(es[0]); A1 = 1 / (1 - es[0] * lam); Psi = ((P.x0 - P.xs) ** 2).sum() + 2 * A1 * (c * ((P.g0 - P.gs) ** 2).sum(1)).sum()
    for gap, S in value(P, p, es):
        br = S - 2 * n * A1 * (c * P.L).max()
        if br > 0: used += 1; v3 = max(v3, 2 * br * gap / Psi)
line(v0 < 1e-7, "gs-value, mean recursion", f"exact recursion of the means against the enumeration of all sequences: relative gap {v0:.0e}")
line(max(v1, v2) <= 1, "gs-value, start alone", f"no ridge, uniform draws, 60 problems, n = 2 to 100, T up to 60: value/bound at most {v1:.4f} (T >= 5), {v2:.4f} (8 L Psi/(n T^2), T >= 8)")
line(v3 <= 1 and used > 50, "gs-value, general form", f"ridge, any probabilities, 60 problems, n = 2 to 20, {used} times with a positive bracket: value/bound at most {v3:.4f}")
q = lambda T: T * T + T - 2 * T * math.log(1 + 2 * T) - 6; dq = lambda T: 2 * T + 1 - 2 * math.log(1 + 2 * T) - 4 * T / (1 + 2 * T); d2 = lambda T: 2 - 4 / (1 + 2 * T) - 4 / (1 + 2 * T) ** 2
line(q(5) > 0 and dq(5) > 0 and q(8) > 16 and dq(8) - 4 > 0 and d2(5) > 0 and d2(8) > .5, "gs-value, the function q", f"q(5) = {q(5):.4f}, q'(5) = {dq(5):.2f}, q(8) = {q(8):.2f} > 16, q'(8) - 4 = {dq(8) - 4:.2f}, q'' >= {d2(5):.2f}")
# ---- 5. Proposition gs-visits (d): the visit rule, a step c T/Lbar with c <= 1, a clipping of the visits from below; growth allowed to row i per pass = N h_i
lo, eq = 9.0, 0.0
for t in range(3000):
    n = 40; L = np.exp(rng.normal(size=n) * rng.uniform(.2, 3)); T = rng.uniform(1, 200); c = rng.uniform(.02, 1) if t % 3 else 1.0; fl = rng.uniform(0, 1) if t % 2 else 0.0; Lb = L.mean()
    v = np.maximum(fl, 1 / (2 * T) + np.sqrt(1 / (4 * T * T) + L / Lb)); N = v.sum(); p = v / N; u = (c * T / Lb * n / N) * L / (n * p); Nh = N * p / (1 + u); lo = min(lo, (Nh * T).min())
    if c == 1.0 and fl == 0.0: eq = max(eq, np.abs(Nh * T - 1).max())
line(lo >= 1 - 1e-9 and eq < 1e-9, "gs-visits (d), clipping", f"3000 cases: T N h_i >= {lo:.6f} for all rows; equal to 1 up to {eq:.0e} without clipping at c = 1")
# ---- 6. The factor per pass at the cap, next to the published ones (rows f_i + (lam/2)|x|^2 for Point-SAGA and BS-Point-SAGA)
for n, c in ((50, 1e4), (200, 1e2), (1000, 1e4)):
    kap = n * c + 1; r = np.roots([2, -(4 * n - 6), -(2 * n * kap + 4 * n - 6), -(n * kap + n - 2)]); al = max(r.real); N = n + math.sqrt(n * n + n * n * c); gd = math.sqrt((n - 1) ** 2 + 4 * n * kap) / (2 * kap * n) - (1 - 1 / n) / (2 * kap)
    f = (1 - 1 / N) ** (2 * n), (1 + 1 / al) ** (-2 * n), (1 - gd / (1 + gd)) ** n, (1 - 2 / N) ** n
    line(abs(f[0] - f[1]) < 1e-4 and abs(f[0] - f[3]) < 1e-4, "gs-ridge, factor two", f"n = {n}, L/(n lam) = {c:g}: per pass ours {f[0]:.5f}, [ZSC20] {f[1]:.5f}, [D16] {f[2]:.5f}, [CERS18] Example 3 in the limit {f[3]:.5f}")
# ---- 7. Orthogonal rows f_i = x_i^2/2, constant step u, independent draws: factor of the squared table error per visit of the row, and per pass (n draws, exact second moments of one coordinate)
def per_pass(n, u):
    quad = lambda M: np.array([[M[0, 0] ** 2, 2 * M[0, 0] * M[0, 1], M[0, 1] ** 2], [M[0, 0] * M[1, 0], M[0, 0] * M[1, 1] + M[0, 1] * M[1, 0], M[0, 1] * M[1, 1]], [M[1, 0] ** 2, 2 * M[1, 0] * M[1, 1], M[1, 1] ** 2]])
    rest, visit = np.array([[1, -u / n], [0, 1.0]]), np.array([[1, u * (1 - 1 / n)]] * 2) / (1 + u); return max(abs(np.linalg.eigvals((1 - 1 / n) * quad(rest) + quad(visit) / n))) ** n
n = 120; pv = [(1 + u * u * (1 - 1 / n)) / (1 + u) ** 2 for u in (1, 10, 1e3)]; pp = [per_pass(n, u) for u in (1, 10, 1e3)]
line(np.allclose(pv, (.498, .828, .990), atol=6e-4) and np.allclose(pp, (.701, .938, .997), atol=6e-4), "gs-rest, independent draws", "orthogonal rows, n = 120, u = 1, 10, 1000: per visit " + ", ".join(f"{a:.4f}" for a in pv) + "; per pass " + ", ".join(f"{a:.4f}" for a in pp))
print(f"{len(FAILS)} failures {FAILS}, {time.time() - T0:.1f} s"); sys.exit(1 if FAILS else 0)
