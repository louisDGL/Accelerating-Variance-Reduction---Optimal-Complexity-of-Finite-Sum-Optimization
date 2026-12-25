"""Checks of the section "The table is the momentum" (paper/adam/report/theory/r14_ode.tex): one line per checked statement, under one minute on eight cores.
python check_ode.py            exit code 0 when every line is OK.  EXACT = rational arithmetic, a proof of the polynomial statement; NUM = floating point.
Mode of the Hessian H = (L/n) sum a_i a_i^T with eigenvalue q L/n, 0 < q <= n:  e = error of the mean point, dl = error of the mean table / eigenvalue.
Steps (in units of 1/L) u_k = u0 + c k/n, own step theta_k u_k: rule (i) theta_k = theta, rule (ii) theta_k u_k = u_k - rho; m = 1/(theta c), s_k = m (1 + theta_k u_k) = s_0 + k/n, eps = 1/n, t = q/n."""
import sys, os, itertools, time, random
from fractions import Fraction as Fr
import numpy as np

def rec(e, d, u, q, n, th):
    """one step of the mean, one mode (Proposition go2-mean)"""
    a = 1 + th * u; x = e - u * q / n * d; D = (x - d) / a
    return x - th * u * q / n * D, d + D / n

# ---------------------------------------------------------------- the recursion of the means
def c_mean():
    rng = np.random.default_rng(1); worst = wm = 0.0; tot = 0
    for n, dim, K in ((3, 2, 6), (4, 3, 5), (2, 2, 9)):
        for ths in (np.full(K, 1.0), np.full(K, .6), rng.uniform(.1, 1, K)):
            A = rng.standard_normal((n, dim)); A /= np.linalg.norm(A, axis=1)[:, None]; L = 1.7; c = rng.standard_normal(n); H = L * A.T @ A / n
            xs = np.linalg.lstsq(A.T @ A, A.T @ c, rcond=None)[0]; rs = A @ xs - c; x0, r0 = rng.standard_normal(dim), rng.standard_normal(n); etas = np.cumsum(rng.random(K)) / L; mx = mJ = 0
            for seq in itertools.product(range(n), repeat=K):                      # every sequence of draws
                x, r = x0.copy(), r0.copy(); tot += 1
                for k, j in enumerate(seq):
                    v = x - etas[k] * L * A.T @ r / n; g = ths[k] * etas[k]; rp = (A[j] @ v - c[j] + g * L * r[j]) / (1 + g * L); x = v - g * L * (rp - r[j]) * A[j]; r[j] = rp
                mx = mx + x / n ** K; mJ = mJ + L * A.T @ r / n / n ** K
            e, D = x0 - xs, L * A.T @ (r0 - rs) / n
            for k in range(K):
                et = etas[k]; u = et * L; th = ths[k]; be = 1 - 1 / (n * (1 + th * u)); ev = e - et * D; w = (H @ ev - D) / (1 + th * u); e1 = ev - th * et * w; D1 = D + w / n
                Dm = be * D + (1 - be) * H @ ev; em = ev - n * th * et * (Dm - D); wm = max(wm, np.abs(Dm - D1).max(), np.abs(em - e1).max()); e, D = e1, D1
            worst = max(worst, np.abs(mx - xs - e).max(), np.abs(mJ - (D + L * A.T @ rs / n)).max())
    return [("go2-mean", worst < 1e-12, "NUM exact mean over %d sequences of rows (n = 2, 3, 4, rows not parallel, theta_k = 1, = .6, random at each step): largest difference with the recursion %.1e" % (tot, worst)),
            ("go2-mean", wm < 1e-12, "NUM the momentum form (1 - beta_k = 1/(n(1+theta_k u_k)), gradient at the drifted mean point): largest difference %.1e" % wm)]

# ---------------------------------------------------------------- the limit of many rows
def c_limit():
    from scipy.integrate import solve_ivp
    import mpmath as mp
    mp.mp.dps = 40; worst = 0.0; rat = []; Tb = 5.0; Q = 3.0
    for th, ro, c, u0 in ((1.0, 0, .25, 1.0), (.5, 0, .6, 1.0), (.7, 0, 1.3, .2), (1.0, .6, 1 / 3, .8), (1.0, 1.0, .9, 1.1)):
        ub = u0 + c * Tb; Lam = max(Q * ub, 2.0)
        for q in (.05, .7, 3.0):
            def f(T, z): u = u0 + c * T; w = th * u - ro; D = (z[0] - z[1]) / (1 + w); return [-q * (u * z[1] + w * D), D]
            for z0 in ((1.0, 0.0), (0.3, -1.0)):
                sol = solve_ivp(f, (0, Tb), z0, method="DOP853", rtol=1e-12, atol=1e-13, dense_output=True); errs = []
                for n in (40, 80, 160):
                    e, d = z0; er = 0.0
                    for k in range(int(Tb * n)): u = u0 + c * k / n; e, d = rec(e, d, u, q, n, th - ro / u); z = sol.sol((k + 1) / n); er = max(er, abs(e - z[0]), abs(d - z[1]))
                    C = Tb * (.5 * c * max(Q, 2) + 1.5 * Lam ** 2) * np.exp((2 * Lam + Lam ** 2 / n) * Tb); worst = max(worst, er * n / C); errs.append(er)
                rat += [errs[0] / errs[1], errs[1] / errs[2]]
    # the energy of the limit equation, and the equation of the point alone
    rng = np.random.default_rng(5); wv = 0.0
    for _ in range(200):
        th, m, q = rng.uniform(.3, 1), rng.uniform(2.5, 9), rng.exponential(1.0); al = rng.uniform(1, 2); as_ = m - 2; be = al * (as_ - al); s0 = m * (1 + rng.exponential(2)); z = rng.standard_normal(2); g2, g1 = 1 / (th * m), -as_ * (1 + th) / (th * (m - 1)); h = lambda s: s * (s - 1) / th
        def F(s, z): u = (s - m) / (m * th); a = s / m; return np.array([-q * u / a * (th * z[0] + (a - th) * z[1]), (z[0] - z[1]) / a])
        V = lambda s, z: .5 * (q * h(s) + be) * z[0] ** 2 + .5 * (al * z[0] - q * (g2 * s * s + g1 * s + as_) * z[1]) ** 2
        a = s0 / m; u = (a - 1) / th; b = th * u / a; ub = u - b; g = g2 * s0 ** 2 + g1 * s0 + as_; kp, k = al * b + g / a, as_ * b + g / a; hp = (2 * s0 - 1) / th
        form = -q * ((q * h(s0) * b + al * k - hp / 2) * z[0] ** 2 + q * (h(s0) * ub - g * kp) * z[0] * z[1] + q * g * (as_ - al) * ub * z[1] ** 2)
        H = 1e-6 * s0; f = F(s0, z); G = lambda s, y: sum(p * w for p, w in zip((V(s0 + H, y[0]), V(s0 - H, y[1])), (.5 / H, -.5 / H)))
        def flow(H, z):
            for i in range(8): hh = H / 8; s = s0 + i * hh; k1 = F(s, z); k2 = F(s + hh / 2, z + hh / 2 * k1); k3 = F(s + hh / 2, z + hh / 2 * k2); k4 = F(s + hh, z + hh * k3); z = z + hh / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            return z
        wv = max(wv, abs(G(s0, (flow(H, z), flow(-H, z))) - form) / (abs(form) + V(s0, z)))
    # closed form: s dl'' + (B + q s) dl' + (q/th) (s - m (1 - rho)) dl = 0, B = 1 + m (1 - q)
    wk = 0.0
    for m, th, ro, q, s0 in ((4.0, 1.0, 0, .3, 8.0), (3.0, .5, 0, 1.7, 6.0), (5.0, .5, 0, 9.5, 7.0), (2.0, 1.0, 0, .02, 4.0), (3.0, 1.0, .6, .4, 5.0), (3.0, 1.0, .6, 4.7, 5.0)):
        def f(s, z): w = s / m - 1; u = (w + ro) / th; D = (z[0] - z[1]) / (1 + w); return [-q * (u * z[1] + w * D), D]
        sol = solve_ivp(f, (s0, s0 + 6), (1.0, 0.0), method="DOP853", rtol=1e-13, atol=1e-25); B = 1 + m * (1 - q); rho = (-q + mp.sqrt(mp.mpf(q) ** 2 - 4 * q / th)) / 2; ka = 2 * rho + q; A = (rho * B - q * m * (1 - ro) / th) / ka
        y = [lambda s: mp.exp(rho * s) * mp.hyp1f1(A, B, -ka * s), lambda s: mp.exp(rho * s) * mp.hyperu(A, B, -ka * s)]
        M = mp.matrix([[y[0](s0), y[1](s0)], [mp.diff(y[0], s0), mp.diff(y[1], s0)]]); co = mp.lu_solve(M, mp.matrix([0, m / s0])); s1 = s0 + 6; wk = max(wk, abs(complex(co[0] * y[0](s1) + co[1] * y[1](s1)) - sol.y[1, -1]) / abs(sol.y[:, -1]).max())
    return [("go2-lim", worst <= 1 and 1.8 < min(rat) and max(rat) < 2.2, "NUM error of the limit equation at most %.1e of the bound C/n; halved when n doubles (ratios %.2f to %.2f)" % (worst, min(rat), max(rat))),
            ("go2-last", wv < 1e-5, "NUM derivative of the energy along the limit equation (200 random states) against the formula of the text: relative difference %.1e" % wv),
            ("go2-lim", wk < 1e-7, "NUM Kummer form of the solution against the integrated equation, six cases (q below and above 4/theta, both rules): relative difference %.1e" % wk)]

# ---------------------------------------------------------------- the average kept by the table
def c_table():
    random.seed(2); R = lambda a, b: Fr(random.randint(int(a * 997), int(b * 997)), 997); bad = 0
    for _ in range(300):
        n = random.randint(1, 30); th = R(.1, 1); u = R(.01, 9); t = R(.01, 1); q = n * t; A0 = R(0, 30); a = 1 + th * u; A1 = u * (1 + th + th * u); e, d = R(-3, 3), R(-3, 3); x = e - t * u * d; D = (x - d) / a; e1, d1 = rec(e, d, u, q, n, th)
        bad += (e * e + q * A0 * d * d) - (e1 * e1 + q * A1 * d1 * d1) != t * ((2 * u - n * (A1 - A0)) * d * d + t * u * u * d * d + (2 * u * th * a - t * u * u * th * th - u * (a + th) / n) * D * D)
    worst = 0.0; q = np.exp(np.linspace(np.log(1e-7), 0, 300))
    for n in (2, 7, 50):
        for th in (1.0, .5):
            for tc in (.95, .5, .2):
                c = tc / th; u0 = c * (1 + th) / (2 * (1 - tc)); e, d = np.ones(300), np.zeros(300); qq = q * n; Al = None
                for k in range(60 * n): u = u0 + c * k / n; e, d = rec(e, d, u, qq, n, th); Al = u * (1 + th + th * u); worst = max(worst, (e * e + qq * Al * d * d).max())
        for ro, c in ((.6, 1 / 3), (.6, .9), (1.0, .5)):
            u0 = max(c * (2 - ro) / (2 * (1 - c)), ro * n / (n - 1)); e, d = np.ones(300), np.zeros(300); qq = q * n
            for k in range(60 * n): u = u0 + c * k / n; e, d = rec(e, d, u, qq, n, 1 - ro / u); worst = max(worst, (e * e + qq * (u * (u + 2 - ro) - ro) * d * d).max())
    return [("go2-table", bad == 0 and worst <= 1 + 1e-12, "EXACT identity of the energy e^2 + q A dl^2 (300 rational states); NUM largest energy / initial energy over n = 2, 7, 50, theta c = .95, .5, .2 (rule i), rho = .6, 1 (rule ii): %.6f" % worst)]

# ---------------------------------------------------------------- the last point: exact certificates
def forms_exact(case, rule):
    """polynomial entries (x^2, x dl, dl^2) of a positive multiple of (1 + sigma) V_k - V_{k+1}, computed from the recursion itself (x = drifted point), and the reduced ones.
    rule "th": own step th u, 1/2 <= th <= 1 constant;  rule "rho": own step u - rho, 0 <= rho <= 1 constant. nu = 1 + own step = s/m in both, so u = (s - m (1 - rho))/(m th)"""
    from sympy import ring, QQ
    Rg, s, m, z, ep, t = ring("s,m,z,ep,t", QQ); one = Rg(1); th, rho = (z, 0 * one) if rule == "th" else (one, z); M1, as_, B, Bu, P = m - 1, m - 2, s - m, s - m * (1 - rho), 1 + th - rho
    G = lambda x: M1 * x * x - (as_ * m * P + (2 * m - 1) * ep) * x + as_ * m * (th * M1 + ep * P) + ep * ep * m      # theta m (m-1) g
    if case == "A": An, Ad, C = 2 * m * m - 2, m * m, 0; H = lambda x: x * (x - 1) * M1 ** 2                          # alpha = An/Ad, theta (m-1)^2 h
    else: An, Ad, C = Rg(1), Rg(1), 8; H = lambda x: x * (M1 * x + th * M1 - m * P * (m - 3)) * M1
    be = An * (Ad * as_ - An); sq = lambda p, r, w: (w * p * p, 2 * w * p * r, w * r * r); add = lambda u, v, k=1: tuple(a + k * b for a, b in zip(u, v))
    # multiples: e = (m th x + t Bu dl)/(m th); e_+ = ((s - t B) x + t B dl)/s; dl_+ = (ep m x + (s - ep m) dl)/s; common factor 2 ep^2 th^3 m^2 (m-1)^2 Ad^2 s^2
    E0, E1, D1 = (m * th, t * Bu), (s - t * B, t * B), (ep * m, s - ep * m)
    V0 = add(sq(*E0, ep * (t * H(s) * Ad ** 2 + ep * th * be * M1 ** 2)), sq(ep * An * M1 * E0[0], ep * An * M1 * E0[1] - t * Ad * G(s), th))
    Gp = G(s + ep); V1 = add(sq(*E1, ep * (t * H(s + ep) * Ad ** 2 + ep * th * be * M1 ** 2) * th ** 2 * m ** 2), sq(ep * An * th * m * M1 * E1[0] - t * Ad * Gp * D1[0], ep * An * th * m * M1 * E1[1] - t * Ad * Gp * D1[1], th))
    K = add(tuple((s * s + C * ep) * a for a in V0), V1, -1); f = ep * th * m ** 2 * (Ad * t if case == "A" else 1), ep * t ** 2 * (Ad * M1 if case == "A" else 1), ep ** 2 * t ** 2 * th * m ** 2 * (t * Ad ** 2 if case == "A" else 1)
    out = []
    for p, d in zip((K[0], K[2], 4 * K[0] * K[2] - K[1] ** 2), f): qu, r = divmod(p, d); assert r == 0; out.append(qu)               # exact division by an explicit positive factor
    return out
def c_cert(case, rule):
    from sympy import ring, QQ
    t0 = time.time(); polys = forms_exact(case, rule); R2, S, y, z, N, w = ring("S,y,z,N,w", QQ)
    # s = 2 m + S/md, m = mn/md, theta = (1+z)/(1+2z) or rho = 1/(1+z), 1/n = 1/(5+N), t = 1/(1+w), all new variables >= 0;  A: m = 4 + y;  B: m = (4+3y)/(1+y)
    mn, md = (4 + y, R2(1)) if case == "A" else (4 + 3 * y, 1 + y); (tn, td), ed, wd = (1 + z, 1 + 2 * z) if rule == "th" else (R2(1), 1 + z), N + 5, 1 + w; cnt = []; neg = 0
    def pw(x, k):
        o = [R2(1)]
        for _ in range(k): o.append(o[-1] * x)
        return o
    for p in polys:
        X = [max(k[i] for k in p) for i in range(5)]; top = max(k[0] + k[1] for k in p); Ps, Pm, Pd, Tn, Td, Ed, Wd = pw(2 * mn + S, X[0]), pw(mn, X[1]), pw(md, top), pw(tn, X[2]), pw(td, X[2]), pw(ed, X[3]), pw(wd, X[4]); grp = {}; o = R2(0)
        for (a, b, c, e, f), v in p.items(): grp.setdefault((c, e, f), []).append((a, b, v))
        for (c, e, f), li in grp.items():
            acc = R2(0)
            for a, b, v in li: acc += Ps[a] * Pm[b] * (Pd[top - a - b] * v)
            o += acc * (Tn[c] * Td[X[2] - c] * Ed[X[3] - e] * Wd[X[4] - f])
        cnt.append(len(o)); neg += sum(v < 0 for v in o.values())
    what = "theta c <= 1/4: V_{k+1} <= V_k" if case == "A" else "1/4 <= theta c <= 1/3: V_{k+1} <= (1 + 8/(n s_k^2)) V_k"
    return [("go2-last (%s)" % case, neg == 0, "EXACT own step %s, %s; %d, %d, %d monomials in the x^2 entry, the dl^2 entry and the determinant, %d negative coefficients (%.0f s)" % ("theta u" if rule == "th" else "u - rho", what, *cnt, neg, time.time() - t0))]
def c_poly():
    """the polynomials of forms_exact against the energy as the text defines it, evaluated on the recursion at random rational states"""
    random.seed(7); R = lambda a, b: Fr(random.randint(int(a * 60), int(b * 60)), 60); bad = tot = 0
    for case, rule in itertools.product("AB", ("th", "rho")):
        ps = forms_exact(case, rule)
        for _ in range(3):
            m = R(4, 9) if case == "A" else R(3, 4); z = R(.5, 1) if rule == "th" else R(0, 1); th, ro = (z, Fr(0)) if rule == "th" else (Fr(1), z); s0 = m * R(2, 9); ep = Fr(1, random.randint(5, 60)); t = R(.01, 1); q = t / ep; al = 2 - 2 / m ** 2 if case == "A" else Fr(1); be = al * (m - 2 - al)
            g2 = 1 / (th * m); g1 = -((m - 2) * (1 + th - ro) / th + (2 * m - 1) * ep * g2) / (m - 1); g0 = m - 2 - ep * g1 - ep ** 2 * g2; eta = Fr(-1) if case == "A" else th - m * (1 + th - ro) * (m - 3) / (m - 1); sg = 0 if case == "A" else 8 * ep / s0 ** 2
            V = lambda s, e, d: ((q * s * (s + eta) / th + be) * e * e + (al * e - q * (g2 * s * s + g1 * s + g0) * d) ** 2) / 2
            def form(y, d): u = (s0 / m - 1 + ro) / th; e = y + t * u * d; e1, d1 = rec(e, d, u, q, 1 / ep, (s0 / m - 1) / u); return (1 + sg) * V(s0, e, d) - V(s0 + ep, e1, d1)
            k11, k22 = form(1, 0), form(0, 1); k12 = form(1, 1) - k11 - k22; N = 2 * ep ** 2 * th ** 3 * m ** 2 * (m - 1) ** 2 * s0 ** 2 * (m ** 4 if case == "A" else 1); A2 = m * m if case == "A" else 1
            f = ep * th * m ** 2 * (A2 * t if case == "A" else 1), ep * t ** 2 * (A2 * (m - 1) if case == "A" else 1), ep ** 2 * t ** 2 * th * m ** 2 * (t * A2 ** 2 if case == "A" else 1)
            for p, w, v in zip(ps, f, (k11 * N, k22 * N, (4 * k11 * k22 - k12 ** 2) * N * N)): pw = [[v_ ** i for i in range(40)] for v_ in (s0, m, z, ep, t)]; x = sum(Fr(int(co.numerator), int(co.denominator)) * pw[0][a] * pw[1][b] * pw[2][c] * pw[3][d] * pw[4][e] for (a, b, c, d, e), co in p.items()); tot += 1; bad += x * w != v
    return [("go2-last", bad == 0, "EXACT the polynomials of the four certificates are the energy of the text along the recursion: %d of %d values equal at random rational states" % (tot - bad, tot))]
def c_bound():
    q0 = np.exp(np.linspace(np.log(1e-8), 0, 400)); lo = {"A": 9e9, "B": 9e9}
    for th, ro in ((1.0, 0), (.75, 0), (.5, 0), (1.0, .6), (1.0, 1.0)):
        for tc in (1 / 12, 1 / 8, 1 / 5, 1 / 4, .28, .3, 1 / 3):
            for n, P in ((5, 160), (8, 120), (30, 60), (200, 15)):
                for a0 in (2.0, 4.0):
                    m = 1 / tc; c = tc / th; u0 = (a0 - 1 + ro) / th; s0 = m * a0; q = n * q0; e, d = np.ones(400), np.zeros(400); case = "A" if tc <= .25 else "B"; al = 2 - 2 / m ** 2
                    for k in range(P * n):
                        u = u0 + c * k / n; e, d = rec(e, d, u, q, n, th - ro / u)
                        if k % (1 + n // 8) == 0:
                            s = s0 + (k + 1) / n; b = (s0 * (s0 - 1) * q + th * al * (m - 2)) / (s * (s - 1)) if case == "A" else 4 * (s0 * (s0 + 1) * q + th * (m - 2)) / (s * (s - 5 / 3)); lo[case] = min(lo[case], (b / (q * e * e + 1e-300)).min())
    return [("go2-last", min(lo.values()) >= 1, "NUM the bounds of the theorem on the recursion (400 modes, theta 1, .75, .5 and rho .6, 1, n = 5, 8, 30, 200): smallest bound / value %.2f in (A), %.2f in (B)" % (lo["A"], lo["B"]))]

def c_small():
    """outside the certificate: n theta >= 1/2 is needed (equal rows, q = n); above it the bound of the theorem is tried; sharp directions"""
    random.seed(5); bad = below = 0
    for _ in range(2000):
        n = random.randint(1, 40); th = Fr(random.randint(1, 60), random.choice((60, 600))); u = Fr(random.randint(1, 60000), random.randint(1, 60)); a = 1 + th * u
        A, B = rec(Fr(1), Fr(0), u, Fr(n), n, th), rec(Fr(0), Fr(1), u, Fr(n), n, th); tr, de = A[0] + B[1], A[0] * B[1] - B[0] * A[1]; neg = 1 + tr + de < 0; below += neg
        bad += neg != (u * (1 - 2 * n * th) > 4 * n - 2) or not (0 <= de < 1 and 1 - tr + de > 0)      # one root below -1 iff the characteristic polynomial is negative at -1
    q0 = np.concatenate([np.exp(np.linspace(np.log(1e-8), 0, 100)), np.linspace(.3, 1, 20)]); lo = 9e9; big = 0.0
    with np.errstate(all="ignore"):
        for n, th, P in ((1, .45, 400), (2, .22, 200), (1, .5, 150), (1, 1.0, 150), (2, .25, 80), (2, .5, 80), (2, 1.0, 80), (4, .125, 40), (4, .3, 40), (16, 1 / 32, 10)):
            for tc in (1 / 12, 1 / 4, 1 / 3):
                m = 1 / tc; c = tc / th; u0 = 1 / th; s0 = 2 * m; q = n * q0; e, d = np.ones(120), np.zeros(120); al = 2 - 2 / m ** 2
                for k in range(P * n):
                    e, d = rec(e, d, u0 + c * k / n, q, n, th); s = s0 + (k + 1) / n
                    if n * th > .499: b = (s0 * (s0 - 1) * q + th * al * (m - 2)) / (s * (s - 1)) if tc <= .25 else 4 * (s0 * (s0 + 1) * q + th * (m - 2)) / (s * (s - 5 / 3)); lo = min(lo, (b / (q * e * e + 1e-300)).min())
                if n * th < .499 and tc > .3: big = max(big, 0) if not np.abs(e).max() > 1e6 else big + 1
    om = [[-np.roots([1, x, x / th]).real.max() * th for x in (1 / th, 4 / th, 40 / th, 400 / th)] for th in (1.0, .5)]
    return [("go2-last", bad == 0 and below > 100, "EXACT n equal rows (q = n): one step has an eigenvalue below -1 iff u (1 - 2 n theta) > 4 n - 2: %d random rational cases, %d of them unstable, %d disagreements" % (2000, below, bad)),
            ("go2-last", lo >= 1 and big == 2, "NUM outside the certificate (theta c = 1/3): the mean diverges for n theta = .45, .44 (%d of 2 cases above 1e6); for n theta >= 1/2 (n = 1, 2, 4, 16, theta down to 1/32) smallest bound / value %.3f" % (big, lo)),
            ("go2-last (c)", max(abs(o[0] - .5) + abs(o[1] - 2) for o in om) < 1e-6 and max(abs(o[3] - 1) for o in om) < .02, "NUM decay per pass at a large step in units of 1/theta, q theta = 1, 4, 40, 400: %s (q theta/2 up to 4, then 1)" % ", ".join("%.3f" % x for x in om[0]))]

# ---------------------------------------------------------------- only if; exponents
def c_onlyif():
    from scipy.special import jv, gamma
    tau = np.linspace(.05, 12, 240); Lam = lambda nu, x: gamma(nu + 1) * (2 / x) ** nu * jv(nu, x); w = 0.0
    rr = []
    for m, th, ro in ((4.0, 1.0, 0), (3.0, .5, 0), (2.0, 1.0, 0), (1.0, .5, 0), (3.0, 1.0, .6)):
        for n in (2, 4):
            er = []
            for T in (1500, 3000):
                c = 1 / (m * th); u0 = (1 + ro) / th; s0 = 2 * m; K = T * n; q = th * tau ** 2 / (s0 + K / n) ** 2; e, d = np.ones(240), np.zeros(240)
                for k in range(K): u = u0 + c * k / n; e, d = rec(e, d, u, q, n, th - ro / u)
                er.append(np.abs(e - Lam(m / 2 - 1, tau)).max())
            w = max(w, er[1]); rr.append(er[0] / er[1])
    x = np.linspace(.01, 40, 8001); Sm = lambda m: ((x * Lam(m / 2 - 1, x)) ** 2).max(); S = [Sm(m) for m in (3, 4, 6, 8)]; ra = [(2 - 2 / m ** 2) * (m - 2) / Sm(m) for m in np.linspace(4, 60, 113)]; sg = [th * c * np.e * Sm(1 / (th * c)) for c in (1 / 3, .25, .125) for th in (1, .75, .5)]
    # exponents beyond theta c = 1/3: predicted (1 + 1/(theta c))/2
    ex = []; n = 4
    for tc in (1 / 4, 1 / 3, 1 / 2, 1.0):
        q = np.exp(np.linspace(np.log(1e-9), np.log(n), 3000)); e, d = np.ones(3000), np.zeros(3000); v = []
        for k in range(4000 * n):
            e, d = rec(e, d, 1 + tc * k / n, q, n, 1.0)
            if k + 1 in (1000 * n, 4000 * n): v.append((q * e * e).max())
        ex.append(np.log(v[0] / v[1]) / np.log(4))
    return [("go2-last", w < .02 and 1.9 < min(rr) and max(rr) < 2.1 and abs(S[0] - 1) < 1e-3, "NUM profile at q = theta tau^2/s_K^2 against Lambda(tau) = Gamma(m/2)(2/tau)^(m/2-1) J_(m/2-1)(tau), m = 4, 3, 2, 1 and 3 with rho = .6, tau <= 12: largest difference %.1e at T = 3000, halved when T doubles (%.2f to %.2f)" % (w, min(rr), max(rr))),
            ("go2-last", max(ra) < 5.5, "NUM S(m) = sup tau^2 Lambda^2 = %.3f, %.3f, %.3f, %.3f for m = 3, 4, 6, 8; constant of (A) / best constant between %.2f and %.2f for 4 <= m <= 60; theta S x e c between %.3f and %.3f (theta 1, .75, .5, c 1/3, 1/4, 1/8)" % (*S, min(ra), max(ra), min(sg), max(sg))),
            ("go2-last", max(abs(a - b) for a, b in zip(ex, (2, 2, 1.5, 1))) < .05, "NUM exponent of the value of the mean, T from 1000 to 4000, theta c = 1/4, 1/3, 1/2, 1: %.2f %.2f %.2f %.2f (derived 2, 2, 1.5, 1)" % tuple(ex))]

# ---------------------------------------------------------------- constant step, constant momentum
def c_const():
    from scipy.optimize import brentq
    rng = np.random.default_rng(3); w = 0.0
    for _ in range(300):
        n = rng.integers(1, 50); th = rng.uniform(.2, 1); u = rng.exponential(5); q = rng.uniform(0, n); M = np.array([rec(1.0, 0.0, u, q, n, th), rec(0.0, 1.0, u, q, n, th)]).T; a = 1 + th * u; r = np.sort_complex(n * (1 - np.linalg.eigvals(M).astype(complex))); p = np.sort_complex(np.roots([a, -(1 + (th + 1 / n) * q * u), q * u]).astype(complex)); w = max(w, np.abs(np.poly(r) - np.poly(p)).max() / (1 + np.abs(p).max() ** 2))
    best = []
    for th in (1.0, .5):                                                  # best constant step for all modes q >= q_min, n = 1000 rows
        for qm in (1e-2, 1e-4):
            q = np.exp(np.linspace(np.log(qm), np.log(1000), 2000)); f = lambda u: np.min([np.roots([1 + th * u, -(1 + (th + .001) * x * u), x * u]).real.min() for x in q[::20]] + [np.roots([1 + th * u, -(1 + (th + .001) * qm * u), qm * u]).real.min()])
            al = (th + .001) * qm; uc = brentq(lambda u: (1 + al * u) ** 2 - 4 * qm * u * (1 + th * u), 1e-3, 1 / np.sqrt(qm)); rc = np.sqrt(qm * uc / (1 + th * uc)); best += [f(uc * (1 - 1e-9)) / rc, max(f(u) for u in uc * np.exp(np.linspace(np.log(.1), np.log(6), 41))) / rc, uc * 2 * np.sqrt(th * qm), rc / np.sqrt(qm / th)]
    e137 = (8 / (np.pi * 1e-6)) ** (1 / 3); e9 = brentq(lambda x: 2 * x - 2 * np.log(1 + x) - np.log(1e6), 1, 30)
    # constant beta: k sup_l l e_k^2 >= 1/(2 e alpha)
    lo = 9e9
    for be in (0.0, .9, .99):
        for al in (.1, .9):
            K = int(1000 / (1 - be)); l = np.exp(np.linspace(np.log(1e-9), 0, 800)); x, J = np.ones(800), np.zeros(800)
            for k in range(K): J = be * J + (1 - be) * l * x; x = x - al * J
            lo = min(lo, K * (l * x * x).max() * 2 * np.e * al)
    return [("go2-const", w < 1e-9 and max(abs(b - 1) for b in best[::4]) < 1e-3 and max(best[1::4]) < 1.0001, "NUM constant step, eigenvalues %.0e; slowest rate over all modes q >= q_min at the double root u_* of q_min / rate of that root %.4f to %.4f, largest over 41 other steps %.4f; u_* 2 sqrt(theta q_min) = %.2f %.2f %.2f %.2f, rate / sqrt(q_min/theta) = %.2f %.2f %.2f %.2f (theta, q_min) = (1, .01) (1, .0001) (.5, .01) (.5, .0001)" % (w, min(best[::4]), max(best[::4]), max(best[1::4]), *best[2::4], *best[3::4])),
            ("go2-const", abs(e137 - 136.6) < .1 and abs(e9 - 9.2) < .1, "NUM passes x sqrt(q) to 1e-6 in value, one mode: %.1f with the growing step (slope 1/4), %.2f at the critical constant step" % (e137, e9)),
            ("go2-adam", lo > .98, "NUM momentum with constant beta (0, .9, .99) and step alpha (.1, .9): smallest k sup_l l e_k^2 x 2 e alpha = %.3f (limit at least 1)" % lo)]

# ---------------------------------------------------------------- the variance
def c_orth():
    from scipy.integrate import solve_ivp, quad
    def f(T, z, th, c, u0):                                               # many orthogonal rows, one coordinate: X = E x^2, Y = E x g, Z = E g^2, then the average int eta x (moments with W)
        u = u0 + c * T; a = 1 + th * u; X, Y, Z, WW, WX, WG = z; b = th * u; V = (X + 2 * b * Y + b * b * Z) / a ** 2; P = (WX + b * WG) / a
        return [-2 * u * Y + V - X, -u * Z + V - Y, V - Z, 2 * u * WX, u * X - u * WG + P - WX, u * Y + P - WG]
    out = []; T1, T2 = 1e4, 1e5
    for c in (.25, 1 / 3, .4, .5, 1.0):
        z = solve_ivp(f, (0, T2), (1, 0, 0, 0, 0, 0), args=(1.0, c, 1.0), method="LSODA", rtol=1e-9, atol=1e-30, t_eval=(T1, T2)).y; av = z[3] / (np.array([T1, T2]) + c * np.array([T1, T2]) ** 2 / 2) ** 2; out += [np.log10(z[0, 0] / z[0, 1]), np.log10(av[0] / av[1])]
    pred = []
    for c in (.25, 1 / 3, .4, .5, 1.0): r = 1 / c - 1; pred += [2 * r / 3, min(4, 1 + 2 * r / 3)]
    dv = solve_ivp(f, (0, 40), (1, 0, 0, 0, 0, 0), args=(.5, .5, 2.0), method="LSODA", rtol=1e-9, atol=1e-30).y[0, -1]
    m2 = quad(lambda x: np.exp(-x) * (1 - x) ** 2, 0, 60)[0]; ml = quad(lambda x: np.exp(-x) * np.log(abs(1 - x)), 0, 1)[0] + quad(lambda x: np.exp(-x) * np.log(abs(1 - x)), 1, 60)[0]
    return [("go2-var", max(abs(a - b) for a, b in zip(out, pred)) < .05, "NUM orthogonal rows, exact second moments, n -> infinity, exponents in T (last point | average) at slopes 1/4, 1/3, 2/5, 1/2, 1: " + ", ".join("%.2f | %.2f" % tuple(out[i:i + 2]) for i in range(0, 10, 2)) + "; derived " + ", ".join("%.2f | %.2f" % tuple(pred[i:i + 2]) for i in range(0, 10, 2))),
            ("go2-var", abs(m2 - 1) < 1e-9 and abs(ml + .697) < 1e-3 and dv > 1e3, "NUM large steps: E(1-t)^2 = %.4f, E log|1-t| = %.3f (t = wait in passes); theta = 1/2, theta c = 1/4: E F(x_K) is multiplied by %.1e in 40 passes" % (m2, ml, dv))]
def c_sim(_=0):
    n, d, T, R = 400, 100, 40, 96; X = np.random.default_rng(7).standard_normal((n, d)) / np.arange(1, d + 1) ** 2.0; A = X / np.linalg.norm(X, axis=1)[:, None]; H = A.T @ A / n; l, U = np.linalg.eigh(H); x0 = np.ones(d) / np.sqrt(d); f0 = .5 * x0 @ H @ x0; out = []; ok = True; idx = np.arange(R)
    for th, c, order in ((1.0, .25, "iid"), (1.0, 1 / 3, "iid"), (1.0, .5, "iid"), (1.0, .25, "perm"), (.5, .5, "perm")):
        rng = np.random.default_rng(11); x = np.tile(x0, (R, 1)); s = np.zeros((R, n)); J = np.zeros((R, d)); k = 0; e, dl = U.T @ x0, np.zeros(d); q = n * l
        for p in range(T):
            js = np.argsort(rng.random((R, n)), 1) if order == "perm" else rng.integers(0, n, (R, n))
            for i in range(n):
                u = 1 / th + c * k / n; a = 1 + th * u; j = js[:, i]; aj = A[j]; x -= u * J; mm = (np.einsum("ij,ij->i", aj, x) - s[idx, j]) / a; x -= (th * u * mm)[:, None] * aj; s[idx, j] += mm; J += (mm / n)[:, None] * aj; e, dl = rec(e, dl, u, q, n, th); k += 1
        Ev = .5 * np.einsum("ij,jk,ik->i", x, H, x).mean(); mean = .5 * (l * e * e).sum(); xb = x.mean(0); mr = .5 * xb @ H @ xb; mr -= (Ev - mr) / (R - 1); out.append((Ev / f0, mean / f0, mr / f0)); ok &= order == "perm" or abs(mr / mean - 1) < .25
    return [("go2-var", ok, "NUM the method itself, spectrum 1/j^4, n = 400, pass 40, %d runs, in units of 1e-5 F(x_0): E F | value of the mean point by the recursion | from the runs: independent draws, slopes 1/4, 1/3, 1/2: %s; random orders (theta, c) = (1, 1/4), (1/2, 1/2): %s" % (R, "; ".join("%.1f | %.1f | %.1f" % tuple(1e5 * v for v in o) for o in out[:3]), "; ".join("%.1f | %.1f | %.1f" % tuple(1e5 * v for v in o) for o in out[3:])))]

# ---------------------------------------------------------------- exchangeable rows: a_i.a_j = -rho, one flat mode q = 1 - (n-1) rho, start along it, zero table, zero residual
def c_exid():
    """derivative of G = E xi^2 + u^2 E zeta^2 (Proposition go2-iid), random rational states; the quadratic form of the last step"""
    random.seed(4); R = lambda a, b: Fr(random.randint(int(a * 997), int(b * 997)), 997); bad = 0
    for _ in range(300):
        u, c, k, X, Y, Z = R(.1, 50), R(.05, 2), R(-2, 2), R(0, 4), R(-2, 2), R(0, 4); nu = 1 + u; P = (X + 2 * u * Y + u * u * Z) / nu ** 2; dX = -2 * u * Y + k * k + P - X; dZ = k * k / u ** 2 + P - Z
        bad += dX + u * u * dZ + 2 * c * u * Z != 2 * k * k + 2 * c * u * Z - 2 * u / nu ** 2 * (X + 2 * u * Y + u * u * Z)
    lm = np.linalg.eigvalsh(np.array([[1, -.5], [-.5, 1 / 3]]))[0]
    return [("go2-iid", bad == 0 and lm > 1 / 16, "EXACT identity for the derivative of G (300 rational states); smallest eigenvalue of the last quadratic form %.4f > 1/16" % lm)]
def mul(p, q, n): return p[0] * q[0], p[0] * q[1] + p[1] * q[0] + n * p[1] * q[1]
def add(p, q, k=1.0): return p[0] + k * q[0], p[1] + k * q[1]
def exch(n, c, th, u0, q, Ts, ro=0.0):
    """exact second moments, matrices a I + b J (pairs): 2 n T^2 E(F - F_*)/(L |x_0-x_*|^2) for the last point and for the average of the drifted points with weights ~ step"""
    r = (1 - q) / (n - 1); o = np.zeros_like(q); X = (o, q / n); Y = Z = AA = AX = AR = (o, o); SU = 0.0; ks = {int(T * n): T for T in Ts}; out = []
    for k in range(max(ks)):
        u = u0 + c * k / n; g = th * u - ro; nu = 1 + g; D = (u / n * (1 + r), -u / n * r); DY, DZ = mul(D, Y, n), mul(D, Z, n); X = add(add(X, DY, -2), mul(DZ, D, n)); Y = add(Y, DZ, -1); AX = add(AX, mul(AR, D, n), -1)
        AA = add(add(AA, AX, 2 * u), X, u * u); AX = add(AX, X, u); AR = add(AR, Y, u); SU += u; C = (-g * (1 + r), g * r); E, G, AE = add(X, Y, -1), add(Y, Z, -1), add(AX, AR, -1)
        pi = (X[0] + X[1] - 2 * (Y[0] + Y[1]) + Z[0] + Z[1]) / nu ** 2; w = 1 / (n * nu); CE = mul(C, E, n)
        X, Y, Z = add(add(X, CE, 2 * w), mul(C, C, n), pi / n), add(add(add(Y, E, w), mul(C, G, n), w), C, pi / n), add(add(Z, G, 2 * w), (1 + o, o), pi / n); AX = add(AX, mul(AE, C, n), w); AR = add(AR, AE, w)
        if k + 1 in ks: T = ks[k + 1]; out.append((n * T * T * (X[0] + X[1]).max(), n * T * T * ((AA[0] + AA[1]) / SU ** 2).max()))
    return np.array(out)
def c_exch(c):
    q = np.exp(np.linspace(np.log(2e-5), 0, 160)); Ts = (10, 20, 40, 80, 160); o = exch(400, c, 1.0, 1.0, q, Ts); n, K = 5, 7; rng = np.random.default_rng(6); w = 0.0
    if c == .25:                                                          # the reduction against the full second-moment matrix, n = 5
        for qq in (.3, .05):
            r = (1 - qq) / (n - 1); Gm = (1 + r) * np.eye(n) - r; M = np.zeros((2 * n, 2 * n)); M[:n, :n] = qq / n
            for k in range(K * n):
                u = 1 + c * k / n; nu = 1 + u; N = np.zeros_like(M)
                for j in range(n):
                    B = np.eye(2 * n); B[:n, n:] = -u / n * Gm; V = np.eye(2 * n); row = np.zeros(2 * n); row[j], row[n + j] = 1 / nu, -1 / nu; V[:n] -= u * np.outer(Gm[:, j], row); V[n + j] += row; B = V @ B; N += B @ M @ B.T / n
                M = N
            w = max(w, abs(exch(n, c, 1.0, 1.0, np.array([qq]), (K,))[0, 0] / (K * K * np.trace(M[:n, :n])) - 1))
    lim = {.125: (3, .06), .25: (30, .3), 1 / 3: (100, 1), .4: (200, 3), .5: (400, 8)}[c]
    return [("go2-iid", w < 1e-10 and o[-1, 0] > lim[0], "NUM exchangeable rows, n = 400, independent draws, exact second moments, slope %.3f: sup over q of 2nT^2 E(F-F_*)/(L|x_0-x_*|^2) at T = 10, 20, 40, 80, 160: last point %s; average with weights ~ step %s%s" % (c, " ".join("%.1f" % v for v in o[:, 0]), " ".join("%.1f" % v for v in o[:, 1]), "; reduction against full matrices %.0e" % w if c == .25 else ""))]
def c_exlim():
    from scipy.integrate import solve_ivp, quad
    from scipy.special import jv, gamma
    Lam = lambda nu, x: gamma(nu + 1) * (2 / x) ** nu * jv(nu, x); pred = {}; got = {}
    for c in (.25, .125):
        m = 1 / c; r = m - 1; kf = lambda y: Lam(m / 2 - 1, y) - Lam(m / 2, y); ta = np.linspace(2, 12, 101); v = [t * t * 4 / 3 * quad(lambda x: kf(t * x) ** 2 * x ** (2 * r / 3), 1e-9, 1)[0] for t in ta]; pred[c] = max(v); t0 = ta[int(np.argmax(v))]
        def f(T, z, q):
            u = 1 + c * T; nu = 1 + u; S, R, X, Y, Z = z; k = u * (S - R) / nu; P = (X + 2 * u * Y + u * u * Z) / nu ** 2; return [-u * q * (R + k / u), k / u, -2 * u * Y + k * k + P - X, -u * Z - k * k / u + P - Y, k * k / u ** 2 + P - Z]
        got[c] = [max(q * T * T * (z[0] ** 2 + z[2]) for q in (np.array([.8, .9, 1, 1.1, 1.25]) * t0 / (T + 2 * m)) ** 2 for z in [solve_ivp(f, (0, T), (1, 0, 0, 0, 0), args=(q,), method="LSODA", rtol=1e-8, atol=1e-16).y[:, -1]]) / T for T in (80, 160, 320)]
    return [("go2-iid", all(abs(got[c][-1] / pred[c] - 1) < .08 for c in pred), "NUM n -> infinity: (sup over q of 2nT^2 E(F-F_*)/(L|x_0-x_*|^2))/T for the last point at T = 80, 160, 320: %s at slope 1/4 (derived limit %.3f), %s at 1/8 (derived %.4f)" % (" ".join("%.3f" % v for v in got[.25]), pred[.25], " ".join("%.4f" % v for v in got[.125]), pred[.125]))]
def exsim(n, c, th, q, T, R, order, seed=0):
    """the method itself on exchangeable rows, R runs side by side (scores and table; drift applied lazily): E F and the value of the mean, same units"""
    rng = np.random.default_rng(seed); u0 = 1 / th; rh = (1 - q) / (n - 1); base = np.full((R, n), np.sqrt(q / n)); r = np.zeros((R, n)); Ul = np.zeros((R, n)); U = 0.0; C = np.zeros(R); S = np.zeros(R); I = np.arange(R); k = 0
    for p in range(T):
        js = np.argsort(rng.random((R, n)), 1) if order == "perm" else rng.integers(0, n, (R, n))
        for i in range(n):
            u = u0 + c * k / n; b = th * u; U += u / n; C = C + rh * u / n * S; j = js[:, i]; rj = r[I, j]; sj = base[I, j] - (1 + rh) * rj * (U - Ul[I, j]) + C; g = (sj - rj) / (1 + b); C = C + b * rh * g; S = S + g; r[I, j] = rj + g; base[I, j] = sj - b * g - C; Ul[I, j] = U; k += 1
    x = base - (1 + rh) * r * (U - Ul) + C[:, None]; return n * T * T * (x ** 2).mean(), n * T * T * x.mean() ** 2, np.median((x ** 2).mean(1)) * n * T * T
def c_experm(T):
    o = {}
    for th, c, order in ((1.0, .25, "perm"), (1.0, .5, "perm"), (.5, .5, "perm"), (1.0, .25, "iid")):
        s = T + 2 / (th * c); o[(th, c, order)] = np.array([exsim(200, c, th, th * ta ** 2 / s ** 2, T, 80, order) for ta in (1.5, 2.2, 3, 4.5, 6)]).max(0)
    return [("go2-iid", all(v[0] < 1.3 * v[1] + .3 for k, v in o.items() if k[2] == "perm"), "NUM exchangeable rows, the method itself, n = 200, T = %d, 80 runs, largest over five q, E F | value of the mean: random orders, (theta, c) = (1, 1/4) %.2f | %.2f, (1, 1/2) %.2f | %.2f, (1/2, 1/2) %.2f | %.2f; independent draws, (1, 1/4) %.1f | %.2f" % (T, *[x for v in o.values() for x in v[:2]]))]
def c_orths():
    """orthogonal rows, slope 1/4, n = 400: exact mean of the value and what 64 runs see"""
    n, R, T, c = 400, 64, 40, .25; o = exch(n, c, 1.0, 1.0, np.array([1.0]), (T,))[0, 0] / T ** 2; v = np.median([exsim(n, c, 1.0, 1.0, T, R, "iid", s)[0] / T ** 2 for s in range(5)]); p = exsim(n, c, 1.0, 1.0, T, R, "perm")[0] / T ** 2
    return [("go2-var", abs(o - .0209) < 1e-3 and v < 1e-3, "NUM orthogonal rows, slope 1/4, n = 400, pass 40: exact E(F-F_*)/(F(x_0)-F_*) = %.1e; average of 64 runs, median of five such experiments: %.0e; random orders %.0e" % (o, v, p))]

# ---------------------------------------------------------------- other laws of the visits
def orders(rng, R, n, T, law):
    """rows visited, pass by pass, R runs: "iid", "perm" (fresh random order), or a number w: one visit per pass at the time phase_i + w (U - 1/2), reflected into the pass (first pass: random order)"""
    ph = rng.random((R, n))
    for p in range(T):
        if law == "iid": yield rng.integers(0, n, (R, n))
        elif law == "cyc": yield np.argsort(ph, 1)                       # the same random order at every pass
        elif law == "perm" or p == 0: yield np.argsort(rng.random((R, n)), 1)
        else: yield np.argsort(np.abs(1 - np.abs(1 - np.abs(ph + law * (rng.random((R, n)) - .5)))), 1)
def exlaw(n, u0, c, own, q, T, R, law):
    """the method on exchangeable rows, modes q (array): at each pass the means over runs and rows of the score, of the stored score, of the squared score (start 1, 0, 1)"""
    rng = np.random.default_rng(3); q = np.atleast_1d(q)[:, None]; Q = len(q); rh = (1 - q) / (n - 1); base = np.ones((Q, R, n)); r = np.zeros((Q, R, n)); Ul = np.zeros((R, n)); U = 0.0; C = np.zeros((Q, R)); S = np.zeros((Q, R)); I = np.arange(R); k = 0; out = [(np.ones(Q), np.zeros(Q), np.ones(Q))]
    for js in orders(rng, R, n, T, law):
        for i in range(n):
            u = u0 + c * k / n; b = own(u); U += u / n; C = C + rh * u / n * S; j = js[:, i]; rj = r[:, I, j]; sj = base[:, I, j] - (1 + rh) * rj * (U - Ul[I, j]) + C; g = (sj - rj) / (1 + b); C = C + b * rh * g; S = S + g; r[:, I, j] = rj + g; base[:, I, j] = sj - b * g - C; Ul[I, j] = U; k += 1
        x = base - (1 + rh)[:, :, None] * r * (U - Ul) + C[:, :, None]; out.append((x.mean((1, 2)), r.mean((1, 2)), (x ** 2).mean((1, 2))))
    return np.array(out)
def genlaw(n, D, u, th, q, T, R, law):
    """random unit rows in dimension D plus one axis that is an exact mode q: means over runs of the point and of the table along it, constant step u; mean of sum_j cos^2"""
    rng = np.random.default_rng(0); A = rng.standard_normal((n, D)); A /= np.linalg.norm(A, axis=1)[:, None]; b = rng.standard_normal(n); Z = np.linalg.qr(A)[0]; b -= Z @ (Z.T @ b); b *= np.sqrt(q / (b @ b)); A = np.hstack([A, b[:, None]]); nn = (A ** 2).sum(1)
    x = np.zeros((R, D + 1)); x[:, D] = 1.0; r = np.zeros((R, n)); J = np.zeros((R, D + 1)); I = np.arange(R); out = [(1.0, 0.0)]
    for js in orders(rng, R, n, T, law):
        for i in range(n): j = js[:, i]; a = A[j]; x = x - u / n * J; g = ((a * x).sum(1) - r[I, j]) / (1 + th * u * nn[j]); x = x - (th * u * g)[:, None] * a; J = J + g[:, None] * a; r[I, j] += g
        out.append((x[:, D].mean(), J[:, D].mean() / q))
    return np.array(out), ((A @ A.T) ** 2).sum(1).mean()
def c_renew():
    """the closed mean system of Section "Other orders" for intervals of exactly one pass (first visit uniform in the first pass), Euler steps, against the method on exchangeable rows"""
    T, M, di = 12, 800, []; h = 1 / M
    for q, u0, c, own in ((.02, 1.0, 1.0, lambda u: u), (.3, 1.0, .5, lambda u: .5 * u), (.05, 1.6, 1 / 3, lambda u: u - .6)):
        e, d, N, IU, IP, out = 1.0, 0.0, [], [0.0], [0.0], [(1.0, 0.0)]                     # IU = int u, IP = int (e' + u dl + w dl')
        for k in range(T * M):
            u = u0 + c * (k + .5) * h; w = own(u); a = N[k - M] if k >= M else 0.0          # stored value before the visit
            v = ((1 + w - IU[k] + IU[k - M]) * a + IP[k] - IP[k - M]) / (1 + w) if k >= M else (1 + IP[k]) / (1 + w); D = v - a; E = -q * (u * d + w * D); IU.append(IU[-1] + u * h); IP.append(IP[-1] + (E + u * d + w * D) * h); e += h * E; d += h * D; N.append(v)
            if (k + 1) % M == 0: out.append((e, d))
        di.append(np.abs(exlaw(400, u0, c, own, q, T, 8, "cyc")[:, :2, 0] - np.array(out)).max())
    return [("go2-law", max(di) < 1e-2, "NUM the closed mean system for visits at exact intervals of one pass against the method (n = 400, three cases, both rules, 12 passes): largest differences %.1e %.1e %.1e" % tuple(di))]
def kfit(o, u):
    d = (o[2:, 1] - o[:-2, 1]) / 2 * u; y = o[1:-1, 0] - o[1:-1, 1]; return (d[2:] @ y[2:]) / (d[2:] @ d[2:])           # e - dl = kappa u dl' over the passes
def kform(th, law):
    D = np.sqrt(1 + 4 / th); return th if law == "iid" else th * D / (2 * np.exp(.5) * np.sinh(D / 2)) if law == "perm" else th / 2 - 1 / 12
def c_kappa():
    li = [(th, law, kfit(exlaw(400, 200.0, 0.0, lambda u: th * u, .01, 60, 48, law)[:, :2, 0], 200.0), kform(th, law)) for th in (1.0, .5) for law in ("perm", 0.0)]
    return [("go2-law", all(abs(a / b - 1) < .015 for _, _, a, b in li), "NUM kappa in e = dl + kappa u dl', exchangeable rows (n = 400, u = 200, q = .01, 48 runs), measured | formula: " + ", ".join("theta %.1f %s %.4f | %.4f" % (th, "random orders" if law == "perm" else "even spacing", a, b) for th, law, a, b in li))]
def c_profile(law):
    from scipy.special import jv, gamma
    Lam = lambda m, x: gamma(m / 2) * (2 / x) ** (m / 2 - 1) * jv(m / 2 - 1, x); T = 60; tau = np.array([.5, 1, 1.5, 2, 3, 4, 5, 6]); m = 1 / kform(1.0, law); di = []
    for T in (30, 60): s = T + 1 + m; q = tau ** 2 / (m * s * s); o = exlaw(400, 1.0, 1.0, lambda u: u, q, T, 32, law)[T, 0]; di.append((np.abs(o - Lam(m, tau)).max(), np.abs(o - Lam(1.0, np.sqrt(q) * (T + 2))).max()))
    return [("go2-law", di[1][0] < .12 and di[1][1] > .5 and di[0][0] / di[1][0] > 1.5, "NUM slope c = 1, theta = 1, %s: largest difference of e_K/e_0 with Lambda_m, m = 1/(kappa c) = %.2f: %.3f at pass 30, %.3f at pass 60; with m = 1/(theta c) = 1: %.2f, %.2f" % ("random orders" if law == "perm" else "even spacing", m, di[0][0], di[1][0], di[0][1], di[1][1]))]
def c_overlap(law):
    li = []
    for D in (200, 100, 50, 20): o, g = genlaw(400, D, 200.0, 1.0, .01, 60, 32, law); li.append((g, kfit(o, 200.0)))
    return [("go2-law", all(a[1] < b[1] for a, b in zip(li, li[1:])) and li[-1][1] > .94, "NUM random rows, theta = 1, %s: kappa = %s for sum_j cos^2 = %s (back to theta when the rows overlap)" % ("random orders" if law == "perm" else "even spacing, jitter 1/4", ", ".join("%.2f" % k for _, k in li), ", ".join("%.0f" % g for g, _ in li)))]
def c_force():
    T = 80; q = np.concatenate([np.array([1, 2, 3, 4, 5, 6, 8, 11]) ** 2 / (T + 3.0) ** 2, [.03, .06, .12, .3, 1.0]]); w = {law: (lambda o: (T * T * (q * o[2]).max(), T * T * (q * o[0] ** 2).max()))(exlaw(200, 1.6, 1 / 3, lambda u: u - .6, q, T, 48, law)[T]) for law in ("perm", .5)}; ex = exch(200, 1 / 3, 1.0, 1.6, q, (40, T), .6)[:, 0]
    return [("go2-iid", w["perm"][0] < 1.1 * w["perm"][1] and w[.5][0] < 1.1 * w[.5][1] and ex[1] > 100, "NUM rule in force (own step u - .6, c = 1/3), exchangeable rows, n = 200, T = 80, 2nT^2 x value/(L|x_0-x_*|^2), E F | value of the mean: random orders %.2f | %.2f, even spacing with jitter 1/4 %.2f | %.2f, independent draws, exact second moments: %.0f (%.0f at T = 40), %.0f at the modes q <= .018" % (*w["perm"], *w[.5], ex[1], ex[0], last2(200, 1 / 3, 1.6, q[:8], (T,), .6).max()))]

# ---------------------------------------------------------------- added after a hostile reading of the section: the range of each statement
def last2(n, c, u0, q, Ts, ro=0.0):
    """exact second moments of exch(), last point only, theta = 1, arrays u0 and q allowed: W for every q at every pass of Ts"""
    r = (1 - q) / (n - 1); o = np.zeros_like(q); X = (o, q / n); Y = Z = (o, o); ks = {int(T * n): T for T in Ts}; out = []
    for k in range(max(ks)):
        u = u0 + c * k / n; g = u - ro; nu = 1 + g; D = (u / n * (1 + r), -u / n * r); DY, DZ = mul(D, Y, n), mul(D, Z, n); X = add(add(X, DY, -2), mul(DZ, D, n)); Y = add(Y, DZ, -1); C = (-g * (1 + r), g * r); E, G = add(X, Y, -1), add(Y, Z, -1)
        pi = (X[0] + X[1] - 2 * (Y[0] + Y[1]) + Z[0] + Z[1]) / nu ** 2; w = 1 / (n * nu); X, Y, Z = add(add(X, mul(C, E, n), 2 * w), mul(C, C, n), pi / n), add(add(add(Y, E, w), mul(C, G, n), w), C, pi / n), add(add(Z, G, 2 * w), (1 + o, o), pi / n)
        if k + 1 in ks: out.append(n * ks[k + 1] ** 2 * (X[0] + X[1]))
    return np.array(out)
def plateau(c):
    """derived limit of W/n for 1 << n << T: (4/3) sup tau^2 (Lambda_m - Lambda_{m+2})^2"""
    from scipy.special import jv, gamma
    m = 1 / c; x = np.linspace(.05, 60, 12000); L = lambda a: gamma(a / 2) * (2 / x) ** (a / 2 - 1) * jv(a / 2 - 1, x); return 4 / 3 * (x * x * (L(m) - L(m + 2)) ** 2).max()
def c_fixed(n, c, Ts):
    q = np.exp(np.linspace(np.log(1e-7), 0, 90)); w = last2(n, c, 1.0, q, Ts).max(1); f = plateau(c); ok = w[-1] < 1.1 * n * f and (n > 20 or abs(w[-1] / w[-2] - 1) < .05)
    return [("go2-iid", ok, "NUM FIXED number of rows n = %d, slope %.3f: W at T = %s: %s (derived plateau for n << T: %.2f n = %.1f)" % (n, c, " ".join(map(str, Ts)), " ".join("%.1f" % v for v in w), f, n * f))]
def c_typical(n, T):
    """what a typical run sees: exact mean of W, median and quantiles of the runs (slope 1/4, one mode tau = 4.5)"""
    R = 200 if n == 200 else 100; q = 4.5 ** 2 / (T + 8.0) ** 2; ex = last2(n, .25, 1.0, np.array([q]), (T,))[0, 0]; md = exsim(n, .25, 1.0, q, T, R, "iid", 11)[2]
    return [("go2-iid", T < 80 or md < .7 * ex, "NUM independent draws, slope 1/4, n = %d, T = %d, one mode: exact mean of W %.1f, median of %d runs %.1f" % (n, T, ex, R, md))]
def c_orthii():
    """rule (ii), orthogonal rows, independent draws: exponent of E F at the last point, derived (2/3)((1 - rho)/c - 1); and the size after 80 passes"""
    from scipy.integrate import solve_ivp
    def f(T, z, c, ro): u = 1.6 + c * T; b = u - ro; a = 1 + b; X, Y, Z = z; V = (X + 2 * b * Y + b * b * Z) / a ** 2; return [-2 * u * Y + V - X, -u * Z + V - Y, V - Z]
    out = []; pr = []
    for c, ro in ((1 / 3, .6), (.2, .6), (.5, .6), (1 / 3, .3)): z = solve_ivp(f, (0, 1e6), (1, 0, 0), args=(c, ro), method="LSODA", rtol=1e-10, atol=1e-30, t_eval=(1e5, 1e6)).y[0]; out.append(np.log10(z[0] / z[1])); pr.append(2 / 3 * ((1 - ro) / c - 1))
    w = last2(200, 1 / 3, 1.6, np.array([1.0]), (40, 80), .6)[:, 0]
    return [("go2-var", max(abs(a - b) for a, b in zip(out, pr)) < .03, "NUM rule (ii), orthogonal rows, independent draws, exponent of E F for (c, rho) = (1/3, .6), (.2, .6), (.5, .6), (1/3, .3): %s; derived %s; rule in force, n = 200: E F / start = %.2f, %.2f after 40, 80 passes (W = %.0f, %.0f)" % (" ".join("%.3f" % v for v in out), " ".join("%.3f" % v for v in pr), w[0] / 1600, w[1] / 6400, *w))]
def c_average():
    """Proposition go2-table for the average of the PAST points alone: weight P_K of x_* in z_K, P_K <= (s_0/s_K)^m, bound x (1 - P_K)^(-2)"""
    t = np.exp(np.linspace(np.log(1e-7), 0, 300)); w = wp = 0.0; txt = []
    for n, c, ro in ((40, .98, 0), (40, 1 / 3, 0), (7, .5, 0), (40, 1 / 3, .6)):
        u0 = max(c * (2 - ro) / (2 * (1 - c)), 1.0, ro + .2); e, d = np.ones(300), np.zeros(300); P = 1.0; zb = np.zeros(300); s0 = (1 + u0 - ro) / c; li = []
        for k in range(100 * n):
            u = u0 + c * k / n; nu = 1 + u - ro; y = e - t * u * d; be = 1 - 1 / (n * nu); zb = be * zb + (1 - be) * y; P *= be; e, d = rec(e, d, u, t * n, n, 1 - ro / u); A = u * (2 - ro + u) - ro; zz = (zb / (1 - P)) ** 2; T = (k + 1) / n
            w = max(w, (t * n * A * zz).max() * (1 - P) ** 2); wp = max(wp, P / (s0 / (s0 + T)) ** (1 / c), np.abs(zb - d).max() * 1e7)
            if T in (1, 5, 10, 40, 100): li.append((P, (t * n * A * zz).max()))
        txt.append(li)
    return [("go2-table", w <= 1 + 1e-9 and wp <= 1 + 1e-9, "NUM average of the past points alone: bound x (1 - P_K)^(-2) holds (largest ratio %.4f), P_K/(s_0/s_K)^m at most %.6f; slope .98, T = 1, 5, 10, 40, 100: P_K = %s, value / (bound of z_K) = %s" % (w, wp, " ".join("%.2f" % a for a, _ in txt[0]), " ".join("%.1f" % b for _, b in txt[0])))]
def c_passes():
    """passes until e^2 stays below 1e-6, one mode, slope 1/4, theta = 1; and the exact second-order equation of e (coefficients to order 1/s)"""
    import sympy as sy
    q = np.array([1e-1, 1e-2, 1e-3, 1e-4]); n = 10; e, d = np.ones(4), np.zeros(4); last = np.zeros(4)
    for k in range(12000 * n): e, d = rec(e, d, 1 + .25 * k / n, q, n, 1.0); last[e * e > 1e-6] = (k + 1) / n
    s, m, Q, th, ro = sy.symbols("s m q theta rho", positive=True); B = 1 + m * (1 - Q); row = {}
    a0, a1 = sy.Integer(1), s / m                                             # e = a0 dl + a1 dl', then differentiate twice with s dl'' = -(B + q s) dl' - (q/theta)(s - m + m rho) dl
    D = lambda a, b: (sy.diff(a, s) - b * Q / th * (s - m + m * ro) / s, a + sy.diff(b, s) - b * (B + Q * s) / s); e1 = D(a0, a1); e2 = D(*e1); de = a0 * e1[1] - a1 * e1[0]
    P1 = sy.simplify(-(a0 * e2[1] - a1 * e2[0]) / de); P0 = sy.simplify(-(e2[0] * e1[1] - e2[1] * e1[0]) / de); th_ = 1 / m
    ex = {}
    for nm, sb in (("i", {ro: 0}), ("ii", {th: 1})):
        c1, c0 = P1.subs(sb), P0.subs(sb); r = (1 / (th * (1 / (m * th))) - 1).subs(sb); ex[nm] = (sy.simplify(sy.limit(c1, s, sy.oo) - Q), sy.simplify(sy.limit(s * (c1 - Q), s, sy.oo) - (m - 1 - Q * m)), sy.simplify(sy.limit(c0, s, sy.oo) - (Q / th).subs(sb)))
    ok = all(all(v == 0 for v in t) for t in ex.values()); f = 137 / np.sqrt(q)
    return [("go2-nes", ok, "EXACT coefficient of e' in the equation of e: q + (r - q m)/s + O(1/s^2), of e: q/theta + O(1/s), both rules"),
            ("go2-const", abs(last[1] / 439 - 1) < .1, "NUM passes until e^2 stays below 1e-6, slope 1/4, theta 1, q = 1e-1 .. 1e-4: %s; without the damping 137/sqrt(q) = %s; at the critical constant step 9.2/sqrt(q) = %s" % (" ".join("%.0f" % v for v in last), " ".join("%.0f" % v for v in f), " ".join("%.0f" % v for v in 9.2 / np.sqrt(q))))]
def c_lone():
    """a lone row at a large step: factor of the mean per pass; even spacing |1 - 1/theta|, fresh random orders the larger root of x^2 + (1/theta - 1) x + 1/(12 theta^2)"""
    g = (np.arange(400) + .5) / 400; out = []; ok = True
    for th in (.35, .4, .5, 1.0):
        u = 1e6; K = (1 - u * (1 + g[None, :] - g[:, None]) / (1 + th * u)) / 400; rad = np.abs(np.linalg.eigvals(K)).max(); f = np.abs(np.roots([1, 1 / th - 1, 1 / (12 * th * th)])).max(); ok &= abs(rad / f - 1) < 2e-3; out.append("%.2f: %.3f | %.3f | %.3f" % (th, rad, f, abs(1 - 1 / th)))
    tb = .25 + np.sqrt(48) / 48
    lo = []
    for th in (.45, .55):                                                     # the row itself, exactly one visit per pass, theta c = 1/3
        c = 1 / (3 * th); u = 2 / th; x = 1.0; y = 0.0
        for k in range(200): u1 = u + c; x *= (1 + th * u1 - (u + u1) / 2) / (1 + th * u1); u = u1; y = max(y, abs(x))
        lo.append(abs(x))
    return [("go2-law", ok and lo[0] > 1e3 and lo[1] < 1e-3 and abs(np.abs(np.roots([1, 1 / tb - 1, 1 / (12 * tb * tb)])).max() - 1) < 1e-9, "NUM factor per pass of a lone row, theta: random orders, kernel | formula | even spacing: %s; formula above one below theta = %.4f; even spacing, theta c = 1/3, 200 passes: %.0e at theta .45, %.0e at .55" % (", ".join(out), tb, *lo))]
def r_perm(u, w, q, M=300):
    """decay rate of the mean per pass, fresh random orders, constant steps, n -> infinity: one-pass map of (mean stored value, mean of place x stored value, mean of the integral of phi since the visit)"""
    u, w = (np.asarray(v, float)[:, None] for v in (u, w)); h = 1 / M; m0, m1, mp = (np.tile(v, (len(u), 1)) for v in np.eye(3)); d = m0; a0 = a1 = ap = P = 0 * m0; b = w + u * h / 2; k = h / 2 * (1 - q)
    for i in range(M):
        V = (i + .5) * h; N = ((1 + w - u * (1 + V)) * m0 + u * m1 + P + mp + k * (u * d - b * m0)) / (1 + w - k * b); D = N - m0; ph = (1 - q) * (u * d + b * D); P = P + h * ph; d = d + h * D; a0 = a0 + h * N; a1 = a1 + h * V * N; ap = ap + h * V * ph
    return -np.log(np.abs(np.linalg.eigvals(np.stack([a0, a1, ap], 1))).max(1))
def r_even(u, w, q, M=60):
    """the same for visits at exact intervals of one pass: map of the stored values and of phi over one pass"""
    out = []; h = 1 / M
    for uu, ww in zip(u, w):
        S = np.eye(2 * M); N, P = [S[i] for i in range(M)], [S[M + i] for i in range(M)]; d = h * sum(N); W = h * sum(P); b = ww + uu * h / 2; k = h / 2 * (1 - q)
        for i in range(M):
            a = N[i]; V = ((1 + ww - uu) * a + W - h / 2 * P[i] + k * (uu * d - b * a)) / (1 + ww - k * b); D = V - a; ph = (1 - q) * (uu * d + b * D); d = d + h * D; W = W + h * (ph - P[i]); N[i] = V; P[i] = ph
        out.append(-np.log(np.abs(np.linalg.eigvals(np.array(N + P))).max()))
    return np.array(out)
def c_rates():
    """best constant step from the decay rates of the mean system (not from a score at one pass: beyond the best step the mode oscillates)"""
    out = []; ok = True
    for th, q, law in itertools.product((1.0, .5), (.01, 1e-4), ("perm", "even")):
        f = r_perm if law == "perm" else r_even; k = kform(th, law); us = np.linspace(.5, 1.5, 41) / (2 * np.sqrt(k * q)); r = f(us, th * us, q) / np.sqrt(q); i = int(np.argmax(r)); h, c = f(np.array([.5, 1.0]) / np.sqrt(q), th * np.array([.5, 1.0]) / np.sqrt(q), q) / np.sqrt(q)
        ok &= abs(us[i] * 2 * np.sqrt(k * q) - 1) < .06 and abs(r[i] * np.sqrt(k) - 1) < .08; out.append("(%.1f, %g, %s) %.3f | %.3f, rate %.2f | %.2f, at half the cap %.2f, at the cap %.2f" % (th, q, law, us[i] * np.sqrt(q), 1 / (2 * np.sqrt(k)), r[i], 1 / np.sqrt(k), h, c))
    return [("go2-const", ok, "NUM mean system for n -> infinity, constant step: (theta, q, order) best u x sqrt(q) (cap = 1) | 1/(2 sqrt(kappa)), rate per pass / sqrt(q) | 1/sqrt(kappa): " + "; ".join(out))]
def c_ustar(law):
    """the method itself against this mean system: constant step, theta = 1, exchangeable rows, q = .01, n = 200, 48 runs"""
    k = kform(1.0, law); uo = 5 / np.sqrt(k); o = {u: np.abs(exlaw(200, u, 0.0, lambda u: u, .01, 60, 48, law)[:, 0, 0]) for u in (5.0, uo)}; ra = np.log(o[5.0][30] / o[5.0][60]) / 30; f = (r_perm if law == "perm" else r_even)([5.0], [5.0], .01)[0]
    return [("go2-const", abs(ra / f - 1) < .05 and o[uo][60] < .1 * o[5.0][60], "NUM the method, theta = 1, q = .01, %s: rate at half the cap %.4f (mean system %.4f); |mean score| after 60 passes %.1e at half the cap, %.1e at 1/(2 sqrt(kappa q)) = %.2f cap" % ("random orders" if law == "perm" else "even spacing", ra, f, o[5.0][60], o[uo][60], uo / 10))]
def c_ustar_iid():
    f = np.array([.25, .5, 1.0, 2.0, 4.0]); n = 60; q = np.full(5, .01); u = f * 5.0; m = last2(n, 0.0, u, q, (120, 240)); m = m / np.array([120.0, 240.0])[:, None] ** 2; ra = np.log(m[0] / m[1]) / 120; e, d = np.ones(5), np.zeros(5); E = []
    for k in range(240 * n):
        e, d = rec(e, d, u, q, n, 1.0)
        if k + 1 == 120 * n: E.append(e * e)
    return [("go2-const", int(np.argmax(ra)) == 2, "NUM independent draws, theta = 1, q = .01, n = %d: exact decay rate of E F per pass at u/u_* = 1/4, 1/2, 1, 2, 4: %s; best at u_*" % (n, " ".join("%.3f" % v for v in ra)))]
def c_adam():
    """the family of Proposition go2-adam on the recursion of the proposition and on Adam itself (one coordinate, exact gradient, no epsilon)"""
    al, k = .01, 1000; l = 1 / (2 * al * k); x, J = 1.0, 0.0
    for _ in range(k): J = .9 * J + .1 * l * x; x -= al * J
    y, m, v = 1.0, 0.0, 0.0; big = 0.0
    for i in range(1, k + 1): g = l * y; m = .9 * m + .1 * g; v = .999 * v + .001 * g * g; y -= al * (m / (1 - .9 ** i)) / np.sqrt(v / (1 - .999 ** i))
    a, b = (k * l / 2 * z * z * 4 * np.e * al for z in (x, y)); return [("go2-adam", abs(a - 1) < .01 and b < 1e-2, "NUM the quadratic of the proposition, alpha = .01, k = 1000, k F(x_k) 4 e alpha/x_0^2: %.3f for the recursion, %.0e for Adam: the proposition says nothing on Adam's own metric" % (a, b))]

JOBS = [*[("c_fixed", a) for a in ((2, .25, (200, 800, 3200)), (5, .25, (200, 800, 1600)), (20, .25, (100, 400, 800)), (100, .25, (50, 100, 200, 400)), (20, .125, (800, 1600)), (20, 1 / 3, (400, 800)))], *[("c_typical", a) for a in ((200, 20), (200, 40), (200, 80), (200, 160), (400, 80), (400, 160))],
        ("c_orthii", ()), ("c_average", ()), ("c_passes", ()), ("c_lone", ()), ("c_rates", ()), ("c_ustar", ("perm",)), ("c_ustar", (0.0,)), ("c_ustar_iid", ()), ("c_adam", ()),
        ("c_mean", ()), ("c_limit", ()), ("c_table", ()), ("c_cert", ("A", "th")), ("c_cert", ("B", "th")), ("c_cert", ("A", "rho")), ("c_cert", ("B", "rho")), ("c_poly", ()), ("c_bound", ()), ("c_small", ()), ("c_onlyif", ()), ("c_const", ()), ("c_orth", ()), ("c_orths", ()), ("c_exid", ()), *[("c_exch", (c,)) for c in (.125, .25, 1 / 3, .4, .5)], ("c_exlim", ()), ("c_experm", (40,)), ("c_experm", (80,)), ("c_renew", ()), ("c_kappa", ()), ("c_profile", ("perm",)), ("c_profile", (0.0,)), ("c_overlap", ("perm",)), ("c_overlap", (.5,)), ("c_force", ()), ("c_sim", ())]
def go(j):
    t = time.time(); r = globals()[j[0]](*j[1]); return r, time.time() - t
if __name__ == "__main__":
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
    from multiprocessing import Pool
    t0 = time.time(); ok = True; only = sys.argv[1:]; jobs = [j for j in JOBS if not [o for o in only if o != "-t"] or j[0] in only]
    with Pool(max(1, min(8, len(os.sched_getaffinity(0))))) as p:
        res = [p.apply_async(go, (j,)) for j in jobs]
        for r in res:
            li, dt = r.get()
            for lab, good, msg in li: ok &= bool(good); print("%-4s %-14s %s" % ("OK" if good else "FAIL", lab, msg), flush=True)
            if "-t" in only: print("     time %.1f s" % dt)
    print("%s in %.1f s" % ("ALL OK" if ok else "SOME FAIL", time.time() - t0)); sys.exit(0 if ok else 1)
