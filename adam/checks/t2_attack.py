"""Numerical adversary of note T2 (paper/adam/notes/t2_first_order_law.tex), Adam study, 2026-12-22.

Independent code (nothing imported from the author's scripts). Run from the repository root:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 19 python3 adam/checks/t2_attack.py [sections]
sections: gauss eps lattice exp rare (default, one core, about 15 min) and rare2, mixture, second, rare3, exp2, binom, mc
(the last four use a worker pool: run them on the cluster, e.g.
    python3 adam/tools/cluster.py submit -c 16 -t 15 -n t2attack_second -- python3 -u adam/checks/t2_attack.py second).
Prints every number reported by the attack and merges its results into adam/results/t2_attack.json.

Method (different from the author's trapezoidal rule): composite Gauss-Legendre rule in s = log(lambda) (panels of
width <= 1, 24 nodes each), lags evaluated exactly while lambda_max u_k > 1e-9 and through a second-order Taylor
tail beyond; convergence checked by refining the panels. Discrete laws: c(t), a(t)/c(t) by log-sum-exp.
Exp(1)-1 law: closed form c(t) = (1/2) sqrt(pi/t) erfcx(sqrt(t) y + 1/(2 sqrt t)) exp(-t y^2), y = G - 1,
a(t) = (exp(-t y^2) - c(t)) / (2t), moment series for t < 1e-3.
"""
import json, math, os, sys, time
import numpy as np
from scipy import special, optimize

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "adam", "results", "t2_attack.json")
RES = {}
DONE = set()
XG, WG = np.polynomial.legendre.leggauss(24)


def grid(smin, smax, width=1.0):
    n = max(1, int(math.ceil((smax - smin) / width)))
    e = np.linspace(smin, smax, n + 1)
    a, b = e[:-1, None], e[1:, None]
    s = ((b - a) / 2 * XG[None, :] + (a + b) / 2).ravel()
    w = ((b - a) / 2 * WG[None, :]).ravel()
    return s, w


def lagset(b1, b2, lam_max, tol=1e-9):
    if b2 == 0.0:
        return np.array([1.0]), np.array([1 - b1]), dict(u1=0.0, u2=0.0, w=b1, wu=0.0, wu2=0.0)
    d = 1 - b2
    K = max(1, int(math.ceil(math.log(tol / (lam_max * d)) / math.log(b2))) + 1)
    k = np.arange(K)
    u = d * b2 ** k
    w = (1 - b1) * b1 ** k
    tail = dict(u1=b2 ** K, u2=d * d * b2 ** (2 * K) / (1 - b2 * b2), w=b1 ** K,
                wu=(1 - b1) * d * (b1 * b2) ** K / (1 - b1 * b2), wu2=(1 - b1) * d * d * (b1 * b2 * b2) ** K / (1 - b1 * b2 * b2))
    return u, w, tail


def kern_lam(lam, eps):
    """lambda * K_eps(lambda), K_eps = (pi lam)^(-1/2) - eps erfcx(eps sqrt(lam)), with asymptotics for large z."""
    base = np.sqrt(lam / math.pi)
    if eps == 0.0:
        return base
    z = eps * np.sqrt(lam)
    out = np.empty_like(lam)
    big = z > 50
    zs = z[~big]
    out[~big] = base[~big] * (1.0 - zs * math.sqrt(math.pi) * special.erfcx(zs))
    zb = z[big]
    out[big] = base[big] * (0.5 / zb ** 2 - 0.75 / zb ** 4 + 1.875 / zb ** 6 - 6.5625 / zb ** 8)
    return out


# ------------------------------------------------------------------------------------------------ Gaussian J, T, C
def gaussJT(b1, b2, eps=0.0, width=1.0, smin=-80.0):
    # find smax: log P(lam) + 2.5 s < -45
    smax = 5.0
    while True:
        u, w, tl = lagset(b1, b2, math.exp(smax))
        lp = -0.5 * np.log1p(2 * math.exp(smax) * u).sum() - math.exp(smax) * tl["u1"]
        if lp + 2.5 * smax < -45 or smax > 400 or (b2 == 0.0 and smax >= 60):
            break
        smax += 5.0
    s, ws = grid(smin, smax, width)
    lam = np.exp(s)
    u, w, tl = lagset(b1, b2, lam[-1])
    J = T = L = 0.0
    kl = kern_lam(lam, eps)
    for i0 in range(0, len(lam), 200):
        Lm = lam[i0:i0 + 200, None]
        x = 2 * Lm * u[None, :]
        logP = -0.5 * np.log1p(x).sum(1) - Lm[:, 0] * tl["u1"] + Lm[:, 0] ** 2 * tl["u2"]
        if b2 == 0.0:
            logP = -0.5 * np.log1p(x[:, 0])
            SJ = w[0] / (1 + x[:, 0]) + b1
            ST = w[0] * u[0] / (1 + x[:, 0]) ** 2
        else:
            SJ = (w / (1 + x)).sum(1) + tl["w"] - 2 * Lm[:, 0] * tl["wu"]
            ST = (w * u / (1 + x) ** 2).sum(1) + tl["wu"] - 4 * Lm[:, 0] * tl["wu2"]
        P = np.exp(logP)
        sl = slice(i0, i0 + 200)
        J += (ws[sl] * kl[sl] * P * SJ).sum()
        T += (ws[sl] * (-6.0) * kl[sl] * lam[sl] * P * ST).sum()
        L += (ws[sl] * 0.5 / math.sqrt(math.pi) * np.sqrt(lam[sl]) * P * ST).sum()
    return J, T, -T / (6 * J), L


def gaussC(b1, b2, eps=0.0):
    J, T, C, L = gaussJT(b1, b2, eps, width=1.0)
    J2, T2, C2, L2 = gaussJT(b1, b2, eps, width=0.5)
    return dict(J=J2, T=T2, C=C2, Linf=L2, relchange=abs(C2 - C) / abs(C2))


# ------------------------------------------------------------------------------------------------ exact mean field
class Discrete:
    def __init__(self, x, p):
        self.x = np.asarray(x, float)
        self.p = np.asarray(p, float)
        self.lp = np.log(self.p)

    def moments(self, G):
        y = G + self.x
        return [float((self.p * y ** n).sum()) for n in range(7)]

    def logc_ratio(self, t, G):
        """t: array (any shape); returns log c(t), a(t)/c(t)."""
        y = G + self.x
        z = self.lp[None, :] - t.reshape(-1, 1) * y[None, :] ** 2
        zm = z.max(1, keepdims=True)
        e = np.exp(z - zm)
        se = e.sum(1)
        logc = zm[:, 0] + np.log(se)
        r = (e * y[None, :]).sum(1) / se
        return logc.reshape(t.shape), r.reshape(t.shape)


class ExpLaw:
    """xi = Exp(1) - 1 (sigma = 1, kappa_n = (n-1)!)."""

    def moments(self, G):
        y = G - 1.0
        return [sum(math.comb(n, i) * y ** (n - i) * math.factorial(i) for i in range(n + 1)) for n in range(26)]

    def logc_ratio(self, t, G):
        y = G - 1.0
        tt = t.ravel()
        logc = np.empty_like(tt)
        r = np.empty_like(tt)
        sm = tt < 1e-3
        if sm.any():
            ts = tt[sm]
            mo = self.moments(G)
            c = np.zeros_like(ts)
            a = np.zeros_like(ts)
            for n in range(12):
                f = (-ts) ** n / math.factorial(n)
                c += f * mo[2 * n]
                a += f * mo[2 * n + 1]
            logc[sm] = np.log1p(c - 1.0)
            r[sm] = a / c
        bg = ~sm
        if bg.any():
            tb = tt[bg]
            st = np.sqrt(tb)
            w = st * y + 0.5 / st
            # log erfcx(w), stable for very negative w
            le = np.where(w > -25, np.log(special.erfcx(np.maximum(w, -25.0))), w * w + math.log(2.0))
            lc = 0.5 * np.log(math.pi / tb) - math.log(2.0) + le - tb * y * y
            logc[bg] = lc
            r[bg] = np.expm1(-tb * y * y - lc) / (2 * tb)
        return logc.reshape(t.shape), r.reshape(t.shape)


def phi_exact(law, b1, b2, G, eps=0.0, width=2.0, smin=-50.0, shift=0.0, tol=1e-5):
    """phi_eps(G) = E[(m + shift)/(sqrt v + eps)] from the exact representation (shift: oracle correction).
    Lags with lam_max u_k > tol exactly; beyond, third-order Taylor expansion of log c and second-order of a/c in
    t = lam u_k with closed-form geometric sums; lambda < e^smin by the leading small-lambda term."""
    mo = law.moments(G)
    mu1, mu2, mu3, mu4, mu5, mu6 = mo[1:7]
    k1, k2, k3 = mu2, mu4 - mu2 ** 2, mu6 - 3 * mu4 * mu2 + 2 * mu2 ** 3
    r1, r2 = mu1 * mu2 - mu3, mu5 / 2 - mu3 * mu2 + mu1 * (mu2 ** 2 - mu4 / 2)
    d = 1 - b2
    smax = -2.0
    while True:
        lm = math.exp(smax)
        u, w, tl = lagset(b1, b2, lm, tol)
        lc, _ = law.logc_ratio(lm * u, G)
        tot = lc.sum() - lm * tl["u1"] * mu2
        if tot < -80 or smax > 300:
            break
        smax += 2.0
    s, ws = grid(smin, smax, width)
    lam = np.exp(s)
    u, w, tl = lagset(b1, b2, lam[-1], tol)
    K = len(u)
    U = [d ** n * b2 ** (n * K) / (1 - b2 ** n) for n in (1, 2, 3)]
    W = [(1 - b1) * d ** n * (b1 * b2 ** n) ** K / (1 - b1 * b2 ** n) for n in (0, 1, 2)]
    kl = kern_lam(lam, eps)
    out = 0.0
    for i0 in range(0, len(lam), 60):
        L = lam[i0:i0 + 60]
        t = L[:, None] * u[None, :]
        lc, rr = law.logc_ratio(t, G)
        logprod = lc.sum(1) - k1 * L * U[0] + 0.5 * k2 * L ** 2 * U[1] - k3 / 6 * L ** 3 * U[2]
        sw = (w[None, :] * rr).sum(1) + mu1 * W[0] + r1 * L * W[1] + r2 * L ** 2 * W[2] + shift
        sl = slice(i0, i0 + 60)
        out += (ws[sl] * kl[sl] * sw * np.exp(logprod)).sum()
    out += (2 * math.exp(smin / 2) / math.sqrt(math.pi) - eps * math.exp(smin)) * (mu1 + shift)
    return out


def zero(law, b1, b2, G0, eps=0.0, width=2.0, shift=0.0, G1=None, xtol=1e-12):
    f = lambda G: phi_exact(law, b1, b2, G, eps, width, shift=shift)
    x0 = G0
    x1 = G1 if G1 is not None else G0 * (1 + 1e-3) + 1e-15
    f0, f1 = f(x0), f(x1)
    for it in range(30):
        if f1 == f0:
            break
        x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
        x0, f0 = x1, f1
        x1, f1 = x2, f(x2)
        if abs(x1 - x0) <= max(xtol * abs(x1), 1e-16):
            return x1
    raise RuntimeError("secant failed")


class Mixture:
    """Gaussian mixture sum_i p_i N(mu_i, s_i^2) (closed-form c, a): a smooth, non-lattice near-Gaussian family."""

    def __init__(self, p, mu, s2):
        self.p = np.asarray(p, float); self.mu = np.asarray(mu, float); self.s2 = np.asarray(s2, float)
        self.lp = np.log(self.p)

    def moments(self, G):
        out = []
        for n in range(26):
            tot = 0.0
            for pi, mi, si in zip(self.p, self.mu, self.s2):
                tot += pi * sum(math.comb(n, k) * (G + mi) ** (n - k) * (si ** (k // 2)) * (float(np.prod(np.arange(k - 1, 0, -2))) if k > 0 else 1.0)
                                for k in range(0, n + 1, 2))
            out.append(tot)
        return out

    def logc_ratio(self, t, G):
        tt = t.reshape(-1, 1)
        den = 1 + 2 * tt * self.s2[None, :]
        z = self.lp[None, :] - 0.5 * np.log(den) - tt * (G + self.mu[None, :]) ** 2 / den
        zm = z.max(1, keepdims=True)
        e = np.exp(z - zm)
        se = e.sum(1)
        logc = zm[:, 0] + np.log(se)
        r = (e * (G + self.mu[None, :]) / den).sum(1) / se
        return logc.reshape(t.shape), r.reshape(t.shape)


def sec_mixture():
    """Independent test of C = -T/(6J) (the Edgeworth formula for T) through a smooth family of laws that tends to
    the Gaussian: mixture 0.2 N(0.8a, s^2) + 0.8 N(-0.2a, s^2), s^2 = 1 - 0.16 a^2 (variance 1, kappa_3 = 0.096 a^3,
    kappa_4 = 0.0064 a^4); the exact zero divided by kappa_3 must tend to C as a -> 0, with a relative gap O(a^2)."""
    print("== Gaussian-mixture family: exact zero / kappa_3 -> C ?")
    out = {}
    for b1, b2 in ((0.9, 0.99), (0.0, 0.9), (0.9, 0.5), (0.95, 0.1), (0.95, 0.95)):
        C = gaussC(b1, b2)["C"]
        row = {}
        for a in (0.4, 0.2, 0.1):
            law = Mixture([0.2, 0.8], [0.8 * a, -0.2 * a], [1 - 0.16 * a * a] * 2)
            k3 = 0.096 * a ** 3
            z = zero(law, b1, b2, C * k3)
            row[str(a)] = dict(zero=z, ratio=z / (C * k3))
        out["%g,%g" % (b1, b2)] = dict(C=C, rows=row)
        print("  (%g,%g) C=%.6e  zero/(C kappa3) at a=0.4,0.2,0.1: %s  (gap/a^2: %s)" % (b1, b2, C,
              " ".join("%.8f" % row[str(a)]["ratio"] for a in (0.4, 0.2, 0.1)),
              " ".join("%.4f" % ((row[str(a)]["ratio"] - 1) / a ** 2) for a in (0.4, 0.2, 0.1))))
    RES["mixture"] = out


def cumulants_discrete(x, p):
    x = np.asarray(x, float); p = np.asarray(p, float)
    m = [float((p * x ** n).sum()) for n in range(6)]
    k2 = m[2] - m[1] ** 2
    xc = x - m[1]
    c = [float((p * xc ** n).sum()) for n in range(6)]
    k3 = c[3]
    k4 = c[4] - 3 * c[2] ** 2
    k5 = c[5] - 10 * c[3] * c[2]
    return k2, k3, k4, k5


def laws_fixed(b1, b2, k2, k3, k4, k5):
    d = 1 - b2
    c = (1 - b1) * d / (1 - b1 * b2)
    s2 = d / (1 + b2)
    D = (1 - b1) * d * d / (1 - b1 * b2 * b2)
    first = c * k3 / (2 * k2)
    second = first * (1 + c + 3 * s2 - 6 * D / c + 1.5 * s2 * k4 / k2 ** 2) - 0.375 * D * k5 / k2 ** 2
    return first, second


def fit_exponent(ds, errs):
    ld, le = np.log(np.asarray(ds)), np.log(np.abs(np.asarray(errs)))
    return float(np.polyfit(ld, le, 1)[0])


# ------------------------------------------------------------------------------------------------ sections
def sec_gauss():
    print("== Gaussian constants C = -T/(6J): independent recomputation against Table 1 / Section 3")
    claims = {(0.9, 0.999): 4.93836e-4, (0.9, 0.99): 4.44979e-3, (0.9, 0.95): 1.54646e-2, (0.95, 0.95): 1.16801e-2,
              (0.0, 0.9): 0.0380745, (0.5, 0.1): 0.0804141, (0.95, 0.1): 0.00791788, (0.0, 0.1): 0.151129,
              (0.0, 0.999): 0.000498259, (0.999, 0.999): 0.000249626, (0.5, 0.5): 0.0838324, (0.9, 0.5): 0.0253987,
              (0.0, 0.0): 1 / 6}
    out = {}
    for (b1, b2), cl in claims.items():
        r = gaussC(b1, b2)
        S = (1 - b1 ** 2) / (6 * (1 + b1 + b1 ** 2))
        out["%g,%g" % (b1, b2)] = dict(C=r["C"], claim=cl, rel=(r["C"] - cl) / cl, C_over_S=r["C"] / S, conv=r["relchange"])
        print("  (%.3g,%.4g)  C=%.6e  claim=%.6e  rel=%+.1e  C/S=%.4f  conv=%.0e" % (b1, b2, r["C"], cl, (r["C"] - cl) / cl, r["C"] / S, r["relchange"]))
    RES["gauss_table"] = out
    print("== beta2 -> 0 with beta1 > 0 (note: T -> -sqrt(2/pi)(1-b1^2), J slope b1/sqrt(2 pi), C(0.9,1e-8)=0.003317)")
    b0 = {}
    for b1 in (0.5, 0.9):
        Js = {}
        for b2 in (1e-4, 1e-6, 1e-8, 1e-12):
            J, T, C, L = gaussJT(b1, b2, width=0.5)
            Js[b2] = J
            asym = (1 - b1 ** 2) / (3 * b1 * math.log(1 / b2))
            b0["%g,%g" % (b1, b2)] = dict(J=J, T=T, C=C, asym=asym)
            print("  b1=%.2f b2=%.0e  J=%.6f T=%.6f (limit %.6f) C=%.6f  asym=%.6f" % (b1, b2, J, T, -math.sqrt(2 / math.pi) * (1 - b1 ** 2), C, asym))
        sl = (Js[1e-8] - Js[1e-6]) / math.log(100)
        print("  slope of J in log(1/b2) between 1e-6 and 1e-8: %.5f (predicted %.5f)" % (sl, b1 / math.sqrt(2 * math.pi)))
        b0["slope_%g" % b1] = sl
    RES["beta2_to_0"] = b0
    print("== beta2 -> 1: (C/(c/2)-1)/d and remainder/d^2 (note: -3.491 (b1=0), -1.997 diag at d=5e-4; +16.9, +6.24)")
    t1 = {}
    for d in (1e-2, 3e-3, 1e-3, 5e-4):
        for tag, b1 in (("b1=0", 0.0), ("b1=0.9", 0.9), ("diag", 1 - d)):
            b2 = 1 - d
            C = gaussC(b1, b2)["C"]
            c = (1 - b1) * d / (1 - b1 * b2); s2 = d / (1 + b2); D = (1 - b1) * d * d / (1 - b1 * b2 * b2)
            br = 1 + c + 3 * s2 - 6 * D / c
            t1["%s,%g" % (tag, d)] = dict(slope=(C / (c / 2) - 1) / d, rem=(C / (c / 2) - br) / d ** 2)
            print("  d=%.0e %-7s (C/(c/2)-1)/d=%.4f  (C/(c/2)-bracket)/d^2=%.3f" % (d, tag, (C / (c / 2) - 1) / d, (C / (c / 2) - br) / d ** 2))
    RES["beta2_to_1"] = t1


def sec_eps():
    print("== eps > 0, Gaussian (note: C(1)/C(0)=0.50337 at (0.9,0.99); C(10)/C(0)=0.10267 at (0,0.9); 0.55660 at (0,0);"
          " Linf(0.9,0.99)=4.52151e-3; (1+e)C(e)/C(0) in [1,1.0161] at (0.9,0.99), [1,1.0019] at (0.9,0.999))")
    out = {}
    for b1, b2 in ((0.9, 0.99), (0.9, 0.999), (0.0, 0.9), (0.0, 0.0)):
        C0 = gaussC(b1, b2)
        row = {"C0": C0["C"], "Linf": C0["Linf"]}
        rs = []
        for e in (0.01, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0, 1000.0):
            Ce = gaussC(b1, b2, eps=e)["C"]
            row[str(e)] = Ce / C0["C"]
            rs.append((1 + e) * Ce / C0["C"])
        row["range_1pe"] = [min(rs + [1.0]), max(rs + [1.0])]
        out["%g,%g" % (b1, b2)] = row
        print("  (%g,%g) C0=%.6e Linf=%.6e  C(0.1)/C0=%.5f C(1)/C0=%.5f C(10)/C0=%.5f C(1000)/C0=%.5f  (1+e)C/C0 in [%.4f,%.4f]"
              % (b1, b2, C0["C"], C0["Linf"], row["0.1"], row["1.0"], row["10.0"], row["1000.0"], *row["range_1pe"]))
    RES["eps_gauss"] = out


def sec_lattice():
    print("== fixed batch, lattice laws: exact zeros, first/second-order laws, fitted exponents")
    out = {}
    q = 0.2
    two = Discrete([1 - q, -q], [q, 1 - q])
    k2, k3, k4, k5 = cumulants_discrete([1 - q, -q], [q, 1 - q])
    claims = {(0.0, 0.02): 0.006120112, (0.0, 0.01): 0.003030031, (0.0, 0.005): 0.001507505, (0.0, 0.002): 0.000601200,
              (0.9, 0.02): 0.005195696, (0.9, 0.01): 0.002781272, (0.9, 0.005): 0.001442791, (0.9, 0.002): 0.000590584}
    tab = {}
    for (b1, d), cl in claims.items():
        z = zero(two, b1, 1 - d, cl)
        f, s = laws_fixed(b1, 1 - d, k2, k3, k4, k5)
        tab["%g,%g" % (b1, d)] = dict(zero=z, claim=cl, rel=(z - cl) / cl, first=(f - z) / z, second=(s - z) / z)
        print("  two-point q=0.2 b1=%.1f d=%.3f zero=%.9f claim=%.9f rel=%+.1e first=%+.3f%% second=%+.2e"
              % (b1, d, z, cl, (z - cl) / cl, 100 * (f - z) / z, (s - z) / z))
    out["two_point_table"] = tab
    # rates: several laws, beta1 inside and outside the hypothesis beta1 <= beta2
    laws = {
        "two-point q=0.2": ([0.8, -0.2], [0.2, 0.8]),
        "two-point q=0.01": ([0.99, -0.01], [0.01, 0.99]),
        "three-point {-0.875,0.125,3.125}": ([-1.0, 0.0, 3.0], [0.5, 0.375, 0.125]),
    }
    ds = [8e-3, 4e-3, 2e-3]
    rates = {}
    for name, (x, p) in laws.items():
        x = np.asarray(x); p = np.asarray(p); x = x - (p * x).sum()
        law = Discrete(x, p)
        k2, k3, k4, k5 = cumulants_discrete(x, p)
        for btag in ("b1=0", "b1=0.9", "b1=b2", "b1=1-d/10 (>b2)"):
            e1, e2, zs = [], [], []
            for d in ds:
                b2 = 1 - d
                b1 = {"b1=0": 0.0, "b1=0.9": 0.9, "b1=b2": b2, "b1=1-d/2 (>b2)": 1 - d / 2, "b1=1-d/10 (>b2)": 1 - d / 10}[btag]
                f, s = laws_fixed(b1, b2, k2, k3, k4, k5)
                z = zero(law, b1, b2, s, G1=f)
                zs.append(z); e1.append(z - f); e2.append(z - s)
            p1, p2 = fit_exponent(ds, e1), fit_exponent(ds, e2)
            rates["%s | %s" % (name, btag)] = dict(d=ds, zeros=zs, err_first=e1, err_second=e2, exp_first=p1, exp_second=p2,
                                                   K_first=[abs(e) / dd ** 2 for e, dd in zip(e1, ds)])
            print("  %-32s %-16s zeros=%s  |err1|/d^2=%s exp1=%.2f exp2=%.2f"
                  % (name, btag, " ".join("%.4e" % z for z in zs), " ".join("%.3g" % (abs(e) / dd ** 2) for e, dd in zip(e1, ds)), p1, p2))
    out["rates"] = rates
    RES["lattice"] = out


def sec_exp():
    print("== Exp(1)-1, b = 1: exact zeros (note: (0,0.9) 0.0682628; (0.9,0.99) 0.0086453; (0,0.99) 0.0093501;"
          " (0,0.98) 0.0177408; (0,0.998) 0.00196962; (0.9,0.998) 0.00193565; oracle (0.9,0.99) -6.14e-4, (0.9,0.999) -8.58e-6)")
    law = ExpLaw()
    out = {}
    for b1, b2, cl in ((0.0, 0.9, 0.0682628), (0.9, 0.99, 0.0086453), (0.0, 0.99, 0.0093501), (0.0, 0.98, 0.0177408),
                       (0.0, 0.998, 0.00196962), (0.9, 0.998, 0.00193565), (0.9, 0.999, 9.83e-4)):
        z = zero(law, b1, b2, cl)
        z2 = zero(law, b1, b2, cl, width=0.5)
        f, s = laws_fixed(b1, b2, 1.0, 2.0, 6.0, 24.0)
        out["%g,%g" % (b1, b2)] = dict(zero=z, claim=cl, rel=(z - cl) / cl, conv=abs(z2 - z) / abs(z), first=(f - z) / z, second=(s - z) / z)
        print("  (%g,%g) zero=%.7f claim=%.7f rel=%+.1e conv=%.0e first=%+.3f%% second=%+.3f%%"
              % (b1, b2, z, cl, (z - cl) / cl, abs(z2 - z) / abs(z), 100 * (f - z) / z, 100 * (s - z) / z))
    for b1, b2, cl in ((0.9, 0.99, -6.14e-4), (0.0, 0.99, -7.50e-4)):
        c = (1 - b1) * (1 - b2) / (1 - b1 * b2)
        z = zero(law, b1, b2, cl, shift=c * 2.0 / 2.0)
        out["oracle %g,%g" % (b1, b2)] = dict(zero=z, claim=cl)
        print("  oracle (%g,%g): zero=%.4e claim=%.3e" % (b1, b2, z, cl))
    # the oracle at (0.9,0.999), the rates in d and eps > 0 at a fixed law are in sec_exp2 (worker pool)
    RES["exp_b1"] = out


def _rare1_task(args):
    b1, b2, x, cl = args
    lam = x * (1 - b2)
    kk = np.arange(8)
    pk = np.exp(-lam + kk * math.log(lam) - special.gammaln(kk + 1))
    law = Discrete(-kk.astype(float), pk / pk.sum())  # g = a - K, a = G
    C = gaussC(b1, b2)["C"]
    z = zero(law, b1, b2, cl * lam)
    return b1, b2, x, cl, z / lam, 1 - C / lam


def sec_rare():
    print("== rare events, Poisson limit (note: p_eq/pi at x=1: 0.507 (0.9,0.999), 0.532 (0.9,0.99), 0.616 (0.9,0.95);"
          " x=0.5: 0.145, 0.186, 0.264; x=0.3: 0.0244 (0.9,0.99); x=3: 0.915 (0.95,0.95), 0.847 (0.9,0.99); x=0.2: 1.5e-4 (0.9,0.999))")
    import multiprocessing as mpc
    tasks = [(0.9, 0.999, 1.0, 0.507), (0.9, 0.99, 1.0, 0.532), (0.9, 0.95, 1.0, 0.616), (0.9, 0.999, 0.5, 0.145),
             (0.9, 0.99, 0.5, 0.186), (0.9, 0.95, 0.5, 0.264), (0.9, 0.99, 0.3, 0.0244), (0.95, 0.95, 3.0, 0.915),
             (0.9, 0.99, 3.0, 0.847), (0.9, 0.999, 0.2, 1.5e-4)]
    with mpc.Pool(min(len(tasks), len(os.sched_getaffinity(0)))) as pool:
        res = pool.map(_rare1_task, tasks, chunksize=1)
    out = {}
    for b1, b2, x, cl, pe, lw in res:
        out["%g,%g,x=%g" % (b1, b2, x)] = dict(p_over_pi=pe, claim=cl, law=lw)
        print("  (%g,%g) x=%g  p_eq/pi=%.4g claim=%.4g  law 1-C/lambda=%.4f" % (b1, b2, x, pe, cl, lw))
    RES["rare"] = out


def sec_rare2():
    """Scope of the threshold 'p_eq/pi accurate to 10% for b pi >= 0.69 (1-b2) when b2 >= 0.99' (shown in the note
    for b1 = 0.9 only): other b1 at b2 in {0.99, 0.999}; relative error of 1 - C/lambda at x = b pi/(1-b2)."""
    print("== rare events: scope of the 0.69 (1-b2) threshold for other beta1")
    out = {}
    for b1, b2 in ((0.0, 0.99), (0.99, 0.99), (0.0, 0.999)):
        C = gaussC(b1, b2)["C"]
        row = {}
        for x in (0.69, 1.0, 2.0, 5.0):
            lam = x * (1 - b2)
            kk = np.arange(8)
            pk = np.exp(-lam + kk * math.log(lam) - special.gammaln(kk + 1))
            law = Discrete(-kk.astype(float), pk / pk.sum())
            z = zero(law, b1, b2, max(1 - C / lam, 0.05) * lam)
            pe = z / lam
            row[str(x)] = dict(p_over_pi=pe, law=1 - C / lam, relerr=(1 - C / lam - pe) / pe)
        worst = max(abs(r["relerr"]) for r in row.values())
        out["%g,%g" % (b1, b2)] = dict(rows=row, worst_relerr_x_ge_0p69=worst)
        print("  (%g,%g): rel. error of 1-C/lambda at x=0.69,1,2,5: %s  worst=%.3f"
              % (b1, b2, " ".join("%+.3f" % row[str(x)]["relerr"] for x in (0.69, 1.0, 2.0, 5.0)), worst))
    RES["rare_scope"] = out


def _rare_task(args):
    b1, b2, x, C = args
    lam = x * (1 - b2)
    kk = np.arange(8)
    pk = np.exp(-lam + kk * math.log(lam) - special.gammaln(kk + 1))
    law = Discrete(-kk.astype(float), pk / pk.sum())
    z = zero(law, b1, b2, max(1 - C / lam, 0.05) * lam)
    return b1, b2, x, z / lam, 1 - C / lam


def sec_rare3():
    """Threshold x* = b pi/(1-b2) above which 1 - C/(b pi) is within 10% of the exact p_eq/pi, for settings the note
    did not test (worker pool; run on the cluster)."""
    import multiprocessing as mpc
    print("== rare events: 10% threshold x* for untested (beta1, beta2)")
    xs = [0.5, 0.6, 0.69, 0.8, 0.9, 1.0, 1.12, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 5.0, 10.0]
    sets = [(0.99, 0.99), (0.0, 0.99), (0.5, 0.99), (0.9, 0.9), (0.0, 0.95), (0.9, 0.99), (0.9, 0.999)]
    Cs = {st: gaussC(*st)["C"] for st in sets}
    tasks = [(b1, b2, x, Cs[(b1, b2)]) for (b1, b2) in sets for x in xs]
    with mpc.Pool(min(len(tasks), len(os.sched_getaffinity(0)))) as pool:
        res = pool.map(_rare_task, tasks, chunksize=1)
    out = {}
    for st in sets:
        rows = sorted([r for r in res if (r[0], r[1]) == st], key=lambda r: r[2])
        rel = [(r[4] - r[3]) / r[3] for r in rows]
        thr = None
        for i in range(len(rows)):
            if all(abs(e) <= 0.10 for e in rel[i:]):
                thr = rows[i][2]
                break
        out["%g,%g" % st] = dict(x=[r[2] for r in rows], p_over_pi=[r[3] for r in rows], law=[r[4] for r in rows], relerr=rel, threshold_grid=thr)
        print("  (%g,%g): relerr %s  -> 10%% threshold on this grid x* = %s" % (st[0], st[1], " ".join("%+.3f" % e for e in rel), thr))
    RES["rare_threshold"] = out


def _exp_task(args):
    kind, b1, d, eps = args
    law = ExpLaw()
    b2 = 1 - d
    c = (1 - b1) * d / (1 - b1 * b2)
    if kind == "oracle":
        return args, zero(law, b1, b2, -8.58e-6, shift=c), None, None
    f, sc = laws_fixed(b1, b2, 1.0, 2.0, 6.0, 24.0)
    if kind == "rate":
        return args, zero(law, b1, b2, sc, G1=f), f, sc
    f = c * 2.0 / (2 * 1.0 * (1.0 + eps))
    return args, zero(law, b1, b2, f, eps=eps), f, None


def sec_exp2():
    """Exp(1)-1, b = 1 (worker pool): oracle zero at (0.9,0.999); rates of the first/second-order laws; eps > 0 at a
    fixed law (Remark (iv): zero = c kappa3/(2 sigma (sigma+eps)) + O(d^2))."""
    import multiprocessing as mpc
    print("== Exp(1)-1, b=1: oracle (0.9,0.999), rates in d, eps > 0 at fixed law")
    ds = [8e-3, 4e-3, 2e-3, 1e-3]
    tasks = [("oracle", 0.9, 1e-3, 0.0)] + [("rate", b1, d, 0.0) for b1 in (0.0, 0.9) for d in ds] + \
            [("eps", 0.9, d, e) for e in (0.3, 3.0) for d in ds]
    with mpc.Pool(min(len(tasks), len(os.sched_getaffinity(0)))) as pool:
        res = pool.map(_exp_task, tasks, chunksize=1)
    out = {}
    for a, z, f, sc in res:
        if a[0] == "oracle":
            out["oracle 0.9,0.999"] = dict(zero=z, claim=-8.58e-6)
            print("  oracle (0.9,0.999): zero=%.4e claim=-8.58e-6" % z)
    for b1 in (0.0, 0.9):
        rows = sorted([r for r in res if r[0][0] == "rate" and r[0][1] == b1], key=lambda r: -r[0][2])
        dd = [r[0][2] for r in rows]; e1 = [r[1] - r[2] for r in rows]; e2 = [r[1] - r[3] for r in rows]
        out["rate b1=%g" % b1] = dict(d=dd, err1=e1, err2=e2, err1_over_d2=[e / x ** 2 for e, x in zip(e1, dd)],
                                      err2_over_d3=[e / x ** 3 for e, x in zip(e2, dd)], p1=fit_exponent(dd, e1), p2=fit_exponent(dd, e2))
        print("  Exp b1=%g: err1/d^2=%s err2/d^3=%s  exponents %.3f, %.3f" % (b1, " ".join("%+.4g" % (e / x ** 2) for e, x in zip(e1, dd)),
              " ".join("%+.4g" % (e / x ** 3) for e, x in zip(e2, dd)), fit_exponent(dd, e1), fit_exponent(dd, e2)))
    for e in (0.3, 3.0):
        rows = sorted([r for r in res if r[0][0] == "eps" and r[0][3] == e], key=lambda r: -r[0][2])
        dd = [r[0][2] for r in rows]; e1 = [r[1] - r[2] for r in rows]
        out["eps=%g" % e] = dict(d=dd, zeros=[r[1] for r in rows], first=[r[2] for r in rows], err_over_d2=[x / y ** 2 for x, y in zip(e1, dd)],
                                 p=fit_exponent(dd, e1))
        print("  Exp b1=0.9 eps=%g: zero=%s  (zero - c k3/(2s(s+eps)))/d^2=%s  exponent %.3f" % (e, " ".join("%.5e" % r[1] for r in rows),
              " ".join("%+.4g" % (x / y ** 2) for x, y in zip(e1, dd)), fit_exponent(dd, e1)))
    RES["exp_b1_part2"] = out


def _binom_task(args):
    b1, b2, b, C = args
    q = 0.2
    k = np.arange(b + 1)
    pk = np.exp(special.gammaln(b + 1) - special.gammaln(k + 1) - special.gammaln(b - k + 1) + k * math.log(q) + (b - k) * math.log(1 - q))
    keep = pk > 1e-30
    law = Discrete(k[keep] / b - q, pk[keep] / pk[keep].sum())
    z = zero(law, b1, b2, C * 0.6 / b)
    return b1, b2, b, z, z * b / 0.6


def sec_binom():
    """Large-batch law for a LATTICE law (two-point q = 0.2 per sample, batch mean = Bin(b,q)/b - q): b G* sigma^2/kappa_3
    -> C ? (not claimed by T2, which leaves lattice laws at large b open; T3 Theorem A claims it). Worker pool."""
    import multiprocessing as mpc
    print("== large batches, lattice batch means: b G* sigma^2/kappa_3 against C")
    sets = [(0.9, 0.99), (0.0, 0.9), (0.5, 0.1), (0.95, 0.95)]
    Cs = {st: gaussC(*st)["C"] for st in sets}
    tasks = [(b1, b2, b, Cs[(b1, b2)]) for (b1, b2) in sets for b in (4, 16, 64, 256)]
    with mpc.Pool(min(len(tasks), len(os.sched_getaffinity(0)))) as pool:
        res = pool.map(_binom_task, tasks, chunksize=1)
    out = {}
    for st in sets:
        rows = sorted([r for r in res if (r[0], r[1]) == st], key=lambda r: r[2])
        out["%g,%g" % st] = dict(C=Cs[st], b=[r[2] for r in rows], scaled=[r[4] for r in rows], relgap=[(r[4] - Cs[st]) / Cs[st] for r in rows])
        print("  (%g,%g) C=%.6e  (bG*s^2/k3 - C)/C at b=4,16,64,256: %s   x b: %s" % (st[0], st[1], Cs[st],
              " ".join("%+.3e" % ((r[4] - Cs[st]) / Cs[st]) for r in rows), " ".join("%+.3f" % (r[2] * (r[4] - Cs[st]) / Cs[st]) for r in rows)))
    RES["binom_large_b"] = out


def _second_task(args):
    name, x, p, b1tag, d = args
    x = np.asarray(x, float); p = np.asarray(p, float); x = x - (p * x).sum()
    law = Discrete(x, p)
    k2, k3, k4, k5 = cumulants_discrete(x, p)
    b2 = 1 - d
    b1 = {"b1=0": 0.0, "b1=0.5": 0.5, "b1=0.9": 0.9, "b1=0.99": 0.99, "b1=b2": b2}[b1tag]
    f, sc = laws_fixed(b1, b2, k2, k3, k4, k5)
    z = zero(law, b1, b2, sc, G1=f)
    return name, b1tag, d, z, f, sc


def sec_second():
    """Rate of the second-order law of Theorem 'second' at small d (cluster: worker pool)."""
    import multiprocessing as mpc
    print("== second-order law, small d: |zero - second|/d^3 and fitted exponents")
    laws = {"two-point q=0.2": ([0.8, -0.2], [0.2, 0.8]),
            "{-1,0,3} p=(.6,.2,.2)": ([-1.0, 0.0, 3.0], [0.6, 0.2, 0.2]),
            "{-1,0,9} p=(.09,.9,.01)": ([-1.0, 0.0, 9.0], [0.09, 0.9, 0.01])}
    ds = [4e-3, 2e-3, 1e-3, 5e-4, 2.5e-4]
    tasks = [(n, x, p, bt, d) for n, (x, p) in laws.items() for bt in ("b1=0", "b1=0.5", "b1=0.9", "b1=0.99", "b1=b2") for d in ds]
    nw = min(len(tasks), len(os.sched_getaffinity(0)))
    with mpc.Pool(nw) as pool:
        res = pool.map(_second_task, tasks, chunksize=1)
    out = {}
    for n in laws:
        for bt in ("b1=0", "b1=0.5", "b1=0.9", "b1=0.99", "b1=b2"):
            rows = [r for r in res if r[0] == n and r[1] == bt]
            rows.sort(key=lambda r: -r[2])
            dd = [r[2] for r in rows]; e2 = [r[3] - r[5] for r in rows]; e1 = [r[3] - r[4] for r in rows]
            pe = [float(np.log(abs(e2[i] / e2[i + 1])) / np.log(dd[i] / dd[i + 1])) for i in range(len(dd) - 1)]
            out["%s | %s" % (n, bt)] = dict(d=dd, zeros=[r[3] for r in rows], err1=e1, err2=e2, local_exp2=pe,
                                            err2_over_d3=[e / x ** 3 for e, x in zip(e2, dd)], err1_over_d2=[e / x ** 2 for e, x in zip(e1, dd)])
            print("  %-22s %-7s err2/d^3=%s  local exponents=%s  err1/d^2=%s" % (n, bt, " ".join("%+.3g" % (e / x ** 3) for e, x in zip(e2, dd)),
                  " ".join("%.2f" % v for v in pe), " ".join("%+.3g" % (e / x ** 2) for e, x in zip(e1, dd))))
    RES["second_small_d"] = out


def sec_mc():
    """Direct simulation (numba): Adam's buffers at frozen G, two-point lattice law q = 0.2, b = 1, (0.9, 0.99) and
    Exp(1)-1 at (0.9, 0.99); phi at G* +- h with common random numbers; and Adam on f(w) = w^2/2 (sign check)."""
    import numba

    @numba.njit(cache=False)
    def run_phi(G, h, b1, b2, kind, q, nchain, nstep, burn, seed):
        np.random.seed(seed)
        acc = np.zeros(3)
        for ch in range(nchain):
            m = np.zeros(3); v = np.zeros(3)
            Gs = np.array([G - h, G, G + h])
            for j in range(3):
                m[j] = Gs[j]
                v[j] = Gs[j] ** 2 + (q * (1 - q) if kind == 0 else 1.0)
            for t in range(nstep):
                if kind == 0:
                    xi = (1.0 - q) if np.random.random() < q else -q
                else:
                    xi = np.random.exponential() - 1.0
                for j in range(3):
                    g = Gs[j] + xi
                    m[j] = b1 * m[j] + (1 - b1) * g
                    v[j] = b2 * v[j] + (1 - b2) * g * g
                    if t >= burn:
                        acc[j] += m[j] / math.sqrt(v[j])
        return acc / (nchain * (nstep - burn))

    @numba.njit(cache=False)
    def run_quad(lr, b1, b2, kind, q, nchain, nstep, burn, seed):
        np.random.seed(seed)
        s = 0.0
        for ch in range(nchain):
            w = 0.0; m = 0.0; v = (q * (1 - q) if kind == 0 else 1.0)
            for t in range(nstep):
                if kind == 0:
                    xi = (1.0 - q) if np.random.random() < q else -q
                else:
                    xi = np.random.exponential() - 1.0
                g = w + xi
                m = b1 * m + (1 - b1) * g
                v = b2 * v + (1 - b2) * g * g
                w -= lr * m / math.sqrt(v)
                if t >= burn:
                    s += w
        return s / (nchain * (nstep - burn))

    out = {}
    q = 0.2
    two = Discrete([1 - q, -q], [q, 1 - q])
    for name, kind, law, b1, b2 in (("two-point q=0.2", 0, two, 0.9, 0.99), ("Exp(1)-1", 1, ExpLaw(), 0.9, 0.99)):
        k2, k3 = (q * (1 - q), q * (1 - q) * (1 - 2 * q)) if kind == 0 else (1.0, 2.0)
        f, _ = laws_fixed(b1, b2, k2, k3, 0, 0)
        G = zero(law, b1, b2, f)
        h = 0.5 * abs(G)
        reps = []
        for sd in range(8):
            reps.append(run_phi(G, h, b1, b2, kind, q, 400, 250000, 4000, 1000 + sd))
        reps = np.array(reps)
        # zero by linear interpolation through the three points, per seed (common random numbers)
        slope = (reps[:, 2] - reps[:, 0]) / (2 * h)
        zmc = G - reps[:, 1] / slope
        n = 8 * 400 * (250000 - 4000)
        out[name] = dict(exact_zero=G, mc_zero_mean=float(zmc.mean()), mc_zero_se=float(zmc.std(ddof=1) / math.sqrt(len(zmc))),
                         phi_at_zero=float(reps[:, 1].mean()), phi_se=float(reps[:, 1].std(ddof=1) / math.sqrt(len(zmc))), samples=n)
        print("  MC %s (%g,%g): exact zero %.6e, MC zero %.6e +- %.1e (8 seeds x 400 chains x 246000 steps = %.2e samples); phi(G*)=%.2e +- %.1e"
              % (name, b1, b2, G, zmc.mean(), zmc.std(ddof=1) / math.sqrt(len(zmc)), n, reps[:, 1].mean(), reps[:, 1].std(ddof=1) / math.sqrt(len(zmc))))
        # Adam on f(w) = w^2/2: the mean iterate is the gradient at the limit; sign and size vs G*
        for lr in (1e-3, 3e-4):
            vals = np.array([run_quad(lr, b1, b2, kind, q, 200, 400000, 100000, 77 + sd) for sd in range(6)])
            out[name]["quad_lr%g" % lr] = dict(mean=float(vals.mean()), se=float(vals.std(ddof=1) / math.sqrt(6)))
            print("    Adam on w^2/2, lr=%g: mean iterate %.4e +- %.1e (6 seeds x 200 chains x 300000 steps); G*=%.4e"
                  % (lr, vals.mean(), vals.std(ddof=1) / math.sqrt(6), G))
    RES["mc"] = out


def main():
    secs = sys.argv[1:] or ["gauss", "eps", "lattice", "exp", "rare"]
    t0 = time.time()
    if os.path.exists(OUT):
        try:
            RES.update(json.load(open(OUT)))
        except Exception:
            pass
    for s in secs:
        before = set(RES)
        globals()["sec_" + s]()
        DONE.update(set(RES) - before | {"gauss_table", "beta2_to_0", "beta2_to_1"} if s == "gauss" else set(RES) - before)
        DONE.update({"gauss": ["gauss_table", "beta2_to_0", "beta2_to_1"], "eps": ["eps_gauss"], "lattice": ["lattice"],
                     "exp": ["exp_b1"], "rare": ["rare"], "rare2": ["rare_scope"], "second": ["second_small_d"], "mixture": ["mixture"], "rare3": ["rare_threshold"], "exp2": ["exp_b1_part2"], "binom": ["binom_large_b"], "mc": ["mc"]}[s])
        print("  [%s done, %.0f s]" % (s, time.time() - t0))
        cur = {}
        if os.path.exists(OUT):  # merge with what another run wrote meanwhile
            try:
                cur = json.load(open(OUT))
            except Exception:
                cur = {}
        cur.update({k: RES[k] for k in RES if k in DONE or k not in cur})
        json.dump(cur, open(OUT, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
