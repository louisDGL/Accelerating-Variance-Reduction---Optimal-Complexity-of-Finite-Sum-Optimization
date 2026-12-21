"""T2 (Adam study, 2026-12-21): first-order law of the zero G* of Adam's stationary mean field in dimension one.

Prints every number of paper/adam/notes/t2_first_order_law.tex and writes adam/results/t2_constants.json.
Run from the repository root (a few minutes, one core):
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 19 python3 adam/checks/t2_constants.py

Notation: w_k = (1-b1) b1^k, u_k = (1-b2) b2^k, m = sum_k w_k y_k, v = sum_k u_k y_k^2, P(l) = prod_k (1+2 l u_k)^(-1/2).
Gaussian constants (eps = 0), with K(l) = pi^(-1/2) l^(-1/2):
    J = int K(l) P(l) sum_j w_j / (1 + 2 l u_j) dl
    T = -6 int K(l) l P(l) sum_k w_k u_k / (1 + 2 l u_k)^2 dl
    C = -T / (6 J)             (G* = C kappa_3 / (sigma^2 b) + o(1/b))
With eps > 0 and e = eps sqrt(b) / sigma the kernel becomes K_e(l) = pi^(-1/2) l^(-1/2) [1 - e sqrt(pi l) erfcx(e sqrt l)].
Exact mean field for any noise law (H9): phi(G) = int K(l) [sum_j w_j A(l u_j)/Cm(l u_j)] prod_k Cm(l u_k) dl with
Cm(t) = E exp(-t g^2), A(t) = E[g exp(-t g^2)], g = G + xi.
All lambda integrals are trapezoidal rules in s = log(lambda) (the integrands are analytic in a strip of half-width
pi/2 around the real s axis, so the rule converges geometrically); every value is checked by halving the step.
"""
import json, math, os, sys, time, warnings
import numpy as np
from scipy import integrate, optimize, special

warnings.simplefilter("ignore", integrate.IntegrationWarning)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "adam", "results", "t2_constants.json")
RES = {}


def sign_const(b1):
    """Signum with momentum b1 (paper I): rho_3 / (6 rho_2) = (1 - b1^2) / (6 (1 + b1 + b1^2))."""
    return (1 - b1 ** 2) / (6 * (1 + b1 + b1 ** 2))


def cfirst(b1, b2):
    """c = sum_k w_k u_k = (1-b1)(1-b2)/(1-b1 b2)."""
    return (1 - b1) * (1 - b2) / (1 - b1 * b2)


def c1_terms(b1, b2):
    """Next-order bracket of the beta2 -> 1 expansion (Gaussian noise): 1 + c + 3 s2 - 6 d/c."""
    d2 = 1 - b2
    c = cfirst(b1, b2)
    s2 = d2 / (1 + b2)
    dc = d2 * (1 - b1 * b2) / (1 - b1 * b2 ** 2)
    return c, s2, dc


# ----------------------------------------------------------------------------------------------------------------
# Gaussian constants J, T, C (b -> infinity), eps = e * sigma / sqrt(b)
# ----------------------------------------------------------------------------------------------------------------

def lags(b2, lam_max, tol=1e-18):
    """u_k for the lags that matter (2 lam_max u_k > tol); the rest is summed in closed form (linear term)."""
    if b2 == 0.0:
        return np.array([1.0]), 0.0
    d2 = 1 - b2
    K = int(math.ceil(math.log(tol / (2 * lam_max * d2)) / math.log(b2))) + 1
    K = max(K, 1)
    k = np.arange(K)
    u = d2 * b2 ** k
    tail = b2 ** K  # sum_{k >= K} u_k
    return u, tail


def kernel(lam, e):
    if e == 0.0:
        return lam ** -0.5 / math.sqrt(math.pi)
    z = e * np.sqrt(lam)
    return lam ** -0.5 / math.sqrt(math.pi) * (1.0 - z * math.sqrt(math.pi) * special.erfcx(z))


def gauss_JT(b1, b2, e=0.0, h=0.125, smin=-90.0, smax=None, chunk=64):
    """Return J, T, C for Gaussian lags (standardized units, sigma = 1, b absorbed)."""
    if smax is None:
        smax = 80.0
        if b2 > 0:  # cut where log P < -150 (the integrands carry at most a power of lambda)
            sc = np.arange(-5.0, 80.0, 0.5)
            uc, tc = lags(b2, math.exp(80.0), tol=1e-12)
            lp = np.array([-0.5 * np.log1p(2 * math.exp(x) * uc).sum() for x in sc])
            hit = np.nonzero(lp < -150 - 1.5 * sc)[0]
            if len(hit):
                smax = float(sc[hit[0]])
    s = np.arange(smin, smax + h / 2, h)
    lam = np.exp(s)
    u, tail = lags(b2, lam[-1])
    w = (1 - b1) * b1 ** np.arange(len(u))
    wtail = b1 ** len(u)  # total weight of the omitted lags (u_k ~ 0 there: 1/(1+2 l u) ~ 1)
    logP = np.empty_like(lam)
    SJ = np.empty_like(lam)
    ST = np.empty_like(lam)
    for i0 in range(0, len(lam), chunk):
        L = lam[i0:i0 + chunk, None]
        x = 2 * L * u[None, :]
        logP[i0:i0 + chunk] = -0.5 * np.log1p(x).sum(axis=1) - L[:, 0] * tail
        SJ[i0:i0 + chunk] = (w[None, :] / (1 + x)).sum(axis=1) + wtail
        ST[i0:i0 + chunk] = (w[None, :] * u[None, :] / (1 + x) ** 2).sum(axis=1)
    if b2 == 0.0:
        # v = y_0^2 only: lags j >= 1 of m are not damped (this is where J diverges when b1 > 0)
        SJ = w[0] / (1 + 2 * lam) + (1 - w[0])
        ST = w[0] * 1.0 / (1 + 2 * lam) ** 2
    K = kernel(lam, e)
    P = np.exp(logP)
    fJ = K * P * SJ * lam            # d lambda = lambda ds
    fT = -6 * K * lam * P * ST * lam
    J = h * fJ.sum()
    T = h * fT.sum()
    # end checks: the integrand must be negligible at both ends
    endJ = max(abs(fJ[0]), abs(fJ[-1])) / abs(J)
    endT = max(abs(fT[0]), abs(fT[-1])) / abs(T) if T != 0 else 0.0
    return J, T, -T / (6 * J), max(endJ, endT)


def gauss_C(b1, b2, e=0.0, check=True):
    J, T, C, end = gauss_JT(b1, b2, e, h=0.25)
    if not check:
        return J, T, C, None
    J2, T2, C2, end2 = gauss_JT(b1, b2, e, h=0.125)
    err = abs(C2 - C) / abs(C2)
    return J2, T2, C2, max(err, end2)


def mp_C(b1, b2, dps=30):
    """Independent evaluation with mpmath (quad in s = log lambda, Euler-Maclaurin-free exact sums of the lags)."""
    import mpmath as mp
    mp.mp.dps = dps
    b1m, b2m = mp.mpf(b1), mp.mpf(b2)
    d2 = 1 - b2m
    # lags: keep those with 2 lam u_k > 1e-40 at lam = 1e8, then the linear tail
    K = int(mp.ceil(mp.log(mp.mpf('1e-40') / (2 * mp.mpf('1e8') * d2)) / mp.log(b2m))) + 1
    u = [d2 * b2m ** k for k in range(K)]
    w = [(1 - b1m) * b1m ** k for k in range(K)]
    tail = b2m ** K
    wtail = b1m ** K

    def parts(s):
        lam = mp.e ** s
        logP = -lam * tail
        SJ = wtail
        ST = mp.mpf(0)
        for uk, wk in zip(u, w):
            x = 2 * lam * uk
            logP -= mp.log1p(x) / 2
            SJ += wk / (1 + x)
            ST += wk * uk / (1 + x) ** 2
        P = mp.e ** logP
        Kl = lam ** mp.mpf(-0.5) / mp.sqrt(mp.pi)
        return Kl * P * SJ * lam, -6 * Kl * lam * P * ST * lam

    pts = [-120, -40, -10, 0, 5, 10, 20, 40]
    J = mp.quad(lambda s: parts(s)[0], pts)
    T = mp.quad(lambda s: parts(s)[1], pts)
    return float(J), float(T), float(-T / (6 * J))


# ----------------------------------------------------------------------------------------------------------------
# Exact mean field (H9) for xi = mean of b i.i.d. Exp(1) - 1 variables (sigma^2 = 1, kappa_3 = 2 per sample)
# ----------------------------------------------------------------------------------------------------------------

class GammaNoise:
    """xi = Y/b - 1, Y ~ Gamma(b, 1); g = G + xi. Cm(t) = E exp(-t g^2), A(t) = E g exp(-t g^2)."""

    def __init__(self, b, G):
        self.b, self.G = b, G
        import mpmath as mp
        mp.mp.dps = 60
        Gm, bm = mp.mpf(G), mp.mpf(b)
        # raw moments of Y: b (b+1) ... (b+n-1)
        nmax = 41
        EY = [mp.mpf(1)]
        for n in range(1, nmax + 1):
            EY.append(EY[-1] * (bm + n - 1))
        a = Gm - 1
        mom = []
        for p in range(nmax + 1):
            mom.append(sum(mp.binomial(p, j) * a ** (p - j) * EY[j] / bm ** j for j in range(p + 1)))
        self.mom = [float(x) for x in mom]  # E g^p

    def series(self, t, nterm=12):
        """Small-t series of Cm and A (asymptotic; used for t < t0 only)."""
        t = np.asarray(t, dtype=float)
        Cm = np.zeros_like(t)
        A = np.zeros_like(t)
        fact = 1.0
        for n in range(nterm):
            if n > 0:
                fact *= n
            Cm += (-t) ** n * self.mom[2 * n] / fact
            A += (-t) ** n * self.mom[2 * n + 1] / fact
        return Cm, A

    def direct(self, t):
        """Cm(t), A(t) by adaptive quadrature over the Gamma density (t >= t0)."""
        b, G = self.b, self.G
        logc = -math.lgamma(b)
        y0 = b * (1 - G)  # the point where g = 0

        def dens(y):
            return math.exp((b - 1) * math.log(y) - y + logc) if y > 0 else 0.0

        def fC(y):
            g = G + y / b - 1
            return math.exp(-t * g * g) * dens(y)

        def fA(y):
            g = G + y / b - 1
            return g * math.exp(-t * g * g) * dens(y)

        width = b / math.sqrt(max(t, 1e-300))  # scale of the Gaussian factor in y
        hi = max(10 * b + 50 * math.sqrt(b) + 50, y0 + 40 * width)
        brk = sorted({max(y0 - 8 * width, 0.0), y0, y0 + 8 * width, b, max(b - 5 * math.sqrt(b), 0.0),
                      b + 5 * math.sqrt(b)})
        brk = [x for x in brk if 0.0 < x < hi]
        Cm = integrate.quad(fC, 0.0, hi, points=brk, limit=400, epsabs=0, epsrel=1e-13)[0]
        A = integrate.quad(fA, 0.0, hi, points=brk, limit=400, epsabs=0, epsrel=1e-12)[0]
        # tail beyond hi: negligible (density e^{-y})
        return Cm, A


def gauss_proxy_smax(b2, m2, cut=110.0):
    """Upper end of the s-grid for the exact mean field: where the Gaussian proxy of log P (lags scaled by m2) is
    below -cut - 1.5 s."""
    sc = np.arange(-5.0 - math.log(m2), 80.0, 0.5)
    uc, tc = lags(b2, math.exp(80.0), tol=1e-12)
    for x in sc:
        if -0.5 * np.log1p(2 * math.exp(x) * m2 * uc).sum() < -cut - 1.5 * max(x, 0.0):
            return float(x)
    return 80.0


def exact_phi(b1, b2, b, G, smin=-60.0, nz=None):
    """Exact stationary mean field phi(G) = E[m/sqrt(v)] (eps = 0) for Exp(1)-1 batch means, via H9."""
    if nz is None:
        nz = GammaNoise(b, G)
    t0 = 2e-3 * max(1.0, b)
    d2 = 1 - b2
    Lq = -math.log(b2)
    target = 0.2
    if Lq <= target:
        h = max(1, int(round(target / Lq))) * Lq
        eta = Lq
    else:
        h = Lq / max(1, int(round(Lq / target)))
        eta = h
    m2 = nz.mom[2]
    smax = gauss_proxy_smax(b2, m2)
    s = np.arange(smin, smax, h)
    lam = np.exp(s)
    base = s[0] + math.log(d2)  # every log t = log(lam_i u_k) equals base + j*eta, j integer
    jmax = int(round((s[-1] + math.log(d2) - base) / eta))
    jmin = int(math.ceil((math.log(t0) - base) / eta))
    jj = np.arange(jmin, jmax + 1)
    Ctab = np.empty(len(jj))
    Atab = np.empty(len(jj))
    for q, j in enumerate(jj):
        Ctab[q], Atab[q] = nz.direct(math.exp(base + j * eta))
    Kmax = int(math.ceil(math.log(1e-22 / (lam[-1] * d2)) / math.log(b2))) + 1
    k = np.arange(Kmax)
    u = d2 * b2 ** k
    w = (1 - b1) * b1 ** k
    utail = b2 ** Kmax
    wtail = b1 ** Kmax
    phi_int = np.zeros_like(lam)
    for i, L in enumerate(lam):
        t = L * u
        small = t < t0 * (1 - 1e-9)
        Cm = np.empty_like(t)
        A = np.empty_like(t)
        if small.any():
            Cm[small], A[small] = nz.series(t[small])
        big = ~small
        if big.any():
            j = np.rint((np.log(t[big]) - base) / eta).astype(int) - jmin
            Cm[big] = Ctab[j]
            A[big] = Atab[j]
        if np.any(Cm <= 0):
            raise RuntimeError("non-positive Laplace transform")
        logP = np.log(Cm).sum() - L * utail * m2
        S = (w * A / Cm).sum() + wtail * G
        phi_int[i] = L ** 0.5 / math.sqrt(math.pi) * math.exp(logP) * S  # K(l) * l (ds) = l^{1/2}/sqrt(pi)
    end = abs(phi_int[-1])
    left = 2 * G * math.exp(smin / 2) / math.sqrt(math.pi)  # int_{-inf}^{smin} (P -> 1, S -> G)
    return h * phi_int.sum() + left, end


def exact_zero(b1, b2, b, G0):
    """Zero of the exact mean field by the secant method started at G0 and 1.1 G0."""
    Ga, Gb = G0, 1.1 * G0
    fa = exact_phi(b1, b2, b, Ga)[0]
    fb = exact_phi(b1, b2, b, Gb)[0]
    for _ in range(8):
        Gc = Gb - fb * (Gb - Ga) / (fb - fa)
        fc = exact_phi(b1, b2, b, Gc)[0]
        Ga, fa, Gb, fb = Gb, fb, Gc, fc
        if abs(Gb - Ga) < 1e-11 * abs(Gb):
            break
    return Gb, (fb - fa) / (Gb - Ga)


def fixedb_formula(b1, b2, k2, k3, k4, k5):
    """beta2 -> 1 at fixed batch (any noise law): first and second order of G*."""
    c, s2, dc = c1_terms(b1, b2)
    first = c * k3 / (2 * k2)
    second = first * (1 + c + 3 * s2 - 6 * dc + 1.5 * s2 * k4 / k2 ** 2 - 0.75 * dc * k5 / (k2 * k3))
    return first, second


def main():
    t_start = time.time()
    b1s = [0.0, 0.5, 0.9, 0.95]
    b2s = [0.0, 0.1, 0.5, 0.9, 0.95, 0.99, 0.999]
    print("== (2) Gaussian constants J, T, C(beta1, beta2) [eps = 0, b -> infinity]")
    table = {}
    for b1 in b1s:
        for b2 in b2s:
            if b2 == 0.0 and b1 > 0:
                table[f"{b1},{b2}"] = {"J": float("inf"), "T": None, "C": 0.0, "note": "J diverges (log)"}
                print(f"b1={b1:<5} b2={b2:<6} J=inf (log divergence), C = 0 (see note)")
                continue
            J, T, C, err = gauss_C(b1, b2)
            S = sign_const(b1)
            c = cfirst(b1, b2)
            table[f"{b1},{b2}"] = {"J": J, "T": T, "C": C, "relerr": err, "sign_const": S, "ratio_sign": C / S,
                                   "c_over_2": c / 2, "ratio_c2": C / (c / 2) if c > 0 else None}
            print(f"b1={b1:<5} b2={b2:<6} J={J:.9f} T={T:+.9f} C={C:.9f} (rel.err {err:.1e})  "
                  f"C/S(b1)={C / S:.6f}  C/(c/2)={C / (c / 2) if c > 0 else float('nan'):.6f}", flush=True)
    for b in [0.5, 0.9, 0.95, 0.99]:
        J, T, C, err = gauss_C(b, b)
        S = sign_const(b)
        c = cfirst(b, b)
        table[f"{b},{b}"] = {"J": J, "T": T, "C": C, "relerr": err, "sign_const": S, "ratio_sign": C / S,
                             "c_over_2": c / 2, "ratio_c2": C / (c / 2)}
        print(f"diag b1=b2={b:<5} J={J:.9f} T={T:+.9f} C={C:.9f} (rel.err {err:.1e})  C/S={C / S:.6f}  "
              f"C/(c/2)={C / (c / 2):.6f}", flush=True)
    for (b1, b2) in [(0.9, 0.98), (0.9, 0.995)]:
        J, T, C, err = gauss_C(b1, b2)
        table[f"{b1},{b2}"] = {"J": J, "T": T, "C": C, "relerr": err, "sign_const": sign_const(b1),
                               "ratio_sign": C / sign_const(b1)}
        print(f"extra b1={b1} b2={b2} C={C:.9f} C/S={C / sign_const(b1):.6f}")
    RES["table"] = table

    print("\n== normalization checks: beta2 = 0, beta1 = 0 is sign descent: J = sqrt(2/pi), T = -sqrt(2/pi), C = 1/6")
    J, T, C, err = gauss_C(0.0, 0.0)
    print(f"J={J:.12f} (sqrt(2/pi)={math.sqrt(2 / math.pi):.12f})  T={T:.12f}  C={C:.12f} (1/6={1 / 6:.12f})")
    RES["check_b2_0"] = {"J": J, "T": T, "C": C}

    print("\n== mpmath cross-check (30 digits, independent quadrature)")
    mpc = {}
    for (b1, b2) in [(0.0, 0.5), (0.5, 0.5), (0.9, 0.9), (0.0, 0.9), (0.9, 0.99)]:
        t0 = time.time()
        Jm, Tm, Cm = mp_C(b1, b2)
        Cf = table[f"{b1},{b2}"]["C"]
        mpc[f"{b1},{b2}"] = {"C_mp": Cm, "C_np": Cf, "rel_diff": abs(Cm - Cf) / Cm}
        print(f"b1={b1} b2={b2}: mpmath C={Cm:.12f}  numpy C={Cf:.12f}  rel.diff {abs(Cm - Cf) / Cm:.1e} "
              f"({time.time() - t0:.0f} s)", flush=True)
    RES["mpmath"] = mpc

    print("\n== (3) beta2 -> 1: C = (c/2)(1 + c1 (1-beta2) + ...); predicted c1 = -7/2 for every beta1;"
          " bracket 1 + c + 3 s2 - 6 d/c")
    exp3 = {}
    for b1 in [0.0, 0.5, 0.9]:
        rows = []
        for d2 in [2e-2, 1e-2, 5e-3, 2e-3, 1e-3]:
            b2 = 1 - d2
            J, T, C, err = gauss_C(b1, b2)
            c, s2, dc = c1_terms(b1, b2)
            ratio = C / (c / 2)
            br = 1 + c + 3 * s2 - 6 * dc
            rows.append({"d2": d2, "C": C, "ratio": ratio, "c1_est": (ratio - 1) / d2, "bracket": br,
                         "resid_over_d2sq": (ratio - br) / d2 ** 2})
            print(f"b1={b1} 1-b2={d2:.0e}: C={C:.10e} C/(c/2)={ratio:.9f} (ratio-1)/(1-b2)={(ratio - 1) / d2:+.5f} "
                  f"bracket={br:.9f} (ratio-bracket)/(1-b2)^2={(ratio - br) / d2 ** 2:+.4f}", flush=True)
        exp3[str(b1)] = rows
    RES["beta2_to_1"] = exp3

    print("\n== beta2 -> 0 with beta1 > 0: J ~ log(1/beta2), C -> 0")
    small = []
    for b1 in [0.5, 0.9]:
        for b2 in [1e-1, 1e-2, 1e-3, 1e-4, 1e-6, 1e-8]:
            J, T, C, err = gauss_C(b1, b2)
            small.append({"b1": b1, "b2": b2, "J": J, "T": T, "C": C, "J_over_log": J / math.log(1 / b2)})
            print(f"b1={b1} b2={b2:.0e}: J={J:.6f} J/log(1/b2)={J / math.log(1 / b2):.5f} "
                  f"(b1/sqrt(2 pi)={b1 / math.sqrt(2 * math.pi):.5f}) T={T:+.6f} C={C:.6f}", flush=True)
    RES["beta2_to_0"] = small

    print("\n== (5) eps > 0: C(e) with e = eps sqrt(b)/sigma")
    eps_rows = []
    for (b1, b2) in [(0.9, 0.999), (0.9, 0.99), (0.0, 0.9), (0.9, 0.95)]:
        for e in [0.0, 0.01, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0]:
            J, T, C, err = gauss_C(b1, b2, e)
            eps_rows.append({"b1": b1, "b2": b2, "e": e, "J": J, "T": T, "C": C, "relerr": err})
            print(f"b1={b1} b2={b2} e={e:<6}: J={J:.6e} T={T:+.6e} C={C:.6e} eC={e * C:.5f} (rel.err {err:.0e})",
                  flush=True)
    RES["eps"] = eps_rows

    print(f"\n[elapsed {time.time() - t_start:.0f} s]")
    with open(OUT, "w") as f:
        json.dump(RES, f, indent=1)

    print("\n== (2)/(4) exact mean field (H9) for Exp(1)-1 batch means; scout cases and large b")
    exact = []
    scout = [(0.0, 0.9, 1, 0.0677), (0.0, 0.9, 8, 0.0094), (0.0, 0.99, 1, 0.00943), (0.9, 0.99, 1, 0.00900),
             (0.9, 0.99, 8, 0.00111), (0.9, 0.95, 4, 0.00756), (0.0, 0.5, 8, 0.0268)]
    for (b1, b2, b, sc) in scout:
        t0 = time.time()
        C = table[f"{b1},{b2}"]["C"]
        Gz, slope = exact_zero(b1, b2, b, max(sc, 1e-4))
        k2, k3, k4, k5 = 1.0 / b, 2.0 / b ** 2, 6.0 / b ** 3, 24.0 / b ** 4
        f1, f2 = fixedb_formula(b1, b2, k2, k3, k4, k5)
        exact.append({"b1": b1, "b2": b2, "b": b, "zero_exact": Gz, "slope": slope, "scout": sc,
                      "law_1_over_b": C * 2 / b, "fixedb_first": f1, "fixedb_second": f2})
        print(f"b1={b1} b2={b2} b={b}: exact zero={Gz:.7f} (scout {sc})  C*kappa3/(sigma^2 b)={C * 2 / b:.7f}  "
              f"fixed-b 1st={f1:.7f} 2nd={f2:.7f}  [{time.time() - t0:.0f} s]", flush=True)
    RES["exact_scout"] = exact
    with open(OUT, "w") as f:
        json.dump(RES, f, indent=1)

    large = []
    for (b1, b2) in [(0.0, 0.9), (0.9, 0.99), (0.0, 0.5), (0.5, 0.9)]:
        C = table[f"{b1},{b2}"]["C"]
        for b in [16, 64, 256, 1024]:
            t0 = time.time()
            Gz, slope = exact_zero(b1, b2, b, 2 * C / b)
            large.append({"b1": b1, "b2": b2, "b": b, "zero_exact": Gz, "Cb": Gz * b / 2, "C": C})
            print(f"b1={b1} b2={b2} b={b}: exact zero*b*sigma^2/kappa3 = {Gz * b / 2:.7f}  (C = {C:.7f})  "
                  f"[{time.time() - t0:.0f} s]", flush=True)
    RES["exact_large_b"] = large
    with open(OUT, "w") as f:
        json.dump(RES, f, indent=1)

    print("\n== (4) beta2 -> 1 at b = 1 (Exp(1)-1, kappa_n = (n-1)!): exact zero vs first and second order")
    fb = []
    for b1 in [0.0, 0.9]:
        for d2 in [2e-2, 1e-2, 5e-3, 2e-3]:
            b2 = 1 - d2
            f1, f2 = fixedb_formula(b1, b2, 1.0, 2.0, 6.0, 24.0)
            Gz, slope = exact_zero(b1, b2, 1, f2)
            fb.append({"b1": b1, "b2": b2, "zero_exact": Gz, "first": f1, "second": f2,
                       "rel_err_first": (f1 - Gz) / Gz, "rel_err_second": (f2 - Gz) / Gz})
            print(f"b1={b1} 1-b2={d2:.0e}: exact={Gz:.9f} first={f1:.9f} ({(f1 - Gz) / Gz:+.2e}) "
                  f"second={f2:.9f} ({(f2 - Gz) / Gz:+.2e})", flush=True)
    RES["fixed_b"] = fb
    with open(OUT, "w") as f:
        json.dump(RES, f, indent=1)
    print(f"\n[total {time.time() - t_start:.0f} s] wrote {os.path.relpath(OUT, ROOT)}")


if __name__ == "__main__":
    main()
