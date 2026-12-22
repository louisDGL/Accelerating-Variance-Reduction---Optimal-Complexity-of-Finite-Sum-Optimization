"""T2 (Adam study, 2026-12-21): first-order law of the zero G* of Adam's stationary mean field in dimension one.

Prints every number of paper/adam/notes/t2_first_order_law.tex and writes adam/results/t2_constants.json.
Run from the repository root (a few minutes, one core):
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 19 python3 adam/checks/t2_constants.py
Contradiction phase (2026-12-22): the option --review computes only the editor's checks (see review() below) and
merges them into the key "review" of the same result file.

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
    # large-eps constant (e -> infinity): e C(e) -> Linf = (1/(2 sqrt(pi))) int l^(-1/2) P sum_k w_k u_k/(1+2 l u_k)^2 dl
    global LAST_LINF
    LAST_LINF = h * (0.5 * lam ** -0.5 / math.sqrt(math.pi) * P * ST * lam).sum()
    # end checks: the integrand must be negligible at both ends
    endJ = max(abs(fJ[0]), abs(fJ[-1])) / abs(J)
    endT = max(abs(fT[0]), abs(fT[-1])) / abs(T) if T != 0 else 0.0
    return J, T, -T / (6 * J), max(endJ, endT)


LAST_LINF = None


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


def exact_phi(b1, b2, b, G, smin=-60.0, nz=None, target=0.2, shift=0.0):
    """Exact stationary mean field phi(G) = E[(m + shift)/sqrt(v)] (eps = 0) for Exp(1)-1 batch means, via H9
    (shift = 0: Adam; shift = c kappa3/(2 sigma^2): the oracle skewness correction of the note)."""
    if nz is None:
        nz = GammaNoise(b, G)
    t0 = 2e-3 * max(1.0, b)
    d2 = 1 - b2
    Lq = -math.log(b2)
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
        S = (w * A / Cm).sum() + wtail * G + shift
        phi_int[i] = L ** 0.5 / math.sqrt(math.pi) * math.exp(logP) * S  # K(l) * l (ds) = l^{1/2}/sqrt(pi)
    end = abs(phi_int[-1])
    left = 2 * (G + shift) * math.exp(smin / 2) / math.sqrt(math.pi)  # int_{-inf}^{smin} (P -> 1, S -> G + shift)
    return h * phi_int.sum() + left, end


def exact_zero(b1, b2, b, G0, target=0.2, shift=0.0):
    """Zero of the exact mean field by the secant method started at G0 and 1.1 G0 (target = s-step of the grid)."""
    Ga, Gb = G0, 1.1 * G0
    fa = exact_phi(b1, b2, b, Ga, target=target, shift=shift)[0]
    fb = exact_phi(b1, b2, b, Gb, target=target, shift=shift)[0]
    for _ in range(8):
        Gc = Gb - fb * (Gb - Ga) / (fb - fa)
        fc = exact_phi(b1, b2, b, Gc, target=target, shift=shift)[0]
        Ga, fa, Gb, fb = Gb, fb, Gc, fc
        if abs(Gb - Ga) < 1e-11 * abs(Gb):
            break
    return Gb, (fb - fa) / (Gb - Ga)


# ----------------------------------------------------------------------------------------------------------------
# Exact mean field (H9) for a noise law with finitely many atoms (lattice laws, Poisson rare events)
# ----------------------------------------------------------------------------------------------------------------

def exact_phi_atoms(b1, b2, yv, pv, smin=-60.0, h_target=0.1, cut=60.0):
    """phi = E[m/sqrt(v)] (eps = 0) when every gradient y_k takes the values yv with probabilities pv (i.i.d. lags).
    The s = log(lambda) grid and the lag grid share a common step, so that every t = lambda u_k is a node of one
    table of log Cm(t) and A(t)/Cm(t) (no interpolation). Requires min |yv| > 0 (then v >= min yv^2)."""
    yv = np.asarray(yv, float)
    pv = np.asarray(pv, float)
    y2 = yv * yv
    ymin2 = y2[pv > 0].min()
    if ymin2 <= 0:
        raise ValueError("an atom at y = 0: v can vanish")
    Ey, Ey2 = float((pv * yv).sum()), float((pv * y2).sum())
    d2 = 1 - b2
    Lq = -math.log(b2)
    if Lq <= h_target:
        n_s = max(1, int(round(h_target / Lq)))
        eta = Lq
        n_l = 1
    else:
        n_l = max(1, int(round(Lq / h_target)))
        eta = Lq / n_l
        n_s = 1
    h = n_s * eta
    smax = math.log(cut / ymin2) + 2.0
    ns = int(math.ceil((smax - smin) / h)) + 1
    s = smin + h * np.arange(ns)
    lam = np.exp(s)
    # lags: keep k while lam_max u_k max(y^2) > 1e-15; the rest enters through its mean (linear term)
    Kmax = int(math.ceil(math.log(1e-15 / (lam[-1] * d2 * y2.max())) / math.log(b2))) + 1
    Kmax = max(Kmax, 1)
    Kw = min(Kmax, int(math.ceil(math.log(1e-18) / math.log(b1))) + 1) if b1 > 0 else 1
    utail = b2 ** Kmax
    wtail = b1 ** Kw
    w = (1 - b1) * b1 ** np.arange(Kw)
    # table over idx = i n_s - k n_l (log t = s_0 + log d2 + idx eta)
    idx_min = -(Kmax - 1) * n_l
    idx_max = (ns - 1) * n_s
    logt = smin + math.log(d2) + eta * np.arange(idx_min, idx_max + 1)
    t = np.exp(logt)
    logCm = np.empty_like(t)
    R = np.empty_like(t)
    for i0 in range(0, len(t), 4096):
        tt = t[i0:i0 + 4096, None]
        ex = -tt * (y2[None, :] - ymin2)
        E = pv[None, :] * np.exp(ex)
        sE = E.sum(axis=1)
        logCm[i0:i0 + 4096] = np.log(sE) - tt[:, 0] * ymin2
        R[i0:i0 + 4096] = (E * yv[None, :]).sum(axis=1) / sE
    cs = np.concatenate([[0.0], np.cumsum(logCm)])
    integ = np.empty(ns)
    for i in range(ns):
        top = i * n_s - idx_min                  # table position of k = 0
        if n_l == 1:
            lp = cs[top + 1] - cs[top + 1 - Kmax]
            Rw = R[top - np.arange(Kw)]
        else:
            ks = top - n_l * np.arange(Kmax)
            lp = logCm[ks].sum()
            Rw = R[top - n_l * np.arange(Kw)]
        logP = lp - lam[i] * utail * Ey2
        S = (w * Rw).sum() + wtail * Ey
        integ[i] = lam[i] ** 0.5 / math.sqrt(math.pi) * math.exp(logP) * S
    left = 2 * Ey * math.exp(smin / 2) / math.sqrt(math.pi)
    return h * integ.sum() + left, abs(integ[-1]) + abs(integ[0])


def poisson_atoms(lam_p, a, tail=1e-30):
    """y = a - K, K ~ Poisson(lam_p): the Poisson limit (b -> infinity, b pi = lam_p fixed) of b (p - K/b)."""
    from scipy import stats
    N = int(lam_p + 14 * math.sqrt(lam_p) + 40)       # P(K > N) < 1e-30 for every lam_p used here
    k = np.arange(N + 1)
    p = stats.poisson.pmf(k, lam_p)
    keep = p > tail
    return (a - k)[keep], p[keep] / p[keep].sum()


def binom_atoms(lam_p, a, b, tail=1e-30):
    """y = a - K, K ~ Bin(b, lam_p / b): b times the gradient p - K/b of the rare-class model at finite batch b."""
    from scipy import stats
    k = np.arange(b + 1)
    p = stats.binom.pmf(k, b, lam_p / b)
    keep = p > tail
    return (a - k)[keep], p[keep] / p[keep].sum()


def rare_zero(b1, b2, lam_p, h_target=0.1, b=None):
    """Zero a* in (0, lam_p] of the exact mean field for y = a - K, K ~ Poisson(lam_p) (or Bin(b, lam_p/b) if b is
    given); returns a*/lam_p = p_eq/pi."""
    if b is None:
        f = lambda a: exact_phi_atoms(b1, b2, *poisson_atoms(lam_p, a), h_target=h_target)[0]
    else:
        f = lambda a: exact_phi_atoms(b1, b2, *binom_atoms(lam_p, a, b), h_target=h_target)[0]
    hi = lam_p * (1 - 1e-9)          # never an integer: no atom at y = 0
    fhi = f(hi)
    if fhi <= 0:
        return None
    lo = hi
    flo = fhi
    while flo > 0:
        lo /= 4.0
        flo = f(lo)
        if lo < 1e-14 * lam_p:
            return 0.0
    # avoid integer a (atom at y = 0) by construction: a < lam_p < 1 or brentq never lands exactly on an integer
    z = optimize.brentq(f, lo, hi, xtol=1e-13 * lam_p, rtol=1e-11)
    return z / lam_p


def fixedb_formula(b1, b2, k2, k3, k4, k5):
    """beta2 -> 1 at fixed batch (any noise law): first and second order of G*."""
    c, s2, dc = c1_terms(b1, b2)
    first = c * k3 / (2 * k2)
    second = first * (1 + c + 3 * s2 - 6 * dc + 1.5 * s2 * k4 / k2 ** 2 - 0.75 * dc * k5 / (k2 * k3))
    return first, second



SCOUT = [(0.0, 0.9, 1, 0.0677), (0.0, 0.9, 8, 0.0094), (0.0, 0.99, 1, 0.00943), (0.9, 0.99, 1, 0.00900),
         (0.9, 0.99, 8, 0.00111), (0.9, 0.95, 4, 0.00756), (0.0, 0.5, 8, 0.0268)]
RARE_SET = [(0.9, 0.999), (0.9, 0.99), (0.9, 0.95), (0.0, 0.9), (0.95, 0.95)]
RARE_X = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 30.0, 100.0, 1000.0]   # lambda/(1-beta2)


def task(spec):
    """One exact-mean-field computation (run in a worker)."""
    kind = spec[0]
    t0 = time.time()
    if kind == "scout":
        _, b1, b2, b, sc, C = spec
        Gz, slope = exact_zero(b1, b2, b, max(sc, 1e-4))
        k2, k3, k4, k5 = 1.0 / b, 2.0 / b ** 2, 6.0 / b ** 3, 24.0 / b ** 4
        f1, f2 = fixedb_formula(b1, b2, k2, k3, k4, k5)
        return {"b1": b1, "b2": b2, "b": b, "zero_exact": Gz, "slope": slope, "scout": sc, "law_1_over_b": C * 2 / b,
                "fixedb_first": f1, "fixedb_second": f2, "sec": time.time() - t0}
    if kind == "large":
        _, b1, b2, b, C = spec
        Gz, slope = exact_zero(b1, b2, b, 2 * C / b)
        return {"b1": b1, "b2": b2, "b": b, "zero_exact": Gz, "Cb": Gz * b / 2, "C": C, "sec": time.time() - t0}
    if kind == "fixedb":
        _, b1, d2 = spec
        b2 = 1 - d2
        f1, f2 = fixedb_formula(b1, b2, 1.0, 2.0, 6.0, 24.0)
        Gz, slope = exact_zero(b1, b2, 1, f2)
        return {"b1": b1, "b2": b2, "zero_exact": Gz, "first": f1, "second": f2, "rel_err_first": (f1 - Gz) / Gz,
                "rel_err_second": (f2 - Gz) / Gz, "sec": time.time() - t0}
    if kind == "rare":
        _, b1, b2, x, C = spec
        lam_p = x * (1 - b2)
        r = rare_zero(b1, b2, lam_p)
        r2 = rare_zero(b1, b2, lam_p, h_target=0.05) if x in (0.3, 3.0) else None
        c, s2, dc = c1_terms(b1, b2)
        # beta2 -> 1 law at fixed noise law (Poisson: kappa_n = lam_p for every n, signs of y = a - K)
        B = 1 + c + 3 * s2 - 6 * dc + 1.5 * s2 / lam_p - 0.75 * dc / lam_p
        return {"b1": b1, "b2": b2, "x": x, "lam": lam_p, "ratio_exact": r, "ratio_exact_h05": r2,
                "first_order": 1 - C / lam_p, "C": C, "h3_second": 1 - c / 2 * B / lam_p,
                "deficit_ratio": (1 - r) / (C / lam_p) if r is not None else None, "sec": time.time() - t0}
    if kind == "corrected":
        # oracle skewness correction: zero of E[(m + B)/sqrt(v)], B = c kappa3/(2 sigma^2), Exp(1)-1 noise, b = 1
        _, b1, b2 = spec
        B = cfirst(b1, b2) * 2.0 / 2.0
        z0 = exact_zero(b1, b2, 1, B)[0]
        z1 = exact_zero(b1, b2, 1, -0.05 * B, shift=B)[0]
        return {"b1": b1, "b2": b2, "B": B, "zero_adam": z0, "zero_corrected": z1, "ratio": z1 / z0,
                "sec": time.time() - t0}
    if kind == "rarescan":
        # thresholds of accuracy of the first-order law 1 - C/lambda (Poisson limit): x = lambda/(1-beta2)
        _, b1, b2, C = spec
        d2 = 1 - b2
        xs = list(np.exp(np.linspace(math.log(0.3), math.log(10.0), 30)))

        def errs(x):
            lam_p = x * d2
            r = rare_zero(b1, b2, lam_p)
            law = 1 - C / lam_p
            return r, abs(law - r) / r, abs(C / lam_p - (1 - r)) / (1 - r)

        vals = [errs(x) for x in xs]
        out = {"b1": b1, "b2": b2, "C": C, "x": xs, "ratio": [v[0] for v in vals], "err_peq": [v[1] for v in vals],
               "err_deficit": [v[2] for v in vals]}
        for key, idx in (("x10_peq", 1), ("x10_deficit", 2)):
            bad = [i for i, v in enumerate(vals) if v[idx] > 0.1]
            if not bad:
                out[key] = None
                continue
            i = bad[-1]
            if i == len(xs) - 1:
                out[key] = float("inf")
                continue
            lo, hi = xs[i], xs[i + 1]
            for _ in range(14):
                mid = math.sqrt(lo * hi)
                if errs(mid)[idx] > 0.1:
                    lo = mid
                else:
                    hi = mid
            out[key] = hi
        out["sec"] = time.time() - t0
        return out
    if kind == "binom":
        _, b1, b2, b, x, C = spec
        lam_p = x * (1 - b2)
        rb = rare_zero(b1, b2, lam_p, b=b)
        rp = rare_zero(b1, b2, lam_p)
        pi = lam_p / b
        return {"b1": b1, "b2": b2, "b": b, "x": x, "lam": lam_p, "ratio_binom": rb, "ratio_poisson": rp,
                "law_binom": 1 - C * (1 - 2 * pi) / lam_p, "law": 1 - C / lam_p, "sec": time.time() - t0}
    raise ValueError(kind)


def main():
    t_start = time.time()
    b1s = [0.0, 0.5, 0.9, 0.95]
    b2s = [0.0, 0.1, 0.5, 0.9, 0.95, 0.99, 0.999]
    print("== (2) Gaussian constants J, T, C(beta1, beta2) [eps = 0, b -> infinity]")
    table = {}

    def row(b1, b2, tag=""):
        J, T, C, err = gauss_C(b1, b2)
        Linf = LAST_LINF
        S = sign_const(b1)
        c = cfirst(b1, b2)
        c_, s2, dc = c1_terms(b1, b2)
        br = 1 + c + 3 * s2 - 6 * dc
        table[f"{b1},{b2}"] = {"J": J, "T": T, "C": C, "relerr": err, "sign_const": S, "ratio_sign": C / S,
                               "c_over_2": c / 2, "ratio_c2": C / (c / 2), "bracket": br, "Linf": Linf}
        print(f"{tag}b1={b1:<5} b2={b2:<6} J={J:.9f} T={T:+.9f} C={C:.9f} (rel.err {err:.1e})  C/S(b1)={C / S:.6f}  "
              f"C/(c/2)={C / (c / 2):.6f} bracket={br:.6f}", flush=True)

    for b1 in b1s:
        for b2 in b2s:
            if b2 == 0.0 and b1 > 0:
                table[f"{b1},{b2}"] = {"J": float("inf"), "T": None, "C": 0.0, "note": "phi undefined (E|m/sqrt v| = inf)"}
                print(f"b1={b1:<5} b2={b2:<6} J=inf: E[|y_1|/|y_0|] = inf, the mean field is not defined")
                continue
            row(b1, b2)
    for b in [0.5, 0.9, 0.95, 0.99, 0.999]:
        row(b, b, "diag ")
    for (b1, b2) in [(0.9, 0.98), (0.9, 0.995)]:
        row(b1, b2, "extra ")
    RES["table"] = table

    print("\n== normalization check: beta1 = beta2 = 0 is sign descent: J = sqrt(2/pi), T = -sqrt(2/pi), C = 1/6")
    J, T, C, err = gauss_C(0.0, 0.0)
    print(f"J={J:.12f} (sqrt(2/pi)={math.sqrt(2 / math.pi):.12f})  T={T:.12f}  C={C:.12f} (1/6={1 / 6:.12f})")
    RES["check_b2_0"] = {"J": J, "T": T, "C": C}

    print("\n== mpmath cross-check (20 digits, independent quadrature)")
    mpc = {}
    for (b1, b2) in [(0.0, 0.5), (0.5, 0.5), (0.0, 0.9)]:
        t0 = time.time()
        Jm, Tm, Cm = mp_C(b1, b2, dps=20)
        Cf = table[f"{b1},{b2}"]["C"]
        mpc[f"{b1},{b2}"] = {"C_mp": Cm, "C_np": Cf, "rel_diff": abs(Cm - Cf) / Cm}
        print(f"b1={b1} b2={b2}: mpmath C={Cm:.14f}  numpy C={Cf:.14f}  rel.diff {abs(Cm - Cf) / Cm:.1e} "
              f"({time.time() - t0:.0f} s)", flush=True)
    RES["mpmath"] = mpc

    print("\n== (3) beta2 -> 1: C = (c/2)(1 + c1 (1-beta2) + ...); c1 = -7/2 for fixed beta1, -2 on the diagonal;"
          " bracket 1 + c + 3 s2 - 6 d/c")
    exp3 = {}
    for b1 in [0.0, 0.5, 0.9, "diag"]:
        rows = []
        for d2 in [2e-2, 1e-2, 5e-3, 2e-3, 1e-3, 5e-4]:
            b2 = 1 - d2
            bb1 = b2 if b1 == "diag" else b1
            J, T, C, err = gauss_C(bb1, b2)
            c, s2, dc = c1_terms(bb1, b2)
            ratio = C / (c / 2)
            br = 1 + c + 3 * s2 - 6 * dc
            Dsum = (1 - bb1) * d2 ** 2 / (1 - bb1 * b2 ** 2)
            Jexp = 1 - c + 0.75 * s2
            Texp = -3 * c + 18 * Dsum - 11.25 * c * s2
            rows.append({"d2": d2, "C": C, "ratio": ratio, "c1_est": (ratio - 1) / d2, "bracket": br,
                         "resid_over_d2sq": (ratio - br) / d2 ** 2, "J": J, "T": T, "J_exp": Jexp, "T_exp": Texp,
                         "J_resid_over_d2sq": (J - Jexp) / d2 ** 2, "T_relresid_over_d2sq": (T - Texp) / T / d2 ** 2})
            print(f"      J={J:.10f} 1-c+3s2/4={Jexp:.10f} ((J-exp)/d^2={(J - Jexp) / d2 ** 2:+.3f})  T={T:.10e} "
                  f"-3c+18D-45cs2/4={Texp:.10e} ((T-exp)/(T d^2)={(T - Texp) / T / d2 ** 2:+.3f})")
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
                  f"T={T:+.6f} C={C:.6f}", flush=True)
    for b1 in [0.5, 0.9]:
        r6 = [r for r in small if r["b1"] == b1 and r["b2"] == 1e-6][0]
        r8 = [r for r in small if r["b1"] == b1 and r["b2"] == 1e-8][0]
        slope = (r8["J"] - r6["J"]) / (math.log(1e8) - math.log(1e6))
        print(f"b1={b1}: dJ/dlog(1/b2) between 1e-6 and 1e-8 = {slope:.5f} (predicted b1/sqrt(2 pi) = "
              f"{b1 / math.sqrt(2 * math.pi):.5f}); T(1e-8) = {r8['T']:.6f} (limit -sqrt(2/pi)(1-b1^2) = "
              f"{-math.sqrt(2 / math.pi) * (1 - b1 ** 2):.6f}); C(1e-8) = {r8['C']:.6f} vs (1-b1^2)/(3 b1 log(1/b2)) = "
              f"{(1 - b1 ** 2) / (3 * b1 * math.log(1e8)):.6f}")
    RES["beta2_to_0"] = small

    print("\n== (5) eps > 0: C(e) with e = eps sqrt(b)/sigma; e C(e) -> Linf as e -> inf; beta2 -> 1: C(e) ~ C(0)/(1+e)")
    eps_rows = []
    for (b1, b2) in [(0.9, 0.999), (0.9, 0.99), (0.0, 0.9), (0.9, 0.95), (0.0, 0.0)]:
        C0 = gauss_C(b1, b2)[2]
        Linf = LAST_LINF
        for e in [0.0, 0.01, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0, 1000.0]:
            J, T, C, err = gauss_C(b1, b2, e)
            eps_rows.append({"b1": b1, "b2": b2, "e": e, "J": J, "T": T, "C": C, "relerr": err, "C_over_C0": C / C0,
                             "inv_1pe": 1 / (1 + e), "Linf": Linf})
            print(f"b1={b1} b2={b2} e={e:<7}: C={C:.6e} C/C(0)={C / C0:.5f} 1/(1+e)={1 / (1 + e):.5f} "
                  f"eC={e * C:.6f} (Linf={Linf:.6f}) (rel.err {err:.0e})", flush=True)
    for (b1, b2) in [(0.9, 0.999), (0.9, 0.99), (0.0, 0.9), (0.9, 0.95), (0.0, 0.0)]:
        rs = [r for r in eps_rows if r["b1"] == b1 and r["b2"] == b2]
        q = [(1 + r["e"]) * r["C_over_C0"] for r in rs]
        print(f"b1={b1} b2={b2}: (1+e) C(e)/C(0) in [{min(q):.5f}, {max(q):.5f}] over the e grid; "
              f"Linf/C(0) = {rs[0]['Linf'] / rs[0]['C']:.5f}")
    RES["eps"] = eps_rows
    print("\n== (4) beta2 -> 1 for a two-point (lattice) law: xi = 1{U < q} - q, q = 0.2 (sign descent: G* = 0.2)")
    q = 0.2
    xs, ps = [1 - q, -q], [q, 1 - q]
    k2, k3 = q * (1 - q), q * (1 - q) * (1 - 2 * q)
    k4, k5 = k2 * (1 - 6 * q * (1 - q)), k3 * (1 - 12 * q * (1 - q))
    lat = []
    for b1 in [0.0, 0.9]:
        for d2 in [2e-2, 1e-2, 5e-3, 2e-3]:
            b2 = 1 - d2
            f1, f2 = fixedb_formula(b1, b2, k2, k3, k4, k5)
            zs = []
            for ht in (0.1, 0.05):
                fz = lambda G: exact_phi_atoms(b1, b2, [G + xs[0], G + xs[1]], ps, h_target=ht)[0]
                zs.append(optimize.brentq(fz, 0.2 * f1, 2 * f1, xtol=1e-15, rtol=1e-12))
            z = zs[1]
            lat.append({"b1": b1, "b2": b2, "zero_exact": z, "zero_exact_h": zs[0], "first": f1, "second": f2,
                        "rel_err_first": (f1 - z) / z, "rel_err_second": (f2 - z) / z})
            print(f"b1={b1} 1-b2={d2:.0e}: exact zero={z:.9f} (step x2: {zs[0]:.9f}) first={f1:.9f} "
                  f"({(f1 - z) / z:+.2e}) second={f2:.9f} ({(f2 - z) / z:+.2e})", flush=True)
    RES["lattice_two_point"] = lat
    print(f"\n[elapsed {time.time() - t_start:.0f} s]")
    with open(OUT, "w") as f:
        json.dump(RES, f, indent=1)

    # ---------------- exact mean field: Gamma (Exp(1)-1 batch means) and Poisson rare events ----------------
    tasks = []
    for (b1, b2, b, sc) in SCOUT:
        tasks.append(("scout", b1, b2, b, sc, table[f"{b1},{b2}"]["C"]))
    for (b1, b2) in [(0.0, 0.9), (0.9, 0.99), (0.0, 0.5), (0.5, 0.9)]:
        for b in [16, 64, 256, 1024]:
            tasks.append(("large", b1, b2, b, table[f"{b1},{b2}"]["C"]))
    for b1 in [0.0, 0.9]:
        for d2 in [2e-2, 1e-2, 5e-3, 2e-3]:
            tasks.append(("fixedb", b1, d2))
    for (b1, b2) in RARE_SET:
        C = table[f"{b1},{b2}"]["C"] if f"{b1},{b2}" in table else gauss_C(b1, b2)[2]
        for x in RARE_X:
            tasks.append(("rare", b1, b2, x, C))
    for (b1, b2) in RARE_SET:
        C = table[f"{b1},{b2}"]["C"] if f"{b1},{b2}" in table else gauss_C(b1, b2)[2]
        tasks.append(("rarescan", b1, b2, C))
    for (b1, b2) in [(0.9, 0.99), (0.0, 0.99), (0.9, 0.999)]:
        tasks.append(("corrected", b1, b2))
    for (b1, b2) in [(0.9, 0.99), (0.9, 0.95)]:
        for b in [16, 64, 256]:
            for x in [0.5, 1.0, 3.0]:
                tasks.append(("binom", b1, b2, b, x, table[f"{b1},{b2}"]["C"]))
    if "--no-exact" in sys.argv:
        return
    if "--rare-only" in sys.argv:
        tasks = [t for t in tasks if t[0] == "rare"]
    nw = len(os.sched_getaffinity(0))
    nw = max(1, min(nw, 2 if nw <= 6 else nw))
    print(f"\n== exact mean field (H9): {len(tasks)} tasks on {nw} workers", flush=True)
    if nw > 1:
        import multiprocessing as mpr
        with mpr.Pool(nw) as pool:
            out = pool.map(task, tasks, chunksize=1)
    else:
        out = [task(t) for t in tasks]
    groups = {"scout": [], "large": [], "fixedb": [], "rare": [], "rarescan": [], "binom": [], "corrected": []}
    for spec, r in zip(tasks, out):
        groups[spec[0]].append(r)
    print("\n== (2) exact zeros for Exp(1)-1 batch means, scout cases (scout = Monte Carlo of the brief)")
    for r in groups["scout"]:
        print(f"b1={r['b1']} b2={r['b2']} b={r['b']}: exact zero={r['zero_exact']:.7f} (scout {r['scout']})  "
              f"C kappa3/(sigma^2 b)={r['law_1_over_b']:.7f}  fixed-b 1st={r['fixedb_first']:.7f} "
              f"2nd={r['fixedb_second']:.7f}  [{r['sec']:.0f} s]")
    print("\n== (2) exact zero * b sigma^2/kappa3 -> C as b -> infinity")
    for r in groups["large"]:
        print(f"b1={r['b1']} b2={r['b2']} b={r['b']}: zero*b/2 = {r['Cb']:.7f}  (C = {r['C']:.7f})  "
              f"rel {(r['Cb'] - r['C']) / r['C']:+.2e} [{r['sec']:.0f} s]")
    print("\n== (4) beta2 -> 1 at b = 1 (Exp(1)-1, kappa_n = (n-1)!): exact zero vs first and second order")
    for r in groups["fixedb"]:
        print(f"b1={r['b1']} 1-b2={1 - r['b2']:.0e}: exact={r['zero_exact']:.9f} first={r['first']:.9f} "
              f"({r['rel_err_first']:+.2e}) second={r['second']:.9f} ({r['rel_err_second']:+.2e}) [{r['sec']:.0f} s]")
    print("\n== (6) rare events (Poisson limit, lambda = b pi): p_eq/pi exact vs first-order law 1 - C/lambda")
    for r in groups["rare"]:
        de = r["deficit_ratio"]
        print(f"b1={r['b1']} b2={r['b2']} lambda/(1-b2)={r['x']:<7} lambda={r['lam']:.3e}: p_eq/pi exact="
              f"{r['ratio_exact']:.6f}" + (f" (h/2: {r['ratio_exact_h05']:.6f})" if r['ratio_exact_h05'] else "") +
              f"  1-C/lambda={r['first_order']:+.6f}  H3 2nd={r['h3_second']:+.6f}  "
              f"deficit exact/law={de if de is None else round(de, 4)} [{r['sec']:.0f} s]")
    print("\n== (6) collapse regime: exact p_eq/pi against the crude closed form of lead H11, "
          "(sqrt(1-b2)/lambda) (lambda S)^theta, theta = log(1/b2)/(2 lambda), S = sum_j w_j/sqrt(u_j)")
    h11 = []
    for r in groups["rare"]:
        if r["x"] in (0.1, 0.2, 0.3) and r["ratio_exact"]:
            b1, b2, lam_p = r["b1"], r["b2"], r["lam"]
            Ssum = (1 - b1) / (math.sqrt(1 - b2) * (1 - b1 / math.sqrt(b2)))
            th = math.log(1 / b2) / (2 * lam_p)
            val = math.sqrt(1 - b2) / lam_p * (lam_p * Ssum) ** th
            h11.append({"b1": b1, "b2": b2, "x": r["x"], "theta": th, "exact": r["ratio_exact"], "h11": val,
                        "h11_over_exact": val / r["ratio_exact"]})
            print(f"b1={b1} b2={b2} x={r['x']}: theta={th:.2f} exact={r['ratio_exact']:.3e} H11={val:.3e} "
                  f"H11/exact={val / r['ratio_exact']:.2f}")
    RES["rare_h11"] = h11
    print("\n== (6) accuracy thresholds of 1 - C/lambda, x = lambda/(1-beta2) (fine log grid 0.3..10 + bisection):"
          " smallest x beyond which the relative error is <= 10%")
    for r in groups["rarescan"]:
        print(f"b1={r['b1']} b2={r['b2']}: in p_eq/pi: x >= {r['x10_peq']:.4f} (b pi >= {r['x10_peq'] * (1 - r['b2']):.3e});"
              f" in the deficit 1 - p_eq/pi: x >= {r['x10_deficit']:.4f}; max error on the grid beyond: "
              f"{max(e for x, e in zip(r['x'], r['err_peq']) if x >= r['x10_peq']):.3f} / "
              f"{max(e for x, e in zip(r['x'], r['err_deficit']) if x >= r['x10_deficit']):.3f} [{r['sec']:.0f} s]")
    print("\n== (6) finite batch: K ~ Bin(b, lambda/b) against the Poisson limit")
    for r in groups["binom"]:
        print(f"b1={r['b1']} b2={r['b2']} b={r['b']} x={r['x']}: p_eq/pi binomial={r['ratio_binom']:.6f} "
              f"Poisson={r['ratio_poisson']:.6f}  law 1-C(1-2pi)/lambda={r['law_binom']:+.6f}  1-C/lambda={r['law']:+.6f}")
    print("\n== (6) oracle skewness correction m -> m + c kappa3/(2 sigma^2), Exp(1)-1 noise, b = 1")
    for r in groups["corrected"]:
        print(f"b1={r['b1']} b2={r['b2']}: zero of Adam's field {r['zero_adam']:.6e}, of the corrected field "
              f"{r['zero_corrected']:.6e} (ratio {r['ratio']:+.4f}) [{r['sec']:.0f} s]")
    RES.update({"rare_thresholds": groups["rarescan"], "rare_binomial": groups["binom"],
                "oracle_correction": groups["corrected"]})
    RES.update({"exact_scout": groups["scout"], "exact_large_b": groups["large"], "fixed_b": groups["fixedb"],
                "rare": groups["rare"]})
    with open(OUT, "w") as f:
        json.dump(RES, f, indent=1)
    print(f"\n[total {time.time() - t_start:.0f} s] wrote {os.path.relpath(OUT, ROOT)}")


def review():
    """Contradiction phase (2026-12-22, editor): checks asked by the referees, merged into the key "review" of the
    result file without recomputing the rest (one core, about two minutes):
        OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 19 python3 adam/checks/t2_constants.py --review
    (i) rare events outside beta1 = 0.9: exact p_eq/pi (Poisson limit) against 1 - C/lambda at x = lambda/(1-beta2);
    (ii) oracle correction at a short memory, (beta1, beta2) = (0, 0.9), Exp(1)-1 noise, b = 1."""
    t_start = time.time()
    with open(OUT) as f:
        res = json.load(f)
    out = {"rare": [], "oracle": []}
    print("== review (i): rare events, exact p_eq/pi against 1 - C/lambda")
    for (b1, b2, x) in [(0.99, 0.99, 0.69), (0.99, 0.99, 1.12), (0.99, 0.99, 1.25), (0.0, 0.99, 0.69),
                        (0.0, 0.99, 0.8), (0.9, 0.9, 1.0), (0.9, 0.9, 1.12)]:
        C = gauss_C(b1, b2)[2]
        lam_p = x * (1 - b2)
        r = rare_zero(b1, b2, lam_p)
        law = 1 - C / lam_p
        out["rare"].append({"b1": b1, "b2": b2, "x": x, "lam": lam_p, "C": C, "ratio_exact": r, "first_order": law,
                            "rel_err": law / r - 1})
        print(f"b1={b1} b2={b2} x={x}: p_eq/pi exact={r:.6f} law={law:.6f} rel. error of the law={law / r - 1:+.4f}",
              flush=True)
    print("== review (ii): oracle correction at (0, 0.9)")
    r = task(("corrected", 0.0, 0.9))
    out["oracle"].append(r)
    print(f"b1=0.0 b2=0.9: zero of Adam's field {r['zero_adam']:.6e}, of the corrected field "
          f"{r['zero_corrected']:.6e} (ratio {r['ratio']:+.4f})")
    res["review"] = out
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    print(f"[review {time.time() - t_start:.0f} s] merged key 'review' into {os.path.relpath(OUT, ROOT)}")


if __name__ == "__main__":
    if "--review" in sys.argv:
        review()
    else:
        main()
