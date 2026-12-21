"""Stationary mean field of Adam in dimension one: exact evaluator (eps = 0), simulation evaluator, zeros.

Study Adam, agent N1 (2026-12-21).  Notation of paper/adam/process/BRIEF.md: at a frozen gradient G the stochastic
gradients are g_k = G + xi_k (i.i.d. over steps; k = number of steps ago), w_k = (1-b1) b1^k, u_k = (1-b2) b2^k,
m = sum_k w_k g_k, v = sum_k u_k g_k^2 (stationary filters, no bias correction), and
    phi(G) = E[ m / (sqrt(v) + eps) ].

EXACT EVALUATOR (eps = 0, lead H9).  With 1/sqrt(v) = pi^(-1/2) int_0^inf lam^(-1/2) exp(-lam v) dlam and the
independence of the lags,
    phi(G) = pi^(-1/2) int_0^inf lam^(-1/2) T(lam) exp(P(lam)) dlam,
    P(lam) = sum_k log C(lam u_k),  T(lam) = sum_j w_j R(lam u_j),
    C(s) = E exp(-s g^2),  R(s) = E[g exp(-s g^2)] / C(s)    (g = G + xi).
Fubini holds when b1^2 < b2 (then |g_j|/sqrt(v) <= u_j^(-1/2) and sum_j w_j u_j^(-1/2) < inf).
Numerics: t = log(lam) on a uniform grid of step h = log(1/b2)/m (m integer), so that lam u_k falls on the same grid
for every lag; P and T are then a cumulative sum and a first-order recursive filter along each residue class mod m
(no interpolation, no truncation of the product: lags below the bottom of the grid enter through their exact
first/second-order expansion at s*mu2 ~ e^-60).  The t-integral is a trapezoid rule, spectrally accurate for this
analytic integrand (error ~ exp(-2 pi d / h), d ~ pi/2); the top of the grid is extended until the integrand is
below 1e-17 of its maximum.  C and R are exact sums for finite laws, closed forms for Gaussian mixtures, and
Gauss-Legendre panel rules (refined to the narrowest exp(-s g^2) needed) for laws with a density.

GAUSSIAN FUNCTIONAL (first order in the skewness, H2).  For a per-sample law with variance sigma^2 and third cumulant
kappa_3, batch b, a first-order Edgeworth expansion of every lag gives G* = C(b1, b2) kappa_3 / (sigma^2 b) + o(1/b)
with  C = int lam^(1/2) [sum_j w_j u_j / (1+2 lam u_j)^2] Pi(lam) dlam / int lam^(-1/2) [sum_j w_j/(1+2 lam u_j)] Pi(lam) dlam,
Pi(lam) = prod_k (1+2 lam u_k)^(-1/2)  (see C_gauss).  Status: derived (remainder not controlled); checked
numerically against the exact evaluator as b grows.

Run from the repository root; nothing here writes files.
"""
import math

import numpy as np
from scipy.optimize import brentq
from scipy.signal import lfilter
from scipy.special import gammaln
from scipy.stats import binom

SQPI = math.sqrt(math.pi)


def _eps_damp(x):
    """D(x) = 1 - sqrt(pi) x erfcx(x), x = eps sqrt(lam) >= 0.  Since 1/(sqrt(v)+eps) = int_0^inf k(lam) e^{-lam v} dlam
    with k(lam) = pi^(-1/2) lam^(-1/2) - eps erfcx(eps lam^(1/2)) = pi^(-1/2) lam^(-1/2) D(eps lam^(1/2)) (a standard
    Laplace pair; k > 0), the eps > 0 field is the eps = 0 integrand multiplied by D.  Asymptotic series for x > 25."""
    from scipy.special import erfcx
    x = np.asarray(x, float)
    out = np.empty(x.shape)
    big = x > 25.0
    xs = x[~big]
    out[~big] = 1.0 - SQPI * xs * erfcx(xs)
    z = 1.0 / (2.0 * x[big] ** 2)
    out[big] = z * (1.0 - 3.0 * z * (1.0 - 5.0 * z * (1.0 - 7.0 * z * (1.0 - 9.0 * z))))
    return out


# ----------------------------------------------------------------------------------------------- noise laws
class WeightedLaw:
    """Law of the noise xi: atoms x_i with weights p_i.

    Exact for finite-support laws; for a law with a density, (x_i, p_i) is a quadrature rule and `builder(smax)`
    returns a rule fine enough to resolve exp(-s g^2) up to s = smax.
    """

    def __init__(self, x, p, name="", builder=None, exact=True):
        x = np.asarray(x, float)
        p = np.asarray(p, float)
        keep = p > 0
        self.x, self.p = x[keep], p[keep] / p[keep].sum()
        self.logp = np.log(self.p)
        self.name, self.builder, self.exact = name, builder, exact
        self._cache = {}

    def moment(self, G, r):
        return float(np.dot(self.p, (G + self.x) ** r))

    def central(self, r):
        mu = float(np.dot(self.p, self.x))
        return float(np.dot(self.p, (self.x - mu) ** r))

    def refine(self, smax):
        if self.builder is None:
            return self
        key = int(math.ceil(math.log2(max(smax, 1e-300)) * 2)) if smax > 0 else -999
        if key not in self._cache:
            self._cache[key] = self.builder(2.0 ** (key / 2.0))
        return self._cache[key]

    def logC_R(self, G, s, chunk=256):
        """log E exp(-s g^2) and E[g exp(-s g^2)] / E exp(-s g^2) for an array s >= 0."""
        s = np.asarray(s, float)
        x = G + self.x
        x2 = x * x
        L = np.empty(s.shape)
        R = np.empty(s.shape)
        for i in range(0, len(s), chunk):
            E = self.logp[None, :] - s[i:i + chunk, None] * x2[None, :]
            M = E.max(axis=1)
            W = np.exp(E - M[:, None])
            S0 = W.sum(axis=1)
            L[i:i + chunk] = M + np.log(S0)
            R[i:i + chunk] = (W @ x) / S0
        return L, R

    def sampler(self):
        cdf = np.cumsum(self.p)
        x = self.x

        def draw(rng, n):
            return x[np.minimum(np.searchsorted(cdf, rng.random(n)), len(x) - 1)]
        return draw


class GaussMixLaw:
    """xi ~ sum_i q_i N(mu_i, tau_i^2): closed forms for C and R."""

    def __init__(self, q, mu, tau, name=""):
        q = np.asarray(q, float)
        keep = q > 0
        self.q = q[keep] / q[keep].sum()
        self.mu = np.broadcast_to(np.asarray(mu, float), q.shape)[keep].copy()
        self.tau = np.broadcast_to(np.asarray(tau, float), q.shape)[keep].copy()
        self.logq = np.log(self.q)
        self.name, self.exact = name, True

    def moment(self, G, r):
        m, t = G + self.mu, self.tau
        mom = {0: np.ones_like(m), 1: m, 2: m**2 + t**2, 3: m**3 + 3 * m * t**2, 4: m**4 + 6 * m**2 * t**2 + 3 * t**4}
        return float(np.dot(self.q, mom[r]))

    def central(self, r):
        mu = float(np.dot(self.q, self.mu))
        return self.moment(-mu, r)

    def refine(self, smax):
        return self

    def logC_R(self, G, s, chunk=256):
        s = np.asarray(s, float)
        m = G + self.mu
        t2 = self.tau**2
        L = np.empty(s.shape)
        R = np.empty(s.shape)
        for i in range(0, len(s), chunk):
            a = 1.0 + 2.0 * s[i:i + chunk, None] * t2[None, :]
            E = self.logq[None, :] - 0.5 * np.log(a) - s[i:i + chunk, None] * m[None, :] ** 2 / a
            M = E.max(axis=1)
            W = np.exp(E - M[:, None])
            S0 = W.sum(axis=1)
            L[i:i + chunk] = M + np.log(S0)
            R[i:i + chunk] = (W * (m[None, :] / a)).sum(axis=1) / S0
        return L, R

    def sampler(self):
        cdf = np.cumsum(self.q)

        def draw(rng, n):
            i = np.minimum(np.searchsorted(cdf, rng.random(n)), len(self.q) - 1)
            return self.mu[i] + self.tau[i] * rng.standard_normal(n)
        return draw


def _gl_panels(lo, hi, width, n=16, max_nodes=400000):
    k = max(1, int(math.ceil((hi - lo) / width)))
    k = min(k, max_nodes // n)
    edges = np.linspace(lo, hi, k + 1)
    t, wt = np.polynomial.legendre.leggauss(n)
    a, b = edges[:-1, None], edges[1:, None]
    return ((a + b) / 2 + (b - a) / 2 * t[None, :]).ravel(), ((b - a) / 2 * wt[None, :]).ravel()


def gaussian_law(sigma=1.0):
    return GaussMixLaw([1.0], [0.0], [sigma], name=f"N(0,{sigma}^2)")


def gaussmix_batch_law(b, q=0.2, muB=1.6, muA=-0.4, tau=0.6):
    """Batch mean of b samples of the mixture (1-q) N(muA, tau^2) + q N(muB, tau^2) (default: mean 0, variance 1,
    kappa_3 = 0.768): a mixture over J ~ Bin(b, q) of N((J muB + (b-J) muA)/b, tau^2/b)."""
    J = np.arange(b + 1)
    w = binom.pmf(J, b, q)
    keep = w > 1e-30 * w.max()
    J, w = J[keep], w[keep]
    return GaussMixLaw(w, (J * muB + (b - J) * muA) / b, np.full(len(J), tau / math.sqrt(b)),
                       name=f"gaussmix-batch(b={b})")


GAUSSMIX_KAPPA3 = 0.768   # per-sample third cumulant of the default mixture (variance 1)


def gamma_batch_law(b, n=16):
    """xi = (mean of b i.i.d. Exp(1)) - 1 = Gamma(b, scale 1/b) - 1: variance 1/b, kappa_3 = 2/b^2.  Quadrature rule
    in y = xi + 1 on Gauss-Legendre panels; refined so that panels are <= 2.5/sqrt(smax) wide."""
    sb = 1.0 / math.sqrt(b)
    lo = max(0.0, 1.0 - 12.0 * sb)
    hi = 1.0 + 12.0 * sb + 40.0 / b

    def build(smax):
        width = min(0.25 * sb, 2.5 / math.sqrt(max(smax, 1e-300)))
        y, wq = _gl_panels(lo, hi, width, n)
        logf = (b - 1) * np.log(y) - b * y + b * math.log(b) - gammaln(b)
        return WeightedLaw(y - 1.0, wq * np.exp(logf), name=f"gamma-batch(b={b})", exact=False)

    law = build(1.0 / sb**2)
    law.builder = build
    law.name = f"gamma-batch(b={b})"
    law.draw_exact = lambda rng, nn: rng.gamma(b, 1.0 / b, nn) - 1.0
    return law


def pareto_law(alpha=4.5, n=16):
    """xi = X - E X with X ~ Pareto(x_m = 1, alpha) (heavy tail; moments of order < alpha).  Quadrature in y = log X."""
    mean = alpha / (alpha - 1.0)
    ymax = 45.0 / alpha

    def build(smax):
        width = min(0.02, 2.0 / math.sqrt(max(smax, 1e-300)))
        y, wq = _gl_panels(0.0, ymax, width, n)
        return WeightedLaw(np.exp(y) - mean, wq * alpha * np.exp(-alpha * y), name=f"pareto({alpha})", exact=False)

    law = build(1.0)
    law.builder = build
    law.draw_exact = lambda rng, nn: (1.0 - rng.random(nn)) ** (-1.0 / alpha) - mean
    return law


def lattice_batch_law(values, probs, b):
    """Exact law of the mean of b i.i.d. samples of a finite law whose values lie on a lattice v0 + d*k (k integer)."""
    values = np.asarray(values, float)
    probs = np.asarray(probs, float) / np.sum(probs)
    v0 = values.min()
    d = None
    for v in values:
        if v > v0:
            d = (v - v0) if d is None else math.gcd(int(round((v - v0) * 1e6)), int(round(d * 1e6))) / 1e6
    if d is None:
        return WeightedLaw([v0], [1.0])
    k = np.rint((values - v0) / d).astype(int)
    base = np.zeros(k.max() + 1)
    np.add.at(base, k, probs)
    if len(values) == 2:
        K = np.arange(b + 1)
        pk = binom.pmf(K, b, probs[np.argmax(values)])
        idx = K * k.max()
    else:
        res, cur, e = np.array([1.0]), base.copy(), b
        while e:
            if e & 1:
                res = np.convolve(res, cur)
            e >>= 1
            if e:
                cur = np.convolve(cur, cur)
        pk, idx = res, np.arange(len(res))
    keep = pk > 1e-300
    return WeightedLaw((b * v0 + d * idx[keep]) / b, pk[keep], name=f"lattice-batch(b={b})")


def bernoulli_noise_law(pi, b):
    """Noise xi = pi - J/b, J ~ Bin(b, pi): per-sample gradient p - y of the logistic loss, y ~ Bernoulli(pi),
    frozen at G = p - pi."""
    J = np.arange(b + 1)
    w = binom.pmf(J, b, pi)
    keep = w > 1e-24 * w.max()      # dropped mass < 1e-21; |m/sqrt(v)| is bounded when b1^2 < b2
    return WeightedLaw(pi - J[keep] / b, w[keep], name=f"bernoulli(pi={pi},b={b})")


# ----------------------------------------------------------------------------------------------- exact evaluator
def phi_exact(law, G, b1, b2, eps=0.0, h0=0.1, tlo=-60.0, thi=6.0, series_cut=1e-9, tail_tol=1e-17, info=False):
    """Exact stationary mean field E[m/(sqrt(v)+eps)] (lead H9; eps > 0 through the kernel of _eps_damp);
    requires 0 < b2 < 1 and b1^2 < b2."""
    if not (0.0 < b2 < 1.0):
        raise ValueError("phi_exact needs 0 < b2 < 1 (use phi_sign for b1 = b2 = 0)")
    mu1, mu2, mu3, mu4 = (law.moment(G, r) for r in (1, 2, 3, 4))
    L2 = -math.log(b2)
    m = max(1, int(math.ceil(L2 / h0 - 1e-12)))
    h = L2 / m
    for attempt in range(12):
        N = int(math.ceil((thi - tlo) / h)) + 1
        t = tlo + h * np.arange(N)
        lam = np.exp(t) / mu2
        s = lam * (1.0 - b2)
        small = s * mu2 < series_cut
        L = np.empty(N)
        R = np.empty(N)
        L[small] = -s[small] * mu2 + 0.5 * s[small] ** 2 * (mu4 - mu2**2)
        R[small] = mu1 - s[small] * (mu3 - mu1 * mu2)
        if (~small).any():
            lr = law.refine(float(s[~small].max()))
            L[~small], R[~small] = lr.logC_R(G, s[~small])
        P = np.empty(N)
        T = np.empty(N)
        for r in range(min(m, N)):
            sr = s[r]
            P0 = -mu2 * sr / (1 - b2) + 0.5 * (mu4 - mu2**2) * sr**2 / (1 - b2**2)
            T0 = mu1 - (mu3 - mu1 * mu2) * sr * (1 - b1) / (1 - b1 * b2)
            Lr, Rr = L[r::m], R[r::m]
            P[r::m] = P0 + np.concatenate([[0.0], np.cumsum(Lr[1:])])
            if b1 == 0.0:
                T[r::m] = Rr
                T[r] = T0
            else:
                T[r] = T0
                if len(Rr) > 1:
                    T[r + m::m] = lfilter([1 - b1], [1.0, -b1], Rr[1:], zi=[b1 * T0])[0]
        f = np.sqrt(lam) * T * np.exp(P)
        if eps > 0:
            f = f * _eps_damp(eps * np.sqrt(lam))
        fmax = np.abs(f).max()
        tail = np.abs(f[-max(3, m):]).max() / fmax if fmax > 0 else 0.0
        if tail < tail_tol or attempt == 11:
            break
        thi += 8.0 if attempt < 4 else 4.0 * attempt
    val = (mu1 * (2.0 * math.sqrt(lam[0]) - SQPI * eps * lam[0]) + h * (f.sum() - 0.5 * f[0])) / SQPI
    if info:
        return val, dict(h=h, m=m, N=N, thi=thi, tail=tail, converged=bool(tail < tail_tol))
    return val


def phi_sign(law, G):
    """b1 = b2 = 0 (sign descent): E sign(G + xi)."""
    g = G + law.x
    return float(np.dot(law.p, np.sign(g)))


def phi_exact_lags(law, G, w, u, eps=0.0, h=0.05, tlo=-60.0, thi=8.0, tail_tol=1e-17):
    """Same formula with finitely many lags (weights w_k, u_k given): for checks against brute force."""
    w, u = np.asarray(w, float), np.asarray(u, float)
    mu1, mu2 = law.moment(G, 1), law.moment(G, 2)
    for attempt in range(12):
        t = np.arange(tlo, thi + h / 2, h)
        lam = np.exp(t) / mu2
        P = np.zeros(len(t))
        T = np.zeros(len(t))
        for wk, uk in zip(w, u):
            Lk, Rk = law.refine(float(lam[-1] * uk)).logC_R(G, lam * uk)
            P += Lk
            T += wk * Rk
        f = np.sqrt(lam) * T * np.exp(P)
        if eps > 0:
            f = f * _eps_damp(eps * np.sqrt(lam))
        tail = np.abs(f[-3:]).max() / np.abs(f).max()
        if tail < tail_tol:
            break
        thi += 8.0
    return (w.sum() * mu1 * (2.0 * math.sqrt(lam[0]) - SQPI * eps * lam[0]) + h * (f.sum() - 0.5 * f[0])) / SQPI


def phi_bruteforce(law, G, w, u, eps=0.0):
    """E[sum_k w_k g_k / (sqrt(sum_k u_k g_k^2) + eps)] over all combinations of atoms (finite laws, few lags)."""
    K = len(w)
    g = G + law.x
    grids = np.meshgrid(*([g] * K), indexing="ij")
    pr = np.ones_like(grids[0])
    for pk in np.meshgrid(*([law.p] * K), indexing="ij"):
        pr = pr * pk
    num = sum(wk * gk for wk, gk in zip(w, grids))
    den = np.sqrt(sum(uk * gk**2 for uk, gk in zip(u, grids))) + eps
    val = np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)
    return float((pr * val).sum())


# ----------------------------------------------------------------------------------------------- Gaussian functional
def C_gauss(b1, b2, h0=0.05, tlo=-60.0, thi=40.0):
    """(C, S): C(b1,b2) of the law G* ~ C kappa_3/(sigma^2 b) (first-order Edgeworth), and the Gaussian slope
    S = sigma phi'(0) for N(0, sigma^2) noise.  Requires 0 < b2 < 1."""
    L2 = -math.log(b2)
    m = max(1, int(math.ceil(L2 / h0 - 1e-12)))
    h = L2 / m
    N = int(math.ceil((thi - tlo) / h)) + 1
    t = tlo + h * np.arange(N)
    lam = np.exp(t)
    s = lam * (1 - b2)
    L = -0.5 * np.log1p(2 * s)
    RS = 1.0 / (1 + 2 * s)
    RQ = s / (1 + 2 * s) ** 2
    P = np.empty(N)
    TS = np.empty(N)
    TQ = np.empty(N)
    k1 = (1 - b1) / (1 - b1 * b2)
    for r in range(min(m, N)):
        sr = s[r]
        P0 = -sr / (1 - b2) + sr**2 / (1 - b2**2)
        P[r::m] = P0 + np.concatenate([[0.0], np.cumsum(L[r::m][1:])])
        for Tarr, Rarr, T0 in ((TS, RS, 1 - 2 * sr * k1), (TQ, RQ, sr * k1)):
            Tarr[r] = T0
            if len(Rarr[r::m]) > 1:
                Tarr[r + m::m] = lfilter([1 - b1], [1.0, -b1], Rarr[r::m][1:], zi=[b1 * T0])[0]
    e = np.exp(P)
    S = (2 * math.sqrt(lam[0]) + h * (np.sum(np.sqrt(lam) * TS * e) - 0.5 * math.sqrt(lam[0]) * TS[0] * e[0]))
    Q = h * np.sum(np.sqrt(lam) * TQ * e)
    return Q / S, S / SQPI


def c_first_order(b1, b2):
    return (1 - b1) * (1 - b2) / (1 - b1 * b2)


# ----------------------------------------------------------------------------------------------- simulation
def phi_sim(draw, Gs, b1, b2, eps=0.0, nchains=2000, T=20000, burn=None, ngroups=10, seed=0, v0=None):
    """Monte Carlo E[m/(sqrt(v)+eps)] at each G of Gs: nchains independent stationary chains, common random numbers
    across Gs, time average after burn-in; standard errors from ngroups independent groups of chains.
    Returns (mean, se) arrays."""
    rng = np.random.default_rng(seed)
    Gs = np.asarray(Gs, float)[:, None]
    if burn is None:
        burn = int(30.0 / (1.0 - b2) + 30.0 / (1.0 - b1)) if b2 < 1 else 1000
    x0 = draw(rng, nchains)
    m = Gs + x0[None, :] * 0.0
    v = np.full((Gs.shape[0], nchains), np.mean(x0**2)) + Gs**2 if v0 is None else np.full((Gs.shape[0], nchains), v0)
    acc = np.zeros((Gs.shape[0], nchains))
    for it in range(burn + T):
        g = Gs + draw(rng, nchains)[None, :]
        m *= b1
        m += (1 - b1) * g
        v *= b2
        v += (1 - b2) * g * g
        if it >= burn:
            d = np.sqrt(v) + eps
            acc += np.where(d > 0, m / np.where(d > 0, d, 1.0), 0.0)
    per = acc / T
    grp = per[:, : (nchains // ngroups) * ngroups].reshape(Gs.shape[0], ngroups, -1).mean(axis=2)
    return grp.mean(axis=1), grp.std(axis=1, ddof=1) / math.sqrt(ngroups)


# ----------------------------------------------------------------------------------------------- zeros
def find_zeros(fun, lo, hi, n=16, xtol=1e-15, rtol=1e-12):
    """All sign changes of fun on a grid of n+1 points of [lo, hi], each refined by Brent.  Returns
    (zeros, grid, values, monotone)."""
    xs = np.linspace(lo, hi, n + 1)
    fs = np.array([fun(x) for x in xs])
    zs = []
    for i in range(n):
        if fs[i] == 0.0:
            zs.append(float(xs[i]))
        elif fs[i] * fs[i + 1] < 0:
            zs.append(float(brentq(fun, xs[i], xs[i + 1], xtol=xtol, rtol=rtol)))
    d = np.diff(fs)
    return zs, xs, fs, bool((d > 0).all() or (d < 0).all())


def zero_near(fun, guess, scale, xtol=1e-16, rtol=1e-12, maxexp=40):
    """One zero of an increasing fun near guess: bracket by expanding steps of size scale, then Brent."""
    a, b = guess - scale, guess + scale
    fa, fb = fun(a), fun(b)
    k = 0
    while fa * fb > 0 and k < maxexp:
        if fa > 0:
            a, fa = a - scale * 2**k, None
            fa = fun(a)
        else:
            b = b + scale * 2**k
            fb = fun(b)
        k += 1
    if fa * fb > 0:
        return float("nan")
    return float(brentq(fun, a, b, xtol=xtol, rtol=rtol))
