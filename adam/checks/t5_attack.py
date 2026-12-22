#!/usr/bin/env python3
"""Numerical adversary of note T5 (paper/adam/notes/t5_rare_events.tex), written from the statements only.

Does NOT import the author's code (adam/checks/t5_rare.py) nor N1's library. Two instruments:
  Q. own Laplace quadrature of the stationary mean field at frozen p, with explicit sums over every lag
     (no strided grid), in log space so that zeros down to 1e-300 and below are resolved;
     1/(sqrt v + c) = int_0^inf k_c(t) exp(-t v) dt, k_c(t) = (pi t)^(-1/2) (1 - sqrt(pi) x erfcx(x)), x = c sqrt(t).
  S. direct simulation (numba) of the real dynamics: one logit z of a logistic model, p = sigmoid(z), gradient
     g = p - K/b, K ~ Bin(b, pi), Adam and the remedies of the note, small learning rates; long-run mean of ln(p/pi).
Run from the repository root:  python3 adam/checks/t5_attack.py [--part QDSMRT...]
Prints every number reported by the attack and writes adam/results/t5_attack.json.
"""
import argparse, json, math, os, sys, time
import numpy as np
from scipy import special, optimize
import numba as nb

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.environ.get("T5_ATTACK_OUT", os.path.join(ROOT, "adam", "results", "t5_attack.json"))


# ------------------------------------------------------------------------------------------ count laws
def law(lam, b):
    if b is None:
        kmax = int(lam + 12 * math.sqrt(lam) + 30)
        k = np.arange(kmax + 1, dtype=float)
        lp = -lam + k * math.log(lam) - special.gammaln(k + 1)
    else:
        kmax = min(b, int(lam + 12 * math.sqrt(lam) + 30))
        k = np.arange(kmax + 1, dtype=float)
        pi = lam / b
        lp = (special.gammaln(b + 1) - special.gammaln(k + 1) - special.gammaln(b - k + 1)
              + k * math.log(pi) + (b - k) * math.log1p(-pi))
    keep = lp > lp.max() - 60.0
    return k[keep], lp[keep]


@nb.njit(cache=True)
def _lse_C(lnx, a, lna, ks, lps):
    """ln E exp(-x (a-K)^2), ln E[K exp(-x (a-K)^2)]  (x = exp(lnx)); a may be tiny (lna used for K = 0)."""
    x = math.exp(lnx)
    mx = -1e300
    mb = -1e300
    n = ks.shape[0]
    tc = np.empty(n)
    tb = np.empty(n)
    for i in range(n):
        K = ks[i]
        if K == 0.0:
            e = math.exp(min(lnx + 2.0 * lna, 700.0))
            tc[i] = lps[i] - e
            tb[i] = -1e300
        else:
            d = K - a
            tc[i] = lps[i] - x * d * d
            tb[i] = lps[i] + math.log(K) - x * d * d
        if tc[i] > mx:
            mx = tc[i]
        if tb[i] > mb:
            mb = tb[i]
    sc = 0.0
    sb = 0.0
    for i in range(n):
        sc += math.exp(tc[i] - mx)
        if tb[i] > -1e299:
            sb += math.exp(tb[i] - mb)
    lnC = mx + math.log(sc)
    lnB = mb + math.log(sb) if sb > 0 else -1e300
    return lnC, lnB


@nb.njit(cache=True)
def _grid(ys, a, lna, ks, lps, b1, b2, m1, m2, kmaxsq, jw):
    """For each y = ln t: lnP(t) = sum_k ln C(t u_k) and lnW(t) = ln sum_j w_j B(t u_j)/C(t u_j)."""
    ell = -math.log(b2)
    lnu0 = math.log(1.0 - b2)
    ny = ys.shape[0]
    lnP = np.empty(ny)
    lnW = np.empty(ny)
    for i in range(ny):
        y = ys[i]
        s = 0.0
        k = 0
        if a < 0.5:
            # lags where K = 0 dominates: x (1 - 2a) > 40 (relative corrections < e^-40 per lag), summed exactly
            lnth = math.log(40.0 / (1.0 - 2.0 * a))
            k0 = int(math.ceil((y + lnu0 - lnth) / ell))
            if k0 > 0:
                lp0 = lps[0]
                ea = math.exp(min(2.0 * lna + y, 700.0)) if lna > -1e299 else 0.0
                s += k0 * lp0 - ea * (1.0 - math.exp(k0 * math.log(b2)))
                k = k0
        while True:
            lnx = y + lnu0 - k * ell
            x = math.exp(lnx)
            if x * kmaxsq < 1e-6:
                # tail: ln C(x) = -x m1 + x^2 (m2 - m1^2)/2 + O(x^3); geometric sums over k' >= k
                g1 = x / (1.0 - b2)
                g2 = x * x / (1.0 - b2 * b2)
                s += -g1 * m1 + 0.5 * g2 * (m2 - m1 * m1)
                break
            lc, lb = _lse_C(lnx, a, lna, ks, lps)
            s += lc
            k += 1
        lnP[i] = s
        # momentum sum
        mw = -1e300
        acc = 0.0
        for j in range(jw):
            lnx = y + lnu0 - j * ell
            lc, lb = _lse_C(lnx, a, lna, ks, lps)
            if b1 == 0.0:
                lwj = 0.0 if j == 0 else -1e300
            else:
                lwj = math.log(1.0 - b1) + j * math.log(b1)
            tv = lwj + lb - lc
            if tv > mw:
                acc = acc * math.exp(mw - tv) + 1.0
                mw = tv
            else:
                acc += math.exp(tv - mw)
            if b1 == 0.0:
                break
        lnW[i] = mw + math.log(acc)
    return lnP, lnW


def lnkernel(ys, c):
    """ln(t k_c(t)) at t = e^y (dy measure)."""
    base = 0.5 * ys - 0.5 * math.log(math.pi)
    if c == 0.0:
        return base
    x = c * np.exp(0.5 * ys)
    f = np.empty_like(x)
    sm = x < 1e4
    f[sm] = np.log1p(-math.sqrt(math.pi) * x[sm] * special.erfcx(x[sm]))
    xs = x[~sm]
    f[~sm] = np.log(0.5 / xs**2 - 0.75 / xs**4 + 1.875 / xs**6)
    return base + f


def lse(v):
    m = np.max(v)
    return m + math.log(np.sum(np.exp(v - m)))


def logDU(lna, lam, b, b1, b2, c=0.0, h=0.04, lw=None):
    """(ln D, ln U) with D = E[a/(sqrt v + c)], U = E[sum_j w_j K_j/(sqrt v + c)] (a-units), phi = D - U."""
    ks, lps = lw if lw is not None else law(lam, b)
    a = math.exp(lna) if lna > -700 else 0.0
    m1 = float(np.sum(np.exp(lps) * (a - ks) ** 2) / np.sum(np.exp(lps)))
    m2 = float(np.sum(np.exp(lps) * (a - ks) ** 4) / np.sum(np.exp(lps)))
    kmaxsq = float((ks.max() + a) ** 2)
    y_lo = -2.0 * math.log(ks.max() + a + 1.0) - 36.0
    y_hi = math.log(80.0) - 2.0 * lna + 3.0
    if c > 0:
        y_hi = min(y_hi, -2.0 * math.log(c) + 75.0)
    ys = np.arange(y_lo, y_hi + h, h)
    jw = 1 if b1 == 0 else int(math.ceil(40.0 / -math.log(b1))) + 1
    lnP, lnW = _grid(ys, a, lna, ks, lps, b1, b2, m1, m2, kmaxsq, jw)
    lk = lnkernel(ys, c)
    # trapezoid in y (endpoints negligible at y_hi; analytic tail below y_lo: int_0^{t_lo} t^-1/2 = 2 sqrt(t_lo))
    lnID = lse(lk + lnP) + math.log(h)
    lnIU = lse(lk + lnP + lnW) + math.log(h)
    tail = 2.0 * math.exp(0.5 * y_lo) / math.sqrt(math.pi)
    lam_mean = float(np.sum(np.exp(lps) * ks) / np.sum(np.exp(lps)))
    lnD = lna + math.log(math.exp(lnID) + tail) if lnID < 700 else lna + lnID
    lnU = math.log(math.exp(lnIU) + tail * lam_mean) if lnIU < 700 else lnIU
    return lnD, lnU


def zero_lnrho(lam, b, b1, b2, eps=0.0, lo=-800.0, hi=None, h=0.04):
    lw = law(lam, b)
    c = (b if b is not None else 1.0) * eps
    f = lambda lr: (lambda d, u: d - u)(*logDU(lr + math.log(lam), lam, b, b1, b2, c, h, lw))
    if hi is None:
        hi = math.log(min(1.5, 0.49 / lam)) if lam < 0.33 else math.log(1.2)
    # bracket
    flo_try = [-0.5, -2, -5, -15, -40, -100, -200, -400, lo]
    fh = f(hi)
    a_ = None
    for t in flo_try:
        if t >= hi:
            continue
        ft = f(t)
        if ft * fh < 0:
            a_ = t
            break
        hi, fh = t, ft
    if a_ is None:
        return float("nan")
    return optimize.brentq(f, a_, hi, xtol=1e-9, rtol=1e-12)


def phi_val(rho, lam, b, b1, b2, eps=0.0, h=0.04):
    lw = law(lam, b)
    c = (b if b is not None else 1.0) * eps
    lnD, lnU = logDU(math.log(rho * lam), lam, b, b1, b2, c, h, lw)
    return math.exp(lnD) - math.exp(lnU), lnD, lnU


# ------------------------------------------------------------------------------------------ closed forms
def S_of(b1, b2):
    return (1 - b1) / (math.sqrt(1 - b2) * (1 - b1 / math.sqrt(b2)))


def T_of(b1, b2, n=400000):
    r = b1 / math.sqrt(b2)
    nn = np.arange(1, n + 1, dtype=float)
    t1 = (1 + b2 ** nn) ** -0.5 - 1
    with np.errstate(over="ignore", under="ignore"):
        lr = nn * math.log(r) if r > 0 else np.full_like(nn, -np.inf)
        t2 = np.where(lr > -700, np.exp(lr) * ((1 + np.exp(nn * math.log(1 / b2))) ** -0.5 - 1), 0.0)
    return float(np.sum(t1) + np.sum(t2))


def lnrho_H11(lam, b1, b2):
    ell = -math.log(b2)
    th = ell / (2 * lam)
    return math.log(math.sqrt(1 - b2) / lam) + th * math.log(lam * S_of(b1, b2))


# ------------------------------------------------------------------------------------------ part Q: tables
def part_Q(res):
    print("\n== Q. own quadrature against the note's tables (b = 512 binomial unless stated) ==")
    cases = [  # (label, lam, b, b1, b2, eps, claimed rho)
        ("tab:lm (0.9,0.99) lam=0.002", 0.002, 512, 0.9, 0.99, 0.0, 9.04e-4),
        ("tab:lm (0.9,0.95) lam=0.02", 0.02, 512, 0.9, 0.95, 0.0, 0.155),
        ("tab:lm (0.9,0.95) lam=0.002", 0.002, 512, 0.9, 0.95, 0.0, 6.42e-24),
        ("tab:lm (0.9,0.999) lam=0.001", 0.001, 512, 0.9, 0.999, 0.0, 0.507),
        ("tab:lm (0.9,0.99) lam=0.002 eps=1e-8", 0.002, 512, 0.9, 0.99, 1e-8, 2.77e-3),
        ("tab:lm (0.9,0.95) lam=0.01", 0.01, 512, 0.9, 0.95, 0.0, 4.21e-3),
        ("tab:lm (0.9,0.95) lam=0.01 eps=1e-8", 0.01, 512, 0.9, 0.95, 1e-8, 5.02e-3),
        ("tab:lm (0.9,0.95) lam=0.001 eps=1e-8", 0.001, 512, 0.9, 0.95, 1e-8, 4.50e-5),
        ("tab:lm (0.95,0.95) lam=0.001", 0.001, 512, 0.95, 0.95, 0.0, 1.08e-51),
        ("tab:lm (0.9,0.95) lam=1", 1.0, 512, 0.9, 0.95, 0.0, 0.984),
        ("tab:lm (0.9,0.99) lam=0.05", 0.05, 512, 0.9, 0.99, 0.0, 0.909),
        ("tab:thr (0.9,0.99) rho=0.5 at lam=0.009317", 0.009317, 512, 0.9, 0.99, 0.0, 0.5),
        ("tab:thr (0.95,0.95) rho=0.9 at lam=0.1303", 0.1303, 512, 0.95, 0.95, 0.0, 0.9),
        ("tab:thr (0.9,0.95) rho=0.1 at lam=0.01743", 0.01743, 512, 0.9, 0.95, 0.0, 0.1),
        ("part D kappa=1 (0,0.99) Poisson", 0.01, None, 0.0, 0.99, 0.0, 0.5179),
        ("part D kappa=1 (0.9,0.99) Poisson", 0.01, None, 0.9, 0.99, 0.0, 0.5323),
        ("part D kappa=1 (0,0.999) Poisson", 0.001, None, 0.0, 0.999, 0.0, 0.5059),
        ("N1 deepest (0,0.95) lam=1e-3 b=8", 0.001, 8, 0.0, 0.95, 0.0, 5.083e-59),
        ("tab:lm (0.9,0.999) lam=0.001 eps=1e-8", 0.001, 512, 0.9, 0.999, 1e-8, 0.507),
        ("tab:lm (0.95,0.95) lam=0.005", 0.005, 512, 0.95, 0.95, 0.0, 1.10e-6),
    ]
    out = []
    for lab, lam, b, b1, b2, eps, cl in cases:
        t0 = time.time()
        lr = zero_lnrho(lam, b, b1, b2, eps)
        lr2 = zero_lnrho(lam, b, b1, b2, eps, h=0.08) if len(out) < 4 else lr  # step check on 4 cases
        rho = math.exp(lr)
        print(f"{lab:48s} rho = {rho:.6g} (h=0.08: {math.exp(lr2):.6g}); claimed {cl:.4g}; ratio {rho/cl:.5f}"
              f"  [{time.time()-t0:.1f}s]")
        out.append(dict(label=lab, lam=lam, b=b, b1=b1, b2=b2, eps=eps, rho=rho, rho_h2=math.exp(lr2), claimed=cl))
    res["Q_tables"] = out


# ------------------------------------------------------------------------------------------ part K: constant
def part_K(res):
    print("\n== K. constant K_inf = exp(l T/2)/2 at smaller lambda (Poisson counts) ==")
    out = []
    for b1, b2, thetas in [(0.0, 0.5, [10, 20, 40]), (0.0, 0.1, [10, 20, 40]), (0.3, 0.1, [10, 20, 40]),
                           (0.5, 0.8, [20, 40, 80]), (0.0, 0.95, [51.3, 102.6]), (0.9, 0.95, [51.3, 102.6])]:
        ell = -math.log(b2)
        T = T_of(b1, b2)
        Kinf = 0.5 * math.exp(ell * T / 2)
        for th in thetas:
            lam = ell / (2 * th)
            lr = zero_lnrho(lam, None, b1, b2, 0.0, lo=-3000.0)
            ratio = math.exp(math.log(Kinf) + lnrho_H11(lam, b1, b2) - lr)
            print(f"(b1,b2)=({b1},{b2}) theta={th:7.1f} lam={lam:.4g}: ln rho = {lr:.6g};"
                  f" K_inf rho_H11 / rho = {ratio:.5f}; 1/K_inf = {1/Kinf:.4f}")
            out.append(dict(b1=b1, b2=b2, theta=th, lam=lam, lnrho=lr, ratio=ratio, Kinf=Kinf))
    res["K_constant"] = out


# ------------------------------------------------------------------------------------------ part D: scaling
def part_D(res):
    print("\n== D. scaling limit rho -> (1-kappa/2)_+ : exact zeros at beta2 -> 1, and the identity by MC ==")
    out = []
    for kap in [1.0, 1.8, 1.95, 2.0, 2.2]:
        for b2 in [0.99]:
            lam = (1 - b2) / kap
            lr = zero_lnrho(lam, None, 0.0, b2, 0.0, lo=-3000.0)
            print(f"kappa={kap:4.2f} b2={b2}: rho = {math.exp(lr):.5g}  (limit {max(0, 1-kap/2):.4g})")
            out.append(dict(kappa=kap, b2=b2, rho=math.exp(lr)))
    # MC of the identity E(1+V)^-1/2 = (1-kappa/2) E V^-1/2, V = sum exp(-kappa tau_i), unit Poisson process
    rng = np.random.default_rng(1)
    mc = []
    for kap in [0.3, 0.6, 0.9]:
        n = 400000
        V = np.zeros(n)
        tau = np.zeros(n)
        for _ in range(int(60 / kap) + 40):
            tau += rng.exponential(1.0, n)
            V += np.exp(-kap * tau)
        a1 = V ** -0.5
        a2 = (1 + V) ** -0.5
        # control: ratio with delta-method error bar
        r = a2.mean() / a1.mean()
        cov = np.cov(np.vstack([a2, a1]))
        se = math.sqrt((cov[0, 0] / a1.mean()**2 - 2 * r * cov[0, 1] / a1.mean()**2 + r * r * cov[1, 1] / a1.mean()**2) / n)
        print(f"MC identity kappa={kap}: E(1+V)^-1/2 / E V^-1/2 = {r:.5f} +- {se:.5f} (n={n}); claim {1-kap/2:.5f}")
        mc.append(dict(kappa=kap, ratio=r, se=se, n=n))
    res["D_scaling"] = dict(zeros=out, mc=mc)


# ------------------------------------------------------------------------------------------ part T: thresholds
def part_T(res):
    print("\n== T. threshold and beta1 >= sqrt(beta2) ==")
    out = []
    # (i) phi near a = 0 when r e^{-lam_P} > 1 should be negative (logit pushed up)
    for b1, b2, lam in [(0.99, 0.95, 0.005), (0.99, 0.95, 0.03), (0.975, 0.95, 0.005), (0.9, 0.81, 0.02)]:
        r = b1 / math.sqrt(b2)
        for rho in [1e-2, 1e-4, 1e-8]:
            ph, lnD, lnU = phi_val(rho, lam, None, b1, b2)
            print(f"(b1,b2)=({b1},{b2}) r={r:.4f} lam={lam} r e^-lam={r*math.exp(-lam):.4f} rho={rho:g}:"
                  f" ln D - ln U = {lnD-lnU:+.4f}")
            out.append(dict(b1=b1, b2=b2, lam=lam, rho=rho, lnD_minus_lnU=lnD - lnU))
    # (ii) binomial b=1 (Bernoulli): threshold P(K=0) = sqrt(beta2): ln rho slope in lambda near threshold
    for b in [1, 2]:
        b2 = 0.9
        for lam in [0.03, 0.05, 0.06, 0.08, 0.15]:
            lamP = -b * math.log1p(-lam / b)
            lr = zero_lnrho(lam, b, 0.0, b2, 0.0, lo=-3000.0)
            print(f"b={b} b2={b2} lam={lam} lam_P={lamP:.4f} (l/2={-math.log(b2)/2:.4f}): rho = {math.exp(lr):.5g}")
            out.append(dict(b=b, b2=b2, lam=lam, lamP=lamP, rho=math.exp(lr)))
    res["T_threshold"] = out


# ------------------------------------------------------------------------------------------ part S: dynamics
@nb.njit(cache=True)
def _dyn(rule, z0, eta, b1, b2, eps, pi, b, steps, burn, seed, every):
    """Real dynamics of one logistic logit; returns (mean ln p, mean p, final z) over the post-burn steps,
    and a trace of ln p every `every` steps. rule: 0 Adam, 1 ADOPT order, 2 delayed denominator,
    3 AMSGrad, 4 AdaBelief (centred), 5 SGD-momentum normalised by nothing (plain SGD, eta as given)."""
    np.random.seed(seed)
    z = z0
    m = 0.0
    v = 0.0
    s = 0.0
    vh = 0.0
    sl = 0.0
    sp = 0.0
    n = 0
    ntr = (steps + burn) // every
    tr = np.empty(ntr)
    first = True
    for t in range(steps + burn):
        p = 1.0 / (1.0 + math.exp(-z))
        K = np.random.binomial(b, pi)
        g = p - K / b
        if rule == 0:
            m = b1 * m + (1 - b1) * g
            v = b2 * v + (1 - b2) * g * g
            z -= eta * m / (math.sqrt(v) + eps)
        elif rule == 1:
            if first:
                v = g * g
            m = b1 * m + (1 - b1) * g / (math.sqrt(v) + eps)
            v = b2 * v + (1 - b2) * g * g
            z -= eta * m
        elif rule == 2:
            if first:
                v = g * g
            m = b1 * m + (1 - b1) * g
            z -= eta * m / (math.sqrt(v) + eps)
            v = b2 * v + (1 - b2) * g * g
        elif rule == 3:
            m = b1 * m + (1 - b1) * g
            v = b2 * v + (1 - b2) * g * g
            if v > vh:
                vh = v
            z -= eta * m / (math.sqrt(vh) + eps)
        elif rule == 4:
            m = b1 * m + (1 - b1) * g
            s = b2 * s + (1 - b2) * (g - m) * (g - m)
            if first:
                s = g * g
            z -= eta * m / (math.sqrt(s) + eps)
        else:
            m = b1 * m + (1 - b1) * g
            z -= eta * m
        first = False
        if z < -700.0:
            z = -700.0
        if t >= burn:
            lp = -math.log1p(math.exp(-z)) if z > -30 else z
            sl += lp
            sp += math.exp(lp)
            n += 1
        if (t + 1) % every == 0:
            tr[(t + 1) // every - 1] = -math.log1p(math.exp(-z)) if z > -30 else z
    return sl / n, sp / n, z, tr


def run_dyn(rule, lam, b, b1, b2, eta, steps, burn, seeds, eps=0.0, z0=None, every=1000):
    pi = lam / b
    if z0 is None:
        z0 = math.log(pi)
    vals, valp = [], []
    for sd in seeds:
        ml, mp, zf, tr = _dyn(rule, z0, eta, b1, b2, eps, pi, b, steps, burn, sd, every)
        vals.append(ml - math.log(pi))
        valp.append(mp / pi)
    vals = np.array(vals)
    valp = np.array(valp)
    return vals.mean(), vals.std(ddof=1) / math.sqrt(len(seeds)), valp.mean(), valp.std(ddof=1) / math.sqrt(len(seeds))


def part_S(res):
    print("\n== S. real dynamics (logistic logit, binomial counts b = 512) against the frozen-p zero ==")
    out = []
    b = 512
    seeds = list(range(4))
    for b1, b2, lam in [(0.9, 0.95, 0.05), (0.9, 0.95, 0.02)]:
        lr = zero_lnrho(lam, b, b1, b2, 0.0, lo=-3000.0)
        print(f"-- (b1,b2)=({b1},{b2}) lam={lam}: frozen-p zero ln rho = {lr:.4f} (rho = {math.exp(lr):.4g})")
        for eta in ([1e-2, 3e-3, 1e-3] if lam == 0.05 else [1e-2, 1e-3]):
            steps = int(min(1e7, 3000 / (eta * lam)))
            burn = int(max(20 / eta, 50 / lam))
            t0 = time.time()
            ml, sl, mp, sp = run_dyn(0, lam, b, b1, b2, eta, steps, burn, seeds)
            print(f"   Adam eta={eta:g}: mean ln(p/pi) = {ml:.4f} +- {sl:.4f}, mean p/pi = {mp:.4g} +- {sp:.2g}"
                  f" ({len(seeds)} runs x {steps:.2g} steps, burn {burn:.2g}) [{time.time()-t0:.0f}s]")
            out.append(dict(rule="adam", b1=b1, b2=b2, lam=lam, eta=eta, lnrho_zero=lr, mean_lnratio=ml, se=sl,
                            mean_ratio=mp, se_ratio=sp, steps=steps, burn=burn, runs=len(seeds)))
    res["S_dynamics_adam"] = out


def part_R(res):
    print("\n== R. remedies in the real dynamics, (0.9,0.95), b = 512, lam = 0.01 (rare regime; Adam's zero 4.2e-3) ==")
    out = []
    b = 512
    b1, b2, lam = 0.9, 0.95, 0.01
    seeds = list(range(4))
    names = {0: "Adam", 1: "ADOPT order", 2: "delayed m_t/sqrt(v_{t-1})", 3: "AMSGrad", 4: "AdaBelief (centred)"}
    for rule in [0, 1, 2, 3, 4]:
        for eta in [1e-2, 1e-3]:
            for eps in ([0.0, 1e-8] if rule in (0, 4) else [0.0]):
                steps = int(4e6 if eta == 1e-2 else 1e7)
                burn = int(max(20 / eta, 50 / lam))
                t0 = time.time()
                ml, sl, mp, sp = run_dyn(rule, lam, b, b1, b2, eta, steps, burn, seeds, eps=eps)
                print(f"{names[rule]:28s} eta={eta:g} eps={eps:g}: mean ln(p/pi) = {ml:.4f} +- {sl:.4f},"
                      f" mean p/pi = {mp:.4g} +- {sp:.2g} ({len(seeds)} runs x {steps:.2g}) [{time.time()-t0:.0f}s]")
                out.append(dict(rule=names[rule], eta=eta, eps=eps, mean_lnratio=ml, se=sl, mean_ratio=mp,
                                se_ratio=sp, steps=steps, burn=burn, runs=len(seeds)))
    # AMSGrad started from a large probability: does the frozen maximum make it SGD with a tiny step?
    for z0f in [10.0, 1000.0]:
        for eta in [1e-2, 1e-3]:
            pi = lam / b
            steps = int(1e7)
            _, _, zf, tr = _dyn(3, math.log(z0f * pi), eta, b1, b2, 0.0, pi, b, steps, 0, 0, steps // 20)
            print(f"AMSGrad from p0 = {z0f:g} pi, eta={eta:g}: ln(p/pi) at 5e5,2.5e6,5e6,1e7 steps ="
                  f" {tr[0]-math.log(pi):.3f}, {tr[4]-math.log(pi):.3f}, {tr[9]-math.log(pi):.3f}, {tr[19]-math.log(pi):.3f}")
            out.append(dict(rule="AMSGrad from p0", p0_over_pi=z0f, eta=eta, trace_lnratio=[float(x - math.log(pi)) for x in tr]))
    res["R_remedies"] = out


# ------------------------------------------------------------------------------------------ part E: eps floor
def part_E(res):
    print("\n== E. eps floor rho -> b eps S_eps (Poisson counts, b used only through c = b eps) ==")
    out = []
    for b1, b2 in [(0.9, 0.95), (0.0, 0.9)]:
        for b, eps in [(512, 1e-8), (8, 1e-6)]:
            c = b * eps
            j = np.arange(0, 200000)
            Se = float(np.sum((1 - b1) * b1 ** j / (np.sqrt((1 - b2) * b2 ** j) + c))) if b1 > 0 else 1 / (math.sqrt(1 - b2) + c)
            for lam in [1e-4, 1e-5]:
                lw = law(lam, None)
                f = lambda lr: (lambda d, u: d - u)(*logDU(lr + math.log(lam), lam, None, b1, b2, c, 0.04, lw))
                lr = optimize.brentq(f, math.log(1e-3 * c * Se), math.log(min(0.45 / lam, 50.0)), xtol=1e-10)
                print(f"(b1,b2)=({b1},{b2}) b eps={c:g} lam={lam:g}: rho = {math.exp(lr):.5g}, b eps S_eps = {c*Se:.5g},"
                      f" ratio {math.exp(lr)/(c*Se):.4f}")
                out.append(dict(b1=b1, b2=b2, c=c, lam=lam, rho=math.exp(lr), floor=c * Se))
    res["E_eps"] = out


# ------------------------------------------------------------------------------------------ part J: renewal
@nb.njit(cache=True)
def _renew(rhos, lam, b2, gvals, gcum, haz, steps, nbatch, seed):
    """beta1 = 0, one occurrence at each epoch of a discrete renewal process (gap law gvals/gcum, hazard haz[age]).
    Conditional estimator E[g/sqrt v | past] (exact average over the occurrence given the age), common random numbers
    for all rho. Returns batch means, shape (nbatch, len(rhos))."""
    np.random.seed(seed)
    nr = rhos.shape[0]
    v = np.ones(nr) * 1e-2
    out = np.zeros((nbatch, nr))
    per = steps // nbatch
    # first gap from the stationary (length-biased) law is approximated by a long burn-in
    age = 0
    u = np.random.random()
    T = gvals[np.searchsorted(gcum, u)]
    burn = 20000
    for t in range(burn + steps):
        age += 1
        h = haz[age] if age < haz.shape[0] else 1.0
        occ = 1.0 if age == T else 0.0
        for i in range(nr):
            a = lam * rhos[i]
            vq = b2 * v[i] + (1 - b2) * a * a
            vo = b2 * v[i] + (1 - b2) * (a - 1) * (a - 1)
            if t >= burn:
                bi = (t - burn) // per
                if bi < nbatch:
                    out[bi, i] += (1 - h) * a / math.sqrt(vq) + h * (a - 1) / math.sqrt(vo)
            v[i] = vo if occ == 1.0 else vq
        if occ == 1.0:
            age = 0
            u = np.random.random()
            T = gvals[np.searchsorted(gcum, u)]
    return out / per


def part_J(res):
    print("\n== J. renewal arrivals, beta1 = 0, beta2 = 0.998, E T = 100 (kappa = 0.2): 1-rho vs (kappa/4)(1+CV^2) ==")
    lam, b2 = 0.01, 0.998
    kap = (1 - b2) / lam
    laws = {}
    laws["two-point {50,150}"] = (np.array([50, 150]), np.array([0.5, 0.5]))
    laws["two-point {1,199}"] = (np.array([1, 199]), np.array([0.5, 0.5]))
    n = np.arange(1, 6000)
    geo = lambda mu: (1 / mu) * (1 - 1 / mu) ** (n - 1)
    laws["geometric mean 100"] = (n, geo(100.0))
    laws["hyperexp. geo(20)+geo(180)"] = (n, 0.5 * geo(20.0) + 0.5 * geo(180.0))
    laws["uniform {1..199}"] = (np.arange(1, 200), np.full(199, 1 / 199))
    out = []
    for name, (gv, gp) in laws.items():
        gp = gp / gp.sum()
        ET = float(np.sum(gv * gp))
        cv2 = float(np.sum(gv**2 * gp)) / ET**2 - 1
        pred = kap / 4 * (1 + cv2)
        surv = np.concatenate([[1.0], 1 - np.cumsum(gp)])  # P(T > k), k = 0..
        hz = np.zeros(int(gv.max()) + 2)
        full = np.zeros(int(gv.max()) + 2)
        full[gv] = gp
        for A in range(1, hz.shape[0]):
            st = 1 - np.sum(full[:A])  # P(T >= A)
            hz[A] = full[A] / st if st > 1e-300 else 1.0
        rhos = np.array([1 - 0.7 * pred, 1 - 1.3 * pred])
        t0 = time.time()
        bm = _renew(rhos, 1 / ET, b2, gv.astype(np.int64), np.cumsum(gp), hz, 40_000_000, 20, 7)
        f1, f2 = bm[:, 0], bm[:, 1]
        z = rhos[0] + (rhos[1] - rhos[0]) * f1 / (f1 - f2)  # per-batch linear interpolation of the zero
        zm = rhos[0] + (rhos[1] - rhos[0]) * f1.mean() / (f1.mean() - f2.mean())
        se = z.std(ddof=1) / math.sqrt(len(z))
        print(f"{name:28s} E T={ET:.2f} CV^2={cv2:.4f}: 1-rho = {1-zm:.5f} +- {se:.5f} (20 batches x 2e6 steps);"
              f" formula {pred:.5f}; miss {(1-zm)/pred-1:+.3f} [{time.time()-t0:.0f}s]")
        out.append(dict(law=name, ET=ET, cv2=cv2, one_minus_rho=1 - zm, se=se, formula=pred))
    res["J_renewal"] = out


# ------------------------------------------------------------------------------------------ part X: extra remedy checks
def part_X(res):
    print("\n== X. delayed denominator: frozen-p zero vs dynamics; ADOPT order and delayed at smaller eta ==")
    b, b1, b2, lam = 512, 0.9, 0.95, 0.01
    lw = law(lam, b)
    def fdel(lr):
        lna = lr + math.log(lam)
        lnD, lnU = logDU(lna, lam, b, b1, b2, 0.0, 0.04, lw)
        D, U = math.exp(lnD), math.exp(lnU)
        a = math.exp(lna)
        return (1 - b1) * (a - lam) * D / a + b1 * (D - U)
    lr = optimize.brentq(fdel, math.log(0.01), math.log(0.9), xtol=1e-10)
    print(f"delayed denominator, frozen-p zero at (0.9,0.95), lam=0.01, b=512: rho_del = {math.exp(lr):.5f}"
          f" (note: -> 1-beta1 = 0.1 as lam -> 0)")
    out = dict(rho_del_frozen=math.exp(lr))
    seeds = list(range(4))
    for rule, nm in [(1, "ADOPT order"), (2, "delayed")]:
        for eta in [3e-4, 1e-4]:
            steps = int(3e7 if eta == 3e-4 else 6e7)
            t0 = time.time()
            ml, sl, mp, sp = run_dyn(rule, lam, b, b1, b2, eta, steps, int(50 / eta), seeds)
            print(f"{nm:12s} eta={eta:g}: mean ln(p/pi) = {ml:.4f} +- {sl:.4f}, mean p/pi = {mp:.4g} +- {sp:.2g}"
                  f" ({len(seeds)} runs x {steps:.2g}) [{time.time()-t0:.0f}s]")
            out[f"{nm}_eta{eta:g}"] = dict(mean_lnratio=ml, se=sl, mean_ratio=mp, se_ratio=sp, steps=steps)
    # dependence on b at fixed lambda (note: differences exactly proportional to 1/b; rho_8 - rho_inf = 5.18e-3)
    bd = {}
    for bb in [None, 8, 64, 512]:
        bd[str(bb)] = math.exp(zero_lnrho(1.0, bb, 0.0, 0.95))
    for bb in ["8", "64", "512"]:
        d = bd[bb] - bd["None"]
        print(f"(0,0.95) lam=1: rho_b - rho_Poisson at b={bb}: {d:.5g}; b * diff = {int(bb)*d:.5g}")
    out["b_dependence"] = bd
    res["X_remedies_extra"] = out


# ------------------------------------------------------------------------------------------ part P: proved bounds
def part_P(res):
    print("\n== P. two-sided bounds of Theorem rare at the exact zeros of part K (Poisson counts) ==")
    out = []
    for e in res.get("K_constant", []):
        b1, b2, lam, lr = e["b1"], e["b2"], e["lam"], e["lnrho"]
        ell = -math.log(b2)
        lamP, q, mu2 = lam, 1 - math.exp(-lam), lam + lam * lam
        th = ell / (2 * lamP)
        rho2 = math.exp(-lamP) / math.sqrt(b2)
        lna = lr + math.log(lam)
        a = math.exp(lna)
        j = np.arange(0, 400000, dtype=float)
        w = (1 - b1) * b1 ** j if b1 > 0 else (j == 0).astype(float)
        keep = w > 0
        j, w = j[keep], w[keep]
        Ul = q * np.sum(w * np.exp(-lamP * j) / np.sqrt(a * a + (1 - b2) * b2 ** j + b2 ** (j + 1) * mu2))
        lo = 0.5 * math.log(1 - b2) + th * (-lamP + math.log(Ul) - math.log(1 + q / ((rho2 - 1) * math.sqrt(1 - 2 * a))))
        hi = 0.5 * math.log(1 - b2) + th * (lamP + 0.5 * math.log(1 + mu2 / (1 - b2)) + math.log(q * S_of(b1, b2))
                                            - 0.5 * math.log(1 - 2 * a))
        ok = lo <= lna <= hi
        print(f"(b1,b2)=({b1},{b2}) theta={e['theta']:.1f}: ln a = {lna:.4f}, bounds [{lo:.4f}, {hi:.4f}] -> {'holds' if ok else 'VIOLATED'};"
              f" lower/exact = {math.exp(lo-lna):.3g}, upper/exact = {math.exp(hi-lna):.3g}")
        out.append(dict(b1=b1, b2=b2, theta=e["theta"], lna=lna, lo=lo, hi=hi, holds=ok))
    res["P_bounds"] = out


def part_M(res):
    print("\n== M. MC of the identity E(1+V)^-1/2 = (1-kappa/2) E V^-1/2, second seed, larger n ==")
    rng = np.random.default_rng(12345)
    mc = []
    for kap in [0.3, 0.3, 0.5]:
        n = 1000000
        V = np.zeros(n)
        tau = np.zeros(n)
        for _ in range(int(60 / kap) + 40):
            tau += rng.exponential(1.0, n)
            V += np.exp(-kap * tau)
        a1 = V ** -0.5
        a2 = (1 + V) ** -0.5
        r = a2.mean() / a1.mean()
        d = (a2 - r * a1) / a1.mean()
        se = d.std(ddof=1) / math.sqrt(n)
        print(f"kappa={kap}: ratio = {r:.5f} +- {se:.5f} (n={n}); claim {1-kap/2:.5f}; z = {(r-(1-kap/2))/se:+.2f}")
        mc.append(dict(kappa=kap, ratio=r, se=se, n=n))
    res["M_identity_mc"] = mc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="QTEKPDMJSRX")
    args = ap.parse_args()
    res = {}
    if os.path.exists(OUT):
        try:
            res = json.load(open(OUT))
        except Exception:
            res = {}
    for p in args.part.upper():
        t0 = time.time()
        globals()["part_" + p](res)
        print(f"[part {p}: {time.time()-t0:.1f} s]")
        sys.stdout.flush()
        json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
