#!/usr/bin/env python3
"""Agent T5 (Adam study): Adam's stationary mean field for a rare class (hypotheses H8, H11).

Model: one logit, stochastic gradient g = p - K/b, K ~ Bin(b, pi) (or Poisson(lambda) for b = None), lambda = b pi,
a = b p (Adam with eps = 0 sees a - K). Mean field phi(a) = E[m/(sqrt(v) + b eps)] under the stationary law.

Independent evaluator (does NOT import adam/lab/meanfield.py): Laplace representation
1/(sqrt v + e) = int_0^inf k_e(t) exp(-t v) dt, k_e(t) = (pi t)^(-1/2) (1 - sqrt(pi) x erfcx(x)), x = e sqrt(t),
evaluated on a grid in y = ln t whose step divides ln(1/beta2), so that the factor of lag k is the factor of lag 0
shifted by k ln(1/beta2): the products over lags become strided cumulative sums (exact for infinite memory).
Second, independent check: direct simulation of the (m, v) chain with a conditional estimator.

Run from the repository root:  python3 adam/checks/t5_rare.py [--part all|A|...|O] (parts can be combined: --part JL)
Parts M, N, O (editor of the contradiction phase): the ITERATION with a moving logit (numba) and referee checks.
Prints every number used in paper/adam/notes/t5_rare_events.tex and writes adam/results/t5_rare.json.
"""
import argparse, json, math, os, sys, time
import numpy as np
from scipy import special, optimize, integrate, signal

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "adam", "results", "t5_rare.json")
EULER = 0.5772156649015329


# ----------------------------------------------------------------------------------------------- count laws
def count_law(lam, b):
    """(k, P(K=k)) for K ~ Bin(b, lam/b) (b int) or Poisson(lam) (b None); tail below 1e-40 dropped."""
    kmax = int(lam + 14 * math.sqrt(lam) + 40)
    if b is None:
        k = np.arange(kmax + 1, dtype=float)
        logp = -lam + k * math.log(lam) - special.gammaln(k + 1)
    else:
        kmax = min(kmax, b)
        k = np.arange(kmax + 1, dtype=float)
        pi = lam / b
        logp = (special.gammaln(b + 1) - special.gammaln(k + 1) - special.gammaln(b - k + 1)
                + k * math.log(pi) + (b - k) * math.log1p(-pi))
    keep = (logp > -92.0) | (k == 0)
    return k[keep], np.exp(logp[keep])


# ----------------------------------------------------------------------------------------------- evaluator
def kernel_y(y, e):
    """t * k_e(t) at t = exp(y): weight of the integral in y = ln t (for e = 0: pi^(-1/2) exp(y/2))."""
    base = np.exp(0.5 * y) / math.sqrt(math.pi)
    if e == 0.0:
        return base
    x = e * np.exp(0.5 * y)
    f = np.empty_like(x)
    small = x < 1e3
    f[small] = 1.0 - math.sqrt(math.pi) * x[small] * special.erfcx(x[small])
    xs = x[~small]
    f[~small] = 0.5 / xs**2 - 0.75 / xs**4 + 1.875 / xs**6
    return base * f


def mean_field(a, lam, b, b1, b2, eps=0.0, hmax=0.05, which="phi", law=None, shift=0.0):
    """Stationary mean field of Adam on y = a - shift - K (a-units). eps in gradient units (rule sees b*eps).
    which: 'phi' -> E[m/(sqrt v + e)];  'Einv' -> E[1/(sqrt v + e)];  'both' -> (phi, Einv)."""
    k, P = law if law is not None else count_law(lam, b)
    e = 0.0 if eps == 0.0 else eps * (b if b is not None else 1.0)
    ell = math.log(1.0 / b2)
    m = max(1, int(math.ceil(ell / hmax)))
    h = ell / m
    yv = (a - shift) - k                      # values of the gradient (a-units)
    if np.min(np.abs(yv)) < 1e-300:           # an exact integer: move off the atom at g = 0 (measure-zero point)
        yv = yv + 1e-12 * max(1.0, abs(a))
    Eg = float(np.dot(P, yv))
    Eg2 = float(np.dot(P, yv**2))
    g2min = float(np.min(yv**2))
    if g2min <= 0.0:
        raise ValueError("gradient value 0 in the support")
    y_lo = math.log(1e-16 / ((1 - b2) * Eg2))
    y_hi = math.log(80.0 / g2min) + 2.0       # S(y) <= -t * g2min, so exp(S) < exp(-590) beyond
    nblk = int(math.ceil((y_hi - y_lo) / ell)) + 1
    n = nblk * m
    y = y_lo + h * np.arange(n)
    # lag-0 factor c(t) = E exp(-t (1-b2) g^2) and r(t) = E[g exp(.)]/c(t), in log-sum-exp form
    tt = np.exp(y)[:, None] * (1 - b2)
    ex = np.log(P)[None, :] - tt * (yv**2)[None, :]
    mx = ex.max(axis=1, keepdims=True)
    wexp = np.exp(ex - mx)
    sw = wexp.sum(axis=1)
    F = (mx[:, 0] + np.log(sw))                # ln c(t)
    R = (wexp @ yv) / sw                       # a(t)/c(t)
    # S_i = sum_{j>=0} F(y_i - j ell): strided cumulative sum; below the grid F ~ -t (1-b2) Eg2 (geometric tail)
    Fb = F.reshape(nblk, m)
    tail0 = -np.exp(y[:m]) * Eg2 * b2          # sum_{j>=1} -t b2^j (1-b2) Eg2 for the first block
    Sb = np.cumsum(Fb, axis=0) + tail0[None, :]
    S = Sb.reshape(n)
    out = {}
    ker = kernel_y(y, e)
    if which in ("phi", "both"):
        Rb = R.reshape(nblk, m)
        zi = (b1 * Eg) * np.ones((1, m))
        Nb, _ = signal.lfilter([1 - b1], [1.0, -b1], Rb, axis=0, zi=zi)
        N = Nb.reshape(n)
        f = ker * N * np.exp(S)
        val = h * (f.sum() - 0.5 * f[0])
        t0 = math.exp(y_lo)
        val += Eg * (2.0 * math.sqrt(t0 / math.pi) - e * t0)
        out["phi"] = val
    if which in ("Einv", "both"):
        f = ker * np.exp(S)
        val = h * (f.sum() - 0.5 * f[0])
        t0 = math.exp(y_lo)
        val += (2.0 * math.sqrt(t0 / math.pi) - e * t0)
        out["Einv"] = val
    if which == "phi":
        return out["phi"]
    if which == "Einv":
        return out["Einv"]
    return out["phi"], out["Einv"]


def zero_rho(lam, b, b1, b2, eps=0.0, variant="adam", shift=0.0, x_hi=None, tol=1e-10):
    """rho = p_eq/pi = a_eq/lambda, zero of the mean field of a variant, searched in x = ln rho.
    variant: 'adam' (phi), 'delayed' ((1-b1)(a-lam)E[1/sqrt v] + b1 phi)."""
    law = count_law(lam, b)
    Ek = float(np.dot(law[0], law[1]))

    def f(x):
        a = lam * math.exp(x)
        if variant == "adam":
            return mean_field(a, lam, b, b1, b2, eps, law=law, shift=shift)
        ph, ei = mean_field(a, lam, b, b1, b2, eps, which="both", law=law, shift=shift)
        return (1 - b1) * (a - shift - Ek) * ei + b1 * ph

    xh = math.log(1.4537) if x_hi is None else x_hi
    fh = f(xh)
    while fh <= 0:
        xh += 0.5
        fh = f(xh)
    xl = xh - 0.5
    fl = f(xl)
    step = 0.5
    while fl > 0:
        xh, fh = xl, fl
        step = min(step * 2, 40.0)
        xl = xl - step
        fl = f(xl)
    x0 = optimize.brentq(f, xl, xh, xtol=tol, rtol=1e-14, maxiter=200)
    return math.exp(x0), x0


# ----------------------------------------------------------------------------------------------- closed forms
def S_of(b1, b2):
    r = b1 / math.sqrt(b2)
    return (1 - b1) / (math.sqrt(1 - b2) * (1 - r))


def T_of(b1, b2, nmax=200000):
    r = b1 / math.sqrt(b2)
    n = np.arange(1, nmax + 1, dtype=float)
    lb = math.log(b2)
    t1 = (1 + np.exp(n * lb)) ** -0.5 - 1
    with np.errstate(over="ignore"):
        t2 = np.where(n * r > 0, np.exp(n * math.log(r)) if r > 0 else 0.0, 0.0) * ((1 + np.exp(-n * lb)) ** -0.5 - 1)
    return float(t1.sum() + (t2.sum() if r > 0 else 0.0))


def rho_h11(lam, b1, b2):
    ell = math.log(1 / b2)
    th = ell / (2 * lam)
    return math.exp(math.log(math.sqrt(1 - b2) / lam) + th * math.log(lam * S_of(b1, b2)))


def rho_limit(lam, b1, b2):
    ell = math.log(1 / b2)
    return rho_h11(lam, b1, b2) * 0.5 * math.exp(ell * T_of(b1, b2) / 2)


def rho_refined(lam, b1, b2, lamP=None):
    ell = math.log(1 / b2)
    lp = lam if lamP is None else lamP
    s = lp / ell
    S, T = S_of(b1, b2), T_of(b1, b2)
    U0 = (1 - math.exp(-lam)) * S + lam**2 * S * T
    lcD = special.gammaln(0.5 - s) - special.gammaln(0.5) - EULER * s - lam / 2
    return math.exp(math.log(math.sqrt(1 - b2) / lam) + (math.log(U0) - lcD) / (2 * s))


def bounds_proved(lam, b, b1, b2):
    """Two-sided bound of Theorem thm:rare on rho (needs s < 1/2). Returns (lower, upper) for rho."""
    k, P = count_law(lam, b)
    p0 = float(P[0])
    lp = -math.log(p0)
    q = 1 - p0
    mu2 = float(np.dot(P, k**2))
    ell = math.log(1 / b2)
    s = lp / ell
    if s >= 0.5:
        return None
    th = 1 / (2 * s)
    S = S_of(b1, b2)
    rho2 = math.exp(-lp) / math.sqrt(b2)
    # upper bound (fixed point in a through sqrt(1-2a); iterate)
    a_up = 1e-300
    for _ in range(5):
        lu = math.log(math.sqrt(1 - b2)) + th * (lp + 0.5 * math.log(1 + mu2 / (1 - b2)) + math.log(q * S)
                                                 - 0.5 * math.log(1 - 2 * a_up))
        a_up = math.exp(min(lu, -1e-9 + math.log(0.49)))
    # lower bound: U_low evaluated at a_up (U_low decreases in a)
    j = np.arange(0, 200000, dtype=float)
    wj = (1 - b1) * b1**j if b1 > 0 else np.where(j == 0, 1.0, 0.0)
    Ulow = q * float(np.sum(wj * np.exp(-lp * j) / np.sqrt(a_up**2 + (1 - b2) * b2**j + b2**(j + 1) * mu2)))
    ll = math.log(math.sqrt(1 - b2)) + th * (math.log(Ulow) - lp - math.log(1 + q / ((rho2 - 1) * math.sqrt(1 - 2 * a_up))))
    return math.exp(ll) / lam, a_up / lam


# ----------------------------------------------------------------------------------------------- scaling limit
def Ein(s):
    s = np.asarray(s, dtype=float)
    out = np.where(s < 1e-8, s - s**2 / 4, EULER + np.log(np.maximum(s, 1e-300)) + special.exp1(np.maximum(s, 1e-300)))
    return out


def rho_random_scaling(kappa):
    """rho_rand(kappa) = E(1+V)^(-1/2) / E V^(-1/2), E exp(-sV) = exp(-Ein(s)/kappa); 0 for kappa >= 2."""
    if kappa >= 2:
        return 0.0
    num = integrate.quad(lambda u: 2 * math.exp(-u * u - float(Ein(u * u)) / kappa), 0, np.inf, limit=400)[0]
    # denominator: int_0^inf s^-1/2 exp(-Ein(s)/kappa) ds; split, tail analytic with Ein ~ gamma + ln s
    sc = 50.0
    d1 = integrate.quad(lambda u: 2 * math.exp(-float(Ein(u * u)) / kappa), 0, math.sqrt(sc), limit=400)[0]
    p = 0.5 + 1 / kappa  # tail int_sc^inf s^-p e^{-(gamma + E1(s))/kappa} ds, E1(sc) ~ 1e-23
    d2 = math.exp(-EULER / kappa) * sc ** (1 - p) / (p - 1)
    return num / (d1 + d2)


def rho_periodic(kappa):
    return kappa / (2 * (math.exp(kappa / 2) - 1))


# ----------------------------------------------------------------------------------------------- direct simulation
def simulate_phi(a, lam, b, b1, b2, chains=4000, steps=20000, burn=None, seed=0):
    """Direct simulation of the (m, v) chain at frozen a (a-units, eps = 0); conditional estimator: at every step the
    exact average over the current count K of m_t/sqrt(v_t) given (m_{t-1}, v_{t-1}). Returns (mean, stderr)."""
    rng = np.random.default_rng(seed)
    k, P = count_law(lam, b)
    yv = a - k
    if burn is None:
        burn = int(30 / (1 - b2) + 30 / lam)
    m = np.full(chains, a - lam)
    v = np.full(chains, (a - lam) ** 2 + lam)
    acc = np.zeros(chains)
    cnt = 0
    for t in range(burn + steps):
        if t >= burn:
            mm = b1 * m[:, None] + (1 - b1) * yv[None, :]
            vv = b2 * v[:, None] + (1 - b2) * (yv**2)[None, :]
            acc += (mm / np.sqrt(vv)) @ P
            cnt += 1
        K = rng.binomial(b, lam / b, size=chains) if b is not None else rng.poisson(lam, size=chains)
        g = a - K
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
    per = acc / cnt
    return float(per.mean()), float(per.std(ddof=1) / math.sqrt(chains))


# ----------------------------------------------------------------------------------------------- parts
N1_REF = {  # values copied from paper/adam/notes/n1_numerics.md, section 2.1 ("exact b=8" and "exact b=512")
    ("0.0,0.95", 0.05, 8): 0.5406, ("0.0,0.95", 0.02, 8): 0.1181, ("0.0,0.95", 0.01, 8): 2.392e-03,
    ("0.0,0.95", 0.003, 8): 2.857e-15, ("0.0,0.95", 0.001, 8): 5.083e-59, ("0.0,0.95", 0.001, 512): 5.032e-59,
    ("0.9,0.95", 0.02, 8): 0.1554, ("0.9,0.95", 0.001, 8): 4.143e-56, ("0.9,0.99", 0.005, 8): 0.1857,
    ("0.95,0.95", 0.003, 8): 5.611e-13, ("0.9,0.999", 0.001, 512): 0.5072, ("0.0,0.99", 0.1, 512): 0.9514,
    ("0.9,0.99", 1.0, 512): 0.9956,
}


def part_A(res):
    print("\n== A. independent quadrature vs N1's exact zeros ==")
    rows = []
    for (bb, lam, b), ref in N1_REF.items():
        b1, b2 = map(float, bb.split(","))
        t0 = time.time()
        rho, _ = zero_rho(lam, b, b1, b2)
        rows.append(dict(b1=b1, b2=b2, lam=lam, b=b, rho_T5=rho, rho_N1=ref, ratio=rho / ref,
                         dln=math.log(rho) - math.log(ref)))
        print(f"(b1,b2)=({b1},{b2}) lam={lam:<6} b={b:<4} T5 {rho:.6e}  N1 {ref:.4e}  ratio {rho/ref:.5f}"
              f"  ({time.time()-t0:.1f}s)")
    res["A_vs_N1"] = rows


def part_B(res):
    print("\n== B. direct simulation of the (m, v) chain at the T5 zero and at 0.5x, 2x ==")
    rows = []
    cases = [(0.0, 0.95, 0.05, 8, 11), (0.0, 0.95, 0.02, 8, 12), (0.9, 0.95, 0.02, 8, 13), (0.9, 0.99, 0.05, 8, 14)]
    for b1, b2, lam, b, seed in cases:
        rho, _ = zero_rho(lam, b, b1, b2)
        for fac in (0.5, 1.0, 2.0):
            a = lam * rho * fac
            ex = mean_field(a, lam, b, b1, b2)
            mc, se = simulate_phi(a, lam, b, b1, b2, chains=4000, steps=12000, seed=seed * 10 + int(fac * 2))
            z = (mc - ex) / se
            rows.append(dict(b1=b1, b2=b2, lam=lam, b=b, rho=rho, fac=fac, phi_quad=ex, phi_mc=mc, se=se, z=z))
            print(f"({b1},{b2}) lam={lam} b={b} rho={rho:.5f} p/p_eq={fac}: quad {ex:+.6f}  MC {mc:+.6f} +- {se:.6f}"
                  f"  z={z:+.2f}")
    res["B_mc"] = rows


PAIRS = [(0.0, 0.95), (0.0, 0.99), (0.9, 0.95), (0.9, 0.99), (0.95, 0.95), (0.9, 0.999)]


def part_C(res):
    print("\n== C. rare regime: exact zero (Poisson, b = None) vs closed forms and proved bounds ==")
    rows = []
    for b1, b2 in PAIRS:
        ell = math.log(1 / b2)
        S, T = S_of(b1, b2), T_of(b1, b2)
        Kinf = 0.5 * math.exp(ell * T / 2)
        print(f"({b1},{b2}): S={S:.5f} T={T:.5f} K_inf={Kinf:.5f} (H11/limit = {1/Kinf:.3f})")
        for lam in (0.02, 0.01, 0.005, 0.003, 0.002, 0.001, 0.0005):
            if lam >= ell / 2:
                continue
            rho, x = zero_rho(lam, None, b1, b2)
            h11, lim, ref = rho_h11(lam, b1, b2), rho_limit(lam, b1, b2), rho_refined(lam, b1, b2)
            bd = bounds_proved(lam, None, b1, b2)
            ok = bd is not None and bd[0] <= rho <= bd[1]
            th = ell / (2 * lam)
            rows.append(dict(b1=b1, b2=b2, lam=lam, theta=th, rho=rho, ln_rho=x, h11=h11, limit=lim, refined=ref,
                             lower=bd[0] if bd else None, upper=bd[1] if bd else None, inside=ok,
                             lam_ln_rho=lam * x))
            print(f"  lam={lam:<7} theta={th:6.2f} rho={rho:.4e} | H11/rho={h11/rho:.3f} limit/rho={lim/rho:.3f}"
                  f" refined/rho={ref/rho:.3f} | bounds/rho [{bd[0]/rho:.3g}, {bd[1]/rho:.3g}] inside={ok}"
                  f" | lam ln rho={lam*x:.4f}")
        res.setdefault("C_constants", []).append(dict(b1=b1, b2=b2, S=S, T=T, K_inf=Kinf))
    res["C_rare"] = rows


def part_D(res):
    print("\n== D. scaling limit lambda -> 0, beta2 -> 1, kappa fixed: random vs periodic ==")
    rows = []
    for kap in (0.05, 0.1, 0.2, 0.5, 1.0, 1.5, 1.8, 1.9, 1.95, 2.5, 5.0):
        rr, rp = rho_random_scaling(kap), rho_periodic(kap)
        rows.append(dict(kappa=kap, rho_rand=rr, rho_per=rp,
                         slope_rand=(1 - rr) / kap, slope_per=(1 - rp) / kap))
        print(f"kappa={kap:<5} rho_rand={rr:.5f} rho_per={rp:.5f}  (1-rho)/kappa: {(1-rr)/kap:.4f} {(1-rp)/kap:.4f}")
    # thresholds of the scaling function
    thr = {}
    for target in (0.9, 0.5, 0.1):
        kr = optimize.brentq(lambda k: rho_random_scaling(k) - target, 1e-3, 1.999999)
        kp = optimize.brentq(lambda k: rho_periodic(k) - target, 1e-3, 100)
        thr[str(target)] = dict(kappa_rand=kr, kappa_per=kp, lam_over_1mb2_rand=1 / kr, lam_over_1mb2_per=1 / kp)
        print(f"rho={target}: kappa_rand={kr:.4f} (lambda = {1/kr:.3f} (1-b2));  kappa_per={kp:.4f}"
              f" (lambda = {1/kp:.3f} (1-b2))")
    # finite-beta2 check: exact zeros (Poisson) at kappa fixed, beta2 -> 1, beta1 = 0 and 0.9
    chk = []
    for b1 in (0.0, 0.9):
        for b2 in (0.99, 0.999, 0.9999):
            for kap in (0.5, 1.0, 1.5):
                lam = (1 - b2) / kap
                rho, _ = zero_rho(lam, None, b1, b2)
                chk.append(dict(b1=b1, b2=b2, kappa=kap, lam=lam, rho=rho, rho_rand=rho_random_scaling(kap)))
                print(f"  b1={b1} b2={b2} kappa={kap}: exact rho={rho:.5f}  scaling {rho_random_scaling(kap):.5f}")
    res["D_scaling"] = dict(rows=rows, thresholds=thr, finite_b2=chk)


def part_E(res):
    print("\n== E. eps > 0: floor b eps S_eps (b = 512 and 8, eps in gradient units) ==")
    rows = []
    for b1, b2 in [(0.9, 0.95), (0.9, 0.99), (0.0, 0.95)]:
        for b, eps in [(512, 1e-8), (8, 1e-6), (512, 1e-6)]:
            e = b * eps
            j = np.arange(0, 400000, dtype=float)
            wj = (1 - b1) * b1**j if b1 > 0 else np.where(j == 0, 1.0, 0.0)
            Se = float(np.sum(wj / (np.sqrt((1 - b2) * b2**j) + e)))
            Je = math.log((1 - b2) / e**2) / math.log(1 / b2)
            for lam in (1e-3, 1e-4, 1e-5):
                rho, _ = zero_rho(lam, b, b1, b2, eps=eps)
                rows.append(dict(b1=b1, b2=b2, b=b, eps=eps, lam=lam, rho=rho, floor=e * Se,
                                 renewal=e * Se * math.exp(lam * Je), lamJ=lam * Je))
                print(f"({b1},{b2}) b={b} eps={eps:g} lam={lam:g}: rho={rho:.4e} floor b eps S_eps={e*Se:.4e}"
                      f" ratio={rho/(e*Se):.4f}  renewal law ratio={rho/(e*Se*math.exp(lam*Je)):.4f} (lam J={lam*Je:.3f})")
    res["E_eps"] = rows


def part_F(res):
    print("\n== F. remedies: delayed denominator m_t/sqrt(v_{t-1}), offset g - C(1-2p)/b ==")
    rows = []
    for b1, b2 in [(0.9, 0.95), (0.9, 0.99), (0.9, 0.999)]:
        for lam in (5.0, 1.0, 0.2, 0.05, 0.01, 0.003, 0.001):
            ra, _ = zero_rho(lam, None, b1, b2)
            rd, _ = zero_rho(lam, None, b1, b2, variant="delayed")
            rows.append(dict(b1=b1, b2=b2, lam=lam, rho_adam=ra, rho_delayed=rd,
                             ratio_bias=(1 - rd) / (1 - ra) if ra < 1 else None))
            print(f"({b1},{b2}) lam={lam}: Adam rho={ra:.5g}  delayed rho={rd:.5g}  bias ratio {(1-rd)/(1-ra):.4f}")
    # offset correction: C from T2's table (paper/adam/notes/t2_first_order_law.tex, Section Consequences)
    C_T2 = {(0.9, 0.999): 4.93836e-4, (0.9, 0.99): 4.44979e-3, (0.9, 0.95): 1.54646e-2, (0.95, 0.95): 1.16801e-2}
    off = []
    for (b1, b2), C in C_T2.items():
        for lam in (5.0, 2.0, 1.0, 0.5, 0.2, 0.05, 0.01):
            ra, _ = zero_rho(lam, None, b1, b2)
            # Poisson limit: corrected gradient a - C - K (the factor 1 - 2p/b -> 1); zero a_c = a_adam(shifted) + C
            rc, _ = zero_rho(lam, None, b1, b2, shift=C)
            off.append(dict(b1=b1, b2=b2, lam=lam, C=C, rho_adam=ra, rho_offset=rc,
                            lam2_err_adam=lam**2 * (1 - ra), lam2_err_offset=lam**2 * (1 - rc)))
            print(f"offset ({b1},{b2}) lam={lam}: Adam 1-rho={1-ra:+.3e}  corrected 1-rho={1-rc:+.3e}")
    res["F_remedies"] = dict(delayed=rows, offset=off)


def part_G(res):
    print("\n== G. language-model table: p_eq/pi, b = 512, eps = 0 and eps = 1e-8 (gradient units) ==")
    lams = [10, 5, 2, 1, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001]
    tab = []
    pairs = [(0.9, 0.999), (0.9, 0.99), (0.9, 0.95), (0.95, 0.95)]
    for b1, b2 in pairs:
        line0, line1 = [], []
        for lam in lams:
            r0, _ = zero_rho(lam, 512, b1, b2)
            r1, _ = zero_rho(lam, 512, b1, b2, eps=1e-8)
            line0.append(r0)
            line1.append(r1)
        tab.append(dict(b1=b1, b2=b2, lams=lams, rho_eps0=line0, rho_eps1e8=line1))
        print(f"({b1},{b2}) eps=0   : " + " ".join(f"{x:.3g}" for x in line0))
        print(f"({b1},{b2}) eps=1e-8: " + " ".join(f"{x:.3g}" for x in line1))
    thr = []
    for b1, b2 in pairs:
        row = dict(b1=b1, b2=b2)
        for target in (0.9, 0.5, 0.1):
            f = lambda ll: math.log(zero_rho(math.exp(ll), 512, b1, b2)[0]) - math.log(target)
            lo, hi = math.log(0.2 * (1 - b2)), math.log(20.0)   # rho(lo) ~ 1e-3: no underflow of a^2
            ll = optimize.brentq(f, lo, hi, xtol=1e-4)
            row[str(target)] = math.exp(ll)
            row["mult_" + str(target)] = math.exp(ll) / (1 - b2)
        thr.append(row)
        print(f"({b1},{b2}): underestimate > 10% below lambda={row['0.9']:.4g} ({row['mult_0.9']:.3f}(1-b2)),"
              f" > 50% below {row['0.5']:.4g} ({row['mult_0.5']:.3f}(1-b2)), > 90% below {row['0.1']:.4g}"
              f" ({row['mult_0.1']:.3f}(1-b2))")
    res["G_table"] = dict(table=tab, thresholds=thr)


def part_H(res):
    print("\n== H. item (1): dependence on b at fixed lambda (binomial b vs Poisson) ==")
    rows = []
    for b1, b2, lam in [(0.0, 0.95, 1.0), (0.9, 0.99, 1.0), (0.0, 0.95, 0.05), (0.0, 0.95, 0.003), (0.0, 0.95, 0.001),
                        (0.9, 0.95, 0.001)]:
        rp, xp = zero_rho(lam, None, b1, b2)
        ell = math.log(1 / b2)
        for b in (8, 64, 512, 4096):
            rb, xb = zero_rho(lam, b, b1, b2)
            pi = lam / b
            lamP = -b * math.log1p(-pi)
            # predictions: frequent regime d rho = 2 pi C/lambda = 2C/b (C ~ lambda (1 - rho_Poisson));
            # rare regime d ln rho = (theta(lamP) - theta(lam)) ln(lam S) with theta = ell/(2 lam)
            pred_freq = 2 * lam * (1 - rp) / b
            pred_rare = (ell / (2 * lamP) - ell / (2 * lam)) * math.log(lam * S_of(b1, b2)) if lam < ell / 2 else None
            rows.append(dict(b1=b1, b2=b2, lam=lam, b=b, rho_b=rb, rho_poisson=rp, d_rho=rb - rp, d_ln_rho=xb - xp,
                             pred_d_rho_frequent=pred_freq, pred_d_ln_rho_rare=pred_rare))
            print(f"({b1},{b2}) lam={lam} b={b}: rho_b={rb:.6g} rho_Poi={rp:.6g}  d rho={rb-rp:+.3e} (freq. pred {pred_freq:+.3e})"
                  f"  d ln rho={xb-xp:+.4e}" + (f" (rare pred {pred_rare:+.4e})" if pred_rare is not None else ""))
    res["H_b_dependence"] = rows


def simulate_adabelief(a, lam, b1, b2, chains=4000, steps=20000, burn=None, seed=0):
    """Direct simulation of the AdaBelief-type chain at frozen a (Poisson counts, eps = 0):
    m_t = b1 m + (1-b1) g_t, s_t = b2 s + (1-b2) (g_t - m_t)^2, step m_t/sqrt(s_t); conditional estimator over K_t."""
    rng = np.random.default_rng(seed)
    k, P = count_law(lam, None)
    yv = a - k
    if burn is None:
        burn = int(30 / (1 - b2) + 30 / lam)
    m = np.full(chains, a - lam)
    s = np.full(chains, lam * b1 * b1)
    acc = np.zeros(chains)
    cnt = 0
    for t in range(burn + steps):
        if t >= burn:
            mm = b1 * m[:, None] + (1 - b1) * yv[None, :]
            ss = b2 * s[:, None] + (1 - b2) * (yv[None, :] - mm) ** 2
            acc += (mm / np.sqrt(ss)) @ P
            cnt += 1
        g = a - rng.poisson(lam, size=chains)
        m = b1 * m + (1 - b1) * g
        s = b2 * s + (1 - b2) * (g - m) ** 2
    per = acc / cnt
    return float(per.mean()), float(per.std(ddof=1) / math.sqrt(chains))


def part_I(res):
    print("\n== I. AdaBelief-type centred second moment, frequent regime (Poisson, lambda = 1): zero by interpolation ==")
    rows = []
    for b1, b2, seed in [(0.9, 0.99, 31), (0.9, 0.95, 32)]:
        lam = 1.0
        ra, _ = zero_rho(lam, None, b1, b2)
        c = (1 - b1) * (1 - b2) / (1 - b1 * b2)
        cab = b1**2 * c + c * (1 - b1) ** 2 * b1**3 / (1 - b1**3)
        pred_ratio = cab * (1 + b1) / (2 * b1**2 * c)
        pts = []
        for rho in (1.0, 1.0 - 4 * (1 - ra)):
            mc, se = simulate_adabelief(lam * rho, lam, b1, b2, seed=seed + int(rho * 1000))
            pts.append((rho, mc, se))
        (r1, f1, e1), (r2, f2, e2) = pts
        rz = r1 - f1 * (r1 - r2) / (f1 - f2)
        dz = abs((r1 - r2) / (f1 - f2)) * e1
        rows.append(dict(b1=b1, b2=b2, lam=lam, rho_adam=ra, rho_adabelief=rz, se_rho=dz, pts=pts,
                         pred_ratio_firstorder=pred_ratio, measured_ratio=(1 - rz) / (1 - ra)))
        print(f"({b1},{b2}) lam=1: Adam 1-rho={1-ra:.5f}; AdaBelief 1-rho={1-rz:.5f} +- {dz:.5f} "
              f"(ratio {(1-rz)/(1-ra):.3f}; first-order prediction vs the c-law {pred_ratio:.3f}); points {pts}")
    res["I_adabelief"] = rows


def simulate_renewal(a, b2, law, chains=4000, steps=20000, burn=6000, seed=0):
    """Adam with beta1 = 0 (step g_t/sqrt(v_t)) at frozen a (a-units), one occurrence at a time, occurrences forming a
    discrete-time renewal process with inter-arrival law `law` = (values, probabilities). Direct estimator of E[g/sqrt v]."""
    rng = np.random.default_rng(seed)
    vals, probs = np.asarray(law[0]), np.asarray(law[1], dtype=float)
    cnt = rng.integers(0, int(vals.max()), size=chains)
    v = np.full(chains, 0.01)
    acc = np.zeros(chains)
    for t in range(burn + steps):
        arr = cnt == 0
        g = a - arr
        v = b2 * v + (1 - b2) * g * g
        if t >= burn:
            acc += g / np.sqrt(v)
        newT = rng.choice(vals, size=chains, p=probs)
        cnt = np.where(arr, newT - 1, cnt - 1)
    per = acc / steps
    return float(per.mean()), float(per.std(ddof=1) / math.sqrt(chains))


def part_J(res):
    print("\n== J. which property of the arrivals sets the constant: renewal arrivals, beta1 = 0, lambda = 0.01, "
          "beta2 = 0.998 (kappa = 0.2) ==")
    lam, b2 = 0.01, 0.998
    kap = (1 - b2) / lam
    N = int(round(1 / lam))
    geo_vals = np.arange(1, 4001)
    geo_p = lam * (1 - lam) ** (geo_vals - 1)
    geo_p = geo_p / geo_p.sum()
    L = 403
    pb = 99.0 / (L - 1)
    laws = {"periodic": ([N], [1.0]), "geometric": (geo_vals, geo_p), "bursty": ([1, L], [1 - pb, pb])}
    rows = []
    for name, law in laws.items():
        vals, probs = np.asarray(law[0], dtype=float), np.asarray(law[1], dtype=float)
        ET, ET2 = float(np.dot(vals, probs)), float(np.dot(vals**2, probs))
        cv2 = ET2 / ET**2 - 1
        excess = (ET2 - ET) / (2 * ET**2)          # lambda^2 E[T(T-1)]/2 with lambda = 1/E T
        pred = kap * excess / 2                     # first-order 1 - rho = (kappa/2) * excess
        pts = []
        for i, rho in enumerate((1.0, 0.8)):
            f, se = simulate_renewal(lam * rho, b2, law, seed=900 + 10 * len(rows) + i)
            pts.append((rho, f, se))
        (r1, f1, e1), (r2, f2, e2) = pts
        rz = r1 - f1 * (r1 - r2) / (f1 - f2)
        dz = math.hypot(e1, e2 * abs(f1 / (f1 - f2))) * abs((r1 - r2) / (f1 - f2))
        rows.append(dict(law=name, ET=ET, CV2=cv2, excess=excess, pred_1mrho=pred, rho_mc=rz, se=dz, pts=pts))
        print(f"{name:9s}: E T={ET:.2f} CV^2={cv2:.3f} excess={excess:.3f}  predicted 1-rho={pred:.4f}  "
              f"simulated 1-rho={1-rz:.4f} +- {dz:.4f}")
    # the bursty law at smaller kappa (memory 1/(1-beta2) = 1000 and 2000 steps against long gaps of 403 steps):
    # the first-order formula is a long-memory limit, so its relative miss should shrink if it is a higher-order effect
    vals, probs = np.asarray(laws["bursty"][0], dtype=float), np.asarray(laws["bursty"][1], dtype=float)
    ET, ET2 = float(np.dot(vals, probs)), float(np.dot(vals**2, probs))
    excess = (ET2 - ET) / (2 * ET**2)
    for b2x, steps, burn in ((0.999, 60000, 10000), (0.9995, 60000, 16000)):
        kx = (1 - b2x) / lam
        pred = kx * excess / 2
        pts = []
        for i, rho in enumerate((1.0, 0.8)):
            f, se = simulate_renewal(lam * rho, b2x, laws["bursty"], steps=steps, burn=burn,
                                     seed=900 + 10 * len(rows) + i)
            pts.append((rho, f, se))
        (r1, f1, e1), (r2, f2, e2) = pts
        rz = r1 - f1 * (r1 - r2) / (f1 - f2)
        dz = math.hypot(e1, e2 * abs(f1 / (f1 - f2))) * abs((r1 - r2) / (f1 - f2))
        rows.append(dict(law="bursty", beta2=b2x, kappa=kx, ET=ET, CV2=ET2 / ET**2 - 1, excess=excess,
                         pred_1mrho=pred, rho_mc=rz, se=dz, pts=pts))
        print(f"bursty, beta2={b2x} (kappa={kx:.2f}): predicted 1-rho={pred:.4f}  simulated 1-rho={1-rz:.4f} +- {dz:.4f}"
              f"  (simulated/predicted = {(1-rz)/pred:.3f})")
    res["J_renewal"] = rows


def part_K(res):
    print("\n== K. derived numbers quoted in the note (Kar comparison, Zipf masses, LM examples, half points) ==")
    out = {}
    N = np.unique(np.round(np.geomspace(3, 1000, 30)).astype(int))
    k = N * 0.01
    sel = k < 1
    dev = float(np.mean(np.log(1 - k[sel] / 2) - np.log(k[sel] / (2 * (np.exp(k[sel] / 2) - 1)))))
    out["kar_mean_dev_kappa_lt_1"] = dev
    print(f"mean of ln(1-kappa/2) - ln rho_per over log-spaced N in [3,1000] with kappa = N/100 < 1 "
          f"({int(sel.sum())} values): {dev:.4f}")
    i = np.arange(1, 5001)
    q = i**-1.2
    q /= q.sum()
    for b2, B in [(0.95, 500), (0.99, 100), (0.999, 100)]:
        kap = (1 - b2) / (q * B)
        m1, m2 = float(q[kap > 1].sum()), float(q[kap > 2].sum())
        out[f"zipf_mass_{b2}_{B}"] = dict(kappa_gt_1=m1, kappa_gt_2=m2)
        print(f"Zipf(1.2), V=5000, (b2,B)=({b2},{B}): mass of tokens with kappa>1: {m1:.3f}, kappa>2: {m2:.3f}")
    if "G_table" in res:
        for t in res["G_table"]["thresholds"]:
            b2 = t["b2"]
            print(f"({t['b1']},{b2}): kappa_1/2 = {1/t['mult_0.5']:.3f};  with b = 1e6 tokens per batch: "
                  f"pi_10% = {t['0.9']/1e6:.2e}, pi_50% = {t['0.5']/1e6:.2e}, pi_90% = {t['0.1']/1e6:.2e}")
    for b1, b2 in [(0.9, 0.95), (0.9, 0.99), (0.9, 0.999), (0.95, 0.95)]:
        e = 512 * 1e-8
        j = np.arange(0, 400000, dtype=float)
        Se = float(np.sum((1 - b1) * b1**j / (np.sqrt((1 - b2) * b2**j) + e)))
        out[f"floor_{b1}_{b2}_b512_eps1e-8"] = e * Se
        print(f"floor b eps S_eps, b = 512, eps = 1e-8, ({b1},{b2}): {e*Se:.3e}")
    res["K_quoted"] = out


def part_L(res):
    """Calibration of part J: geometric gaps with one occurrence each are i.i.d. Bernoulli(lambda) counts, i.e.
    binomial counts with b = 1, so the quadrature gives the exact zero and the exact phi at the two simulated points."""
    print("\n== L. calibration of part J: geometric gaps = binomial counts with b = 1, beta1 = 0, beta2 = 0.998 ==")
    lam, b2 = 0.01, 0.998
    r, _ = zero_rho(lam, 1, 0.0, b2)
    f1 = mean_field(lam, lam, 1, 0.0, b2)
    f2 = mean_field(0.8 * lam, lam, 1, 0.0, b2)
    rl = 1 - 0.2 * f1 / (f1 - f2)
    print(f"exact zero 1-rho = {1-r:.5f}; linear interpolation between rho = 1 and 0.8: 1-rho = {1-rl:.5f}; "
          f"phi(rho=1) = {f1:.6g}, phi(rho=0.8) = {f2:.6g} (compare with part J, geometric)")
    res["L_J_calibration"] = dict(lam=lam, b2=b2, one_minus_rho_exact=1 - r, one_minus_rho_interp=1 - rl,
                                  phi_rho1=f1, phi_rho08=f2)


# ----------------------------------------------------------------------------------------------- parts M, N, O
# Added by the editor of the contradiction phase (2026-12-22): the ITERATION (moving logit), not the frozen-p field.
def _jit():
    import numba
    return numba.njit(cache=False)


def _make_dyn():
    njit = _jit()

    @njit
    def dyn(rule, b1, b2, lam, b, eta, steps, p0, seed, eps_in, eps_out, ncheck):
        """One logistic logit z, p = 1/(1+exp(-z)), g = p - K/b, K ~ Bin(b, lam/b), z <- z - eta * step.
        rule 0 Adam m/(sqrt v + eps_out); 1 ADOPT order (m of g/sqrt(v_prev)); 2 delayed m/sqrt(v_prev);
        3 AMSGrad m/sqrt(max v); 4 centred second moment s = b2 s + (1-b2)(g-m)^2 + eps_in, m/(sqrt s + eps_out).
        Returns (mean ln(p/pi), mean p/pi) over the second half, and ln(p/pi) at ncheck log-spaced checkpoints."""
        np.random.seed(seed)
        pi = lam / b
        z = math.log(p0 / (1.0 - p0))
        m = 0.0
        v = pi * (1.0 - pi) / b + (p0 - pi) ** 2
        vh = v
        s = v
        acc_l = 0.0
        acc_p = 0.0
        nacc = 0
        half = steps // 2
        chk = np.zeros(ncheck)
        nextc = 0
        cstep = np.zeros(ncheck, np.int64)
        for i in range(ncheck):
            cstep[i] = int(steps ** ((i + 1.0) / ncheck))
        for t in range(steps):
            p = 1.0 / (1.0 + math.exp(-z))
            K = np.random.binomial(b, pi)
            g = p - K / b
            if rule == 0:
                m = b1 * m + (1 - b1) * g
                v = b2 * v + (1 - b2) * g * g
                st = m / (math.sqrt(v) + eps_out)
            elif rule == 1:
                m = b1 * m + (1 - b1) * g / math.sqrt(v)
                v = b2 * v + (1 - b2) * g * g
                st = m
            elif rule == 2:
                m = b1 * m + (1 - b1) * g
                st = m / math.sqrt(v)
                v = b2 * v + (1 - b2) * g * g
            elif rule == 3:
                m = b1 * m + (1 - b1) * g
                v = b2 * v + (1 - b2) * g * g
                if v > vh:
                    vh = v
                st = m / math.sqrt(vh)
            else:
                m = b1 * m + (1 - b1) * g
                s = b2 * s + (1 - b2) * (g - m) ** 2 + eps_in
                st = m / (math.sqrt(s) + eps_out)
            z -= eta * st
            if z < -700.0:
                z = -700.0
            if z > 700.0:
                z = 700.0
            if t >= half:
                if z > 0.0:
                    acc_l += -math.log(1.0 + math.exp(-z)) - math.log(pi)
                else:
                    acc_l += z - math.log(1.0 + math.exp(z)) - math.log(pi)
                acc_p += 1.0 / (1.0 + math.exp(-z)) / pi
                nacc += 1
            while nextc < ncheck and t + 1 >= cstep[nextc]:
                if z > 0.0:
                    chk[nextc] = -math.log(1.0 + math.exp(-z)) - math.log(pi)
                else:
                    chk[nextc] = z - math.log(1.0 + math.exp(z)) - math.log(pi)
                nextc += 1
        return acc_l / nacc, acc_p / nacc, chk, cstep

    return dyn


def _make_softmax():
    njit = _jit()

    @njit
    def soft(pi, b, b1, b2, eta, steps, seed):
        """Adam (eps = 0) on all V logits of a softmax, multinomial counts of b draws, start p = pi.
        Returns time averages over the second half of p_i/pi_i and ln(p_i/pi_i), and the drift of the mean logit."""
        np.random.seed(seed)
        V = pi.shape[0]
        cum = np.cumsum(pi)
        z = np.log(pi)
        m = np.zeros(V)
        v = pi * (1 - pi) / b
        accp = np.zeros(V)
        accl = np.zeros(V)
        half = steps // 2
        zbar_half = 0.0
        cnt = np.zeros(V)
        for t in range(steps):
            zmax = z.max()
            e = np.exp(z - zmax)
            p = e / e.sum()
            cnt[:] = 0.0
            for i in range(b):
                j = np.searchsorted(cum, np.random.random())
                if j >= V:
                    j = V - 1
                cnt[j] += 1.0
            g = p - cnt / b
            m = b1 * m + (1 - b1) * g
            v = b2 * v + (1 - b2) * g * g
            z = z - eta * m / np.sqrt(v)
            if t == half:
                zbar_half = z.mean()
            if t >= half:
                accp += p / pi
                accl += np.log(p / pi)
        n = steps - half
        drift = -(z.mean() - zbar_half) / (eta * (steps - 1 - half))
        return accp / n, accl / n, drift

    return soft


def part_M(res):
    """Iteration of one logistic logit: Adam and the remedies at three learning rates (start p = pi), then far starts."""
    print("\n== M. ITERATION, one logistic logit, b = 512, (0.9, 0.95), lambda = 0.01, eps = 0, start p = pi ==")
    dyn = _make_dyn()
    b1, b2, lam, b = 0.9, 0.95, 0.01, 512
    names = {0: "adam", 1: "adopt_order", 2: "delayed", 3: "amsgrad", 4: "centred_eps_free", 5: "adabelief_published"}
    zero_adam, _ = zero_rho(lam, b, b1, b2)
    zero_del, _ = zero_rho(lam, b, b1, b2, variant="delayed")
    print(f"frozen-p zeros: Adam {zero_adam:.5g} (ln {math.log(zero_adam):.4f}), delayed {zero_del:.5g} "
          f"(ln {math.log(zero_del):.4f})")
    out = dict(setting=dict(b1=b1, b2=b2, lam=lam, b=b), zero_adam=zero_adam, zero_delayed=zero_del, rows=[])
    nch = 8
    for eta, steps in ((1e-2, 4000000), (1e-3, 4000000), (1e-4, 12000000)):
        for code in (0, 1, 2, 3, 4, 5):
            rule = 4 if code == 5 else code
            ei = 1e-8 if code == 5 else 0.0
            eo = 1e-8 if code == 5 else 0.0
            L, P = [], []
            for c in range(nch):
                l_, p_, _, _ = dyn(rule, b1, b2, lam, b, eta, steps, lam / b, 1000 + c, ei, eo, 4)
                L.append(l_)
                P.append(p_)
            L, P = np.array(L), np.array(P)
            row = dict(rule=names[code], eta=eta, steps=steps, chains=nch, mean_ln=float(L.mean()),
                       se_ln=float(L.std(ddof=1) / math.sqrt(nch)), mean_ratio=float(P.mean()),
                       se_ratio=float(P.std(ddof=1) / math.sqrt(nch)))
            out["rows"].append(row)
            print(f"eta = {eta:g}  {names[code]:20s} mean ln(p/pi) = {row['mean_ln']:+.4f} +- {row['se_ln']:.4f}   "
                  f"mean p/pi = {row['mean_ratio']:.4g} +- {row['se_ratio']:.2g}")
    print("-- far start p0 = 0.5, (0.9, 0.99), lambda = 0.005, eta = 1e-3: ln(p/pi) at checkpoints, mean of 4 chains")
    b1, b2, lam = 0.9, 0.99, 0.005
    far = dict(setting=dict(b1=b1, b2=b2, lam=lam, b=b, eta=1e-3, p0=0.5), rows=[])
    za, _ = zero_rho(lam, b, b1, b2)
    far["zero_adam_ln"] = math.log(za)
    for code in (0, 1, 3):
        tr = []
        for c in range(4):
            _, _, chk, cstep = dyn(code, b1, b2, lam, b, 1e-3, 3000000, 0.5, 2000 + c, 0.0, 0.0, 6)
            tr.append(chk)
        tr = np.array(tr).mean(axis=0)
        far["rows"].append(dict(rule=names[code], steps=[int(x) for x in cstep], ln_ratio=[float(x) for x in tr]))
        print(f"{names[code]:12s} " + "  ".join(f"{int(s_)}: {x:+.2f}" for s_, x in zip(cstep, tr)))
    print(f"(Adam's frozen-p zero: ln rho = {far['zero_adam_ln']:.3f})")
    out["far_start"] = far
    res["M_iteration"] = out


def part_N(res):
    """Exact evaluations asked by the referees (findings A4, A6, A7, A13 and the renewal scaling function)."""
    out = {}
    print("\n== N1. zeros near kappa = 2 (Poisson, beta1 = 0): rho at beta2 = 0.99, 0.999, 0.9999; limit (1-kappa/2)+ ==")
    rows = []
    for kap in (1.0, 1.5, 1.8, 2.0, 2.5):
        r = [zero_rho((1 - b2) / kap, None, 0.0, b2)[0] for b2 in (0.99, 0.999, 0.9999)]
        lim = max(0.0, 1 - kap / 2)
        ex = [math.log((r[i] - lim) / (r[i + 1] - lim)) / math.log(10.0) for i in range(2)]
        rows.append(dict(kappa=kap, rho=r, limit=lim, local_exponent_in_lambda=ex))
        print(f"kappa = {kap}: rho = {r[0]:.4f}, {r[1]:.4f}, {r[2]:.4f}  limit {lim:.3f}  local exponents of "
              f"rho - limit in lambda: {ex[0]:.3f}, {ex[1]:.3f}")
    out["near_kappa_2"] = rows
    print("== N2. binomial against Poisson in the rare regime, (0, 0.95): ln rho_b - ln rho_Poisson; exponent shift ==")
    rows = []
    b2 = 0.95
    ell = math.log(1 / b2)
    for lam in (0.003, 0.001):
        rP = zero_rho(lam, None, 0.0, b2)[1]
        for b in (1, 2, 8):
            rb = zero_rho(lam, b, 0.0, b2)[1]
            lamP = -b * math.log1p(-lam / b)
            shift = (ell / (2 * lamP) - ell / (2 * lam)) * math.log(lam * S_of(0.0, b2))
            rows.append(dict(lam=lam, b=b, dln=rb - rP, exponent_shift=shift))
            print(f"lambda = {lam}, b = {b}: {rb-rP:+.4f}   (theta(lambda_P) - theta(lambda)) ln(lambda S) = {shift:+.4f}")
    out["binomial_exponent"] = rows
    print("== N3. small beta2: Poisson lambda = 0.916, beta1 = 0, beta2 = 0.01 (lambda_P < l/2 = 2.30): phi(a) ==")
    vals = [mean_field(a, 0.916, None, 0.0, 0.01) for a in (0.01, 0.1, 0.3, 0.45)]
    print("phi at a = 0.01, 0.1, 0.3, 0.45: " + ", ".join(f"{x:+.3f}" for x in vals))
    out["small_beta2_phi"] = vals
    print("== N4. clumped counts K in {0, k}: rho = a_eq/E K, beta1 = 0, beta2 = 0.9999; prediction 1 - k kappa/2 ==")
    rows = []
    b2 = 0.9999
    for k in (2, 3):
        for kap in (0.1, 0.2, 0.4):
            lam = (1 - b2) / kap
            law = (np.array([0.0, float(k)]), np.array([1 - lam / k, lam / k]))
            f = lambda x: mean_field(lam * math.exp(x), lam, None, 0.0, b2, law=law)
            x0 = optimize.brentq(f, math.log(0.05), math.log(1.3), xtol=1e-10)
            rows.append(dict(k=k, kappa=kap, rho=math.exp(x0), prediction=1 - k * kap / 2))
            print(f"k = {k}, kappa = {kap}: rho = {math.exp(x0):.5f}  (1 - k kappa/2 = {1-k*kap/2:.2f})")
    out["clumped"] = rows
    print("== N5. renewal scaling function rho = (kappa/2)/(E exp(kappa T/2) - 1), T in mean-gap units ==")
    rows = []
    pb = (403.0 - 100.0) / 402.0                 # P(T = 1) for gaps in {1, 403} with mean 100
    laws = {"periodic": ([1.0], [1.0]), "bursty_1_403": ([0.01, 4.03], [pb, 1 - pb]),
            "two_point_50_150": ([0.5, 1.5], [0.5, 0.5])}
    for name, (tv, pv) in laws.items():
        tv, pv = np.array(tv), np.array(pv)
        cv2 = float(np.dot(pv, tv**2) - 1.0)
        for kap in (0.2, 0.1, 0.05):
            rho = (kap / 2) / (float(np.dot(pv, np.exp(kap * tv / 2))) - 1.0)
            rows.append(dict(law=name, kappa=kap, one_minus_rho=1 - rho, first_order=kap / 4 * (1 + cv2)))
            print(f"{name:18s} kappa = {kap}: 1 - rho = {1-rho:.4f}   first order (kappa/4)(1+CV^2) = {kap/4*(1+cv2):.4f}")
    out["renewal_scaling"] = rows
    res["N_referee_checks"] = out


def part_O(res):
    """Softmax with all logits trained: V = 249 classes in three groups, b = 16, Adam (0.9, 0.99), eps = 0."""
    print("\n== O. ITERATION of a 249-class softmax, b = 16, Adam (0.9, 0.99), eps = 0, start p = pi ==")
    soft = _make_softmax()
    groups = ((9, 0.1), (40, 1.25e-3), (200, 2.5e-4))
    pi = np.concatenate([np.full(n, q) for n, q in groups])
    b, b1, b2 = 16, 0.9, 0.99
    out = dict(groups=[list(g) for g in groups], b=b, b1=b1, b2=b2, runs=[])
    for eta, steps, nch in ((1e-3, 1200000, 3),):
        AP, AL, DR = [], [], []
        for c in range(nch):
            ap_, al_, dr_ = soft(pi, b, b1, b2, eta, steps, 3000 + c)
            AP.append(ap_)
            AL.append(al_)
            DR.append(dr_)
        AP, AL, DR = np.array(AP), np.array(AL), np.array(DR)
        cdrift = float(DR.mean())
        run = dict(eta=eta, steps=steps, chains=nch, drift=cdrift, drift_se=float(DR.std(ddof=1) / math.sqrt(nch)),
                   groups=[])
        print(f"eta = {eta:g}, {steps} steps, {nch} chains: common drift c = {cdrift:.5f} +- {run['drift_se']:.5f}")
        i0 = 0
        for n, q in groups:
            sl = slice(i0, i0 + n)
            i0 += n
            lam = b * q
            arith = float(AP[:, sl].mean())
            geo = float(math.exp(AL[:, sl].mean()))
            z1 = zero_rho(lam, b, b1, b2)[0]
            f = lambda x: mean_field(lam * math.exp(x), lam, b, b1, b2) - cdrift
            zc = math.exp(optimize.brentq(f, math.log(z1), math.log(z1) + 3.0, xtol=1e-10))
            run["groups"].append(dict(n=n, pi=q, kappa=(1 - b2) / lam, arith_mean=arith, geo_mean=geo,
                                      one_logit_zero=z1, zero_phi_minus_c=zc))
            print(f"  {n:3d} classes pi = {q:g} (kappa = {(1-b2)/lam:.3g}): p/pi arithmetic {arith:.4f}, geometric "
                  f"{geo:.4f}; one-logit zero {z1:.4f}; zero of phi - c {zc:.4f}")
        out["runs"].append(run)
    res["O_softmax"] = out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all")
    args = ap.parse_args()
    parts = "ABCDEFGHIJKLMNO" if args.part == "all" else args.part.upper().replace(",", "")
    res = {}
    if os.path.exists(OUT):
        try:
            res = json.load(open(OUT))
        except Exception:
            res = {}
    for p in parts:
        t0 = time.time()
        before = set(res.keys())
        snap = {k: json.dumps(res[k], sort_keys=True) for k in res}
        globals()["part_" + p](res)
        print(f"[part {p}: {time.time()-t0:.1f} s]")
        changed = {k: res[k] for k in res if k not in before or json.dumps(res[k], sort_keys=True) != snap[k]}
        if os.path.exists(OUT):               # merge: another process may have written other parts meanwhile
            try:
                res = json.load(open(OUT))
            except Exception:
                pass
        res.update(changed)
        json.dump(res, open(OUT, "w"), indent=1)
    print("written", os.path.relpath(OUT, ROOT))


if __name__ == "__main__":
    main()
