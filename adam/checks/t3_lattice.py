#!/usr/bin/env python3
"""T3 (Adam study): exact stationary mean field of Adam under LATTICE minibatch noise.
Companion of the note paper/adam/notes/t3_discrete.tex.

Setting: dimension one, frozen gradient G, eps = 0, the stationary statistic

    m / sqrt(v),   m = sum_j w_j (G + xi_j),   v = sum_j u_j (G + xi_j)^2,
    w_j = (1 - beta1) beta1^j,   u_j = (1 - beta2) beta2^j,   xi_j i.i.d. batch-mean noises.

Exact evaluation (lead H9 of the brief): since 1/sqrt(v) = pi^(-1/2) int_0^inf lam^(-1/2) exp(-lam v) dlam and the
lags are independent,

    phi(G) = pi^(-1/2) int_0^inf lam^(-1/2) [ sum_j w_j A(lam u_j) / C(lam u_j) ] prod_k C(lam u_k) dlam,
    C(mu) = E exp(-mu (G + xi)^2),   A(mu) = E[(G + xi) exp(-mu (G + xi)^2)].

Because u_k = u_0 beta2^k, on a grid of log(mu) whose step divides log(1/beta2) every lag is an index shift of the
same two arrays C, A; the product and the sum over lags are strided recursions, and the integral in log(lam) is a
trapezoid sum of an analytic integrand (exponentially accurate; checked by halving the step).

Noise of paper II (Theorem sign): samples in {-1, 2} with probabilities 2/3, 1/3 (mean 0, variance 2, third cumulant 2,
maximal span h = 3), so a batch mean is xi = -1 + 3 K / b with K ~ Bin(b, 1/3), kappa_3 / sigma^2 = 1, and the
first-order law predicts b G*_b -> C(beta1, beta2), the Gaussian constant computed in `gauss_constant`.

Usage (from the repository root):
    python3 adam/checks/t3_lattice.py check    # brute-force validation of the formula (2 and 3 lags), step halving,
                                               #   400 lags, Gaussian constants, sign-descent field; prints
    python3 adam/checks/t3_lattice.py run      # residue classes, crossover, truncated memory, beta2 -> 1 at b = 1
                                               #   -> adam/results/t3_lattice.json
    python3 adam/checks/t3_lattice.py wor      # sampling without replacement (appends to the same JSON; run after `run`)
    python3 adam/checks/t3_lattice.py all      # run, then wor
    python3 adam/checks/t3_lattice.py heur     # heuristic lattice equation of the note against the exact zeros
                                               #   (appends to the same JSON; run after `run`)
    python3 adam/checks/t3_lattice.py report   # prints the tables from the JSON
    python3 adam/checks/t3_lattice.py review   # tables added in the contradiction phase: detrended residue spreads and
                                               #   local exponents, spread against the regular term, spread relative
                                               #   to C (all from the stored zeros), and 20 new zeros without
                                               #   replacement over all residues of b (key `wor_residues`; seconds)
Option `--workers N` (default 2) sets the size of the process pool of `run` and `all` (about 40 core-minutes in
total; on the cluster: python3 adam/tools/cluster.py submit -c 16 -t 40 -n t3_lattice -- python3
adam/checks/t3_lattice.py all --workers 16).
"""
import json
import math
import os
import sys
import itertools
from multiprocessing import Pool

import numpy as np
from scipy.integrate import quad
from scipy.signal import lfilter
from scipy.special import k1
from scipy.stats import binom, hypergeom

LOG_LO = math.log(1e-36)     # lower end of the log(mu) grid
LOG_HI = math.log(1e45)      # upper end
STEP = 0.15                  # target step of the grid in log(mu)


def atoms_lattice(b):
    """Atoms and probabilities of xi = -1 + 3 K / b, K ~ Bin(b, 1/3) (atoms of probability < 1e-22 dropped)."""
    K = np.arange(0, b + 1)
    p = binom.pmf(K, b, 1.0 / 3.0)
    keep = p > 1e-22
    return -1.0 + 3.0 * K[keep] / b, p[keep]


def _grid(beta2, refine=1):
    L = math.log(1.0 / beta2)
    n = max(1, int(math.ceil(L / STEP))) * refine
    d = L / n
    ng = int((LOG_HI - LOG_LO) / d) + 1
    ng -= ng % n                       # whole number of rows of n points
    logmu = LOG_LO + d * np.arange(ng)
    return n, d, logmu


def _lag_sums(r, logC, n, beta1, r_low, lags=None):
    """S[i] = sum_j beta1^j r[i - j n], logP[i] = sum_k logC[i - k n]  (indices < 0: r = r_low, logC = 0).
    lags=None: infinite memory (recursion); otherwise only lags 0..lags-1."""
    ng = r.shape[0]
    R = r.reshape(ng // n, n)
    LC = logC.reshape(ng // n, n)
    if lags is None:
        if beta1 == 0.0:
            S = R.copy()
        else:                              # S[q] = R[q] + beta1 S[q-1], S[-1] = r_low / (1 - beta1)
            zi = np.full((1, n), beta1 * r_low / (1.0 - beta1))
            S, _ = lfilter([1.0], [1.0, -beta1], R, axis=0, zi=zi)
        logP = np.cumsum(LC, axis=0)
    else:
        S = np.zeros_like(R)
        logP = np.zeros_like(LC)
        for k in range(lags):
            sh_r = np.full_like(R, r_low)
            sh_c = np.zeros_like(LC)
            if k < R.shape[0]:
                sh_r[k:] = R[:R.shape[0] - k]
                sh_c[k:] = LC[:LC.shape[0] - k]
            S += beta1 ** k * sh_r
            logP += sh_c
    return S.reshape(ng), logP.reshape(ng)


def phi_exact(G, atoms, probs, beta1, beta2, lags=None, refine=1, smooth=0.0):
    """Mean field E[m / sqrt(v)] at frozen gradient G (H9 formula) for a noise with finitely many atoms, or, if
    smooth > 0, for the same atoms convolved with N(0, smooth^2) (a law with a density, same third moment)."""
    y = G + atoms
    n, d, logmu = _grid(beta2, refine)
    mu = np.exp(logmu)
    if smooth > 0.0:
        den = 1.0 + 2.0 * mu * smooth * smooth
        E = np.exp(-np.outer(mu / den, y * y))
        C = (E @ probs) / np.sqrt(den)
        A = (E @ (probs * y)) / den ** 1.5
    else:
        E = np.exp(-np.outer(mu, y * y))
        C = E @ probs
        A = E @ (probs * y)
    ok = C > 1e-290
    r = np.where(ok, A / np.where(ok, C, 1.0), 0.0)
    logC = np.where(ok, np.log(np.where(ok, C, 1.0)), -np.inf)
    ybar = float(probs @ y) / float(probs.sum())
    S, logP = _lag_sums(r, logC, n, beta1, ybar, lags)
    # lam = mu / u_0 ; integrand in d(log lam):  lam^(1/2) (1 - beta1) S P
    lam_half = np.sqrt(mu / (1.0 - beta2))
    integrand = lam_half * (1.0 - beta1) * S * np.exp(logP)
    if lags is not None:
        integrand = integrand * 1.0     # same weights w_j, u_j, j < lags (not renormalized)
    val = d * (integrand.sum() - 0.5 * (integrand[0] + integrand[-1]))
    wsum = 1.0 if lags is None else (1.0 - beta1 ** lags)
    val += 2.0 * lam_half[0] * wsum * ybar          # piece lam < lam_0 (integrand ~ lam^(-1/2) E m)
    tail = float(np.max(np.abs(integrand[-5:])))
    return val / math.sqrt(math.pi), tail


def phi_brute(G, atoms, probs, beta1, beta2, lags):
    """Direct enumeration of E[m / sqrt(v)] with `lags` lags (m/sqrt(v) := 0 where v = 0)."""
    tot = 0.0
    w = [(1 - beta1) * beta1 ** j for j in range(lags)]
    u = [(1 - beta2) * beta2 ** j for j in range(lags)]
    idx = range(len(atoms))
    for comb in itertools.product(idx, repeat=lags):
        p = 1.0
        m = 0.0
        v = 0.0
        for j, i in enumerate(comb):
            p *= probs[i]
            yj = G + atoms[i]
            m += w[j] * yj
            v += u[j] * yj * yj
        if v > 0.0:
            tot += p * m / math.sqrt(v)
    return tot


def gauss_constant(beta1, beta2, lags=None, refine=1):
    """C(beta1, beta2) = -T/(6 J) of the note: Gaussian linear response J = E[Psi(N) <1, N>] and third-order
    coefficient T = sum_j E[Psi(N) He_3(N_j)], N standard Gaussian sequence; both by the H9 formula."""
    n, d, logmu = _grid(beta2, refine)
    mu = np.exp(logmu)
    logC = -0.5 * np.log1p(2.0 * mu)
    rJ = 1.0 / (1.0 + 2.0 * mu)
    rT = 2.0 * mu / (1.0 + 2.0 * mu) ** 2
    SJ, logP = _lag_sums(rJ, logC, n, beta1, 1.0, lags)
    ST, _ = _lag_sums(rT, logC, n, beta1, 0.0, lags)
    lam_half = np.sqrt(mu / (1.0 - beta2))
    P = np.exp(logP)
    iJ = lam_half * (1.0 - beta1) * SJ * P
    iT = lam_half * (1.0 - beta1) * ST * P
    J = d * iJ.sum() / math.sqrt(math.pi)
    T = -3.0 * d * iT.sum() / math.sqrt(math.pi)
    return -T / (6.0 * J), J, T


def sign_zero(b):
    """beta2 = 0, beta1 = 0: b G*_b = -(median of S_b), S_b = -b + 3 K (Theorem sign of paper II)."""
    k = int(binom.ppf(0.5, b, 1.0 / 3.0))
    unique = bool(binom.cdf(k, b, 1.0 / 3.0) > 0.5 and binom.cdf(k - 1, b, 1.0 / 3.0) < 0.5)
    return float(b - 3 * k), unique


def find_zero(b, beta1, beta2, lags=None, refine=1, lo=-2.6, hi=2.6, nscan=53, smooth=0.0):
    """Sign changes of s -> phi(s / b) on [lo, hi]; returns the list of zeros of b G (bisection, 1e-11)."""
    atoms, probs = atoms_lattice(b)
    f = lambda s: phi_exact(s / b, atoms, probs, beta1, beta2, lags, refine, smooth)[0]
    ss = np.linspace(lo, hi, nscan)
    ff = np.array([f(s) for s in ss])
    zeros = []
    for i in range(nscan - 1):
        if ff[i] == 0.0:
            zeros.append(float(ss[i]))
        elif ff[i] * ff[i + 1] < 0:
            a, c, fa = ss[i], ss[i + 1], ff[i]
            for _ in range(46):
                mid = 0.5 * (a + c)
                fm = f(mid)
                if fm * fa > 0:
                    a, fa = mid, fm
                else:
                    c = mid
            zeros.append(float(0.5 * (a + c)))
    return zeros, float(ff[0]), float(ff[-1])


def kappa_damping(a):
    """E[a |N| K_1(a |N|)], N standard Gaussian: damping of a lattice harmonic by the random smoothing width
    (equal to 1 at a = 0, equivalent to sqrt(pi/2)/a as a -> infinity)."""
    if a <= 0.0:
        return 1.0
    c0 = math.sqrt(2.0 / math.pi)
    f = lambda x: c0 * math.exp(-0.5 * x * x) * (a * x * k1(a * x) if a * x > 1e-12 else 1.0)
    return quad(f, 0.0, 12.0, limit=400, points=[min(1.0 / a, 6.0)])[0]


def lattice_term_heuristic(b, beta2, gstar, h=3.0, sigma=math.sqrt(2.0), a0=-1.0, nmax=60):
    """First-order version of the heuristic lattice term of b G*_b for beta1 = 0, with one smoothing lag only and
    evaluated at m = gstar instead of solving the equation (kept for the record; `heuristic_zero` supersedes it;
    note paper/adam/notes/t3_discrete.tex, Section 5):
    -sum_n (h/(pi n)) kappa(2 pi n sigma sqrt(b beta2)/h) sin(2 pi n (gstar + b a0)/h)."""
    tot = 0.0
    for n in range(1, nmax + 1):
        kap = kappa_damping(2.0 * math.pi * n * sigma * math.sqrt(b * beta2) / h)
        tot -= h / (math.pi * n) * kap * math.sin(2.0 * math.pi * n * (gstar + b * a0) / h)
    return tot


def damping_full(xs, beta2, lags=None):
    """D(x) = E[x R K_1(x R)], R^2 = sum_{j < lags} beta2^j N_j^2 (lags=None: all j >= 0), by the identity
    x K_1(x) = int_0^inf exp(-t - x^2/(4t)) dt:  D(x) = int_0^inf e^(-t) prod_j (1 + x^2 beta2^j/(2t))^(-1/2) dt
    (trapezoid in log t). Damping of a lattice harmonic by the past lags (note, Section 5)."""
    y = np.linspace(-36.0, 4.5, 811)
    t = np.exp(y)
    base = np.exp(-t) * t
    out = []
    xs = np.atleast_1d(np.asarray(xs, float))
    for i0 in range(0, len(xs), 4000):
        x2 = xs[i0:i0 + 4000, None] ** 2 / (2.0 * t[None, :])
        logp = np.zeros_like(x2)
        f, j = 1.0, 0
        while (lags is None or j < lags) and float(x2.max()) * f > 1e-17:
            logp -= 0.5 * np.log1p(x2 * f)
            f *= beta2
            j += 1
        out.append((np.exp(logp) * base[None, :]).sum(axis=1) * (y[1] - y[0]))
    return np.concatenate(out)


def heuristic_zero(b, beta2, g_beta, target, h=3.0, sigma=math.sqrt(2.0), a0=-1.0):
    """Root m (closest to `target`) of the heuristic equation of the note (beta1 = 0):
    m = g_beta - sum_n (h/(pi n)) D(n alpha) sin(2 pi n (m + b a0)/h),  alpha = 2 pi sigma sqrt(b beta2)/h."""
    alpha = 2.0 * math.pi * sigma * math.sqrt(b * beta2) / h
    nmax = int(min(40000, max(400, 400.0 / alpha)))
    n = np.arange(1, nmax + 1)
    coef = h / (math.pi * n) * damping_full(n * alpha, beta2)
    F = lambda m: m - g_beta + float(coef @ np.sin(2.0 * math.pi * n * (m + b * a0) / h))
    ms = np.linspace(-2.6, 2.6, 261)
    fs = np.array([F(m) for m in ms])
    roots = []
    for i in range(len(ms) - 1):
        if fs[i] * fs[i + 1] < 0:
            lo, hi, flo = ms[i], ms[i + 1], fs[i]
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                fm = F(mid)
                if fm * flo > 0:
                    lo, flo = mid, fm
                else:
                    hi = mid
            roots.append(0.5 * (lo + hi))
    return (min(roots, key=lambda r: abs(r - target)) if roots else float("nan")), len(roots), alpha


def _heur_task(args):
    b, beta2, C, zero = args
    m, nroots, alpha = heuristic_zero(b, beta2, C, zero)
    return dict(b=b, beta2=beta2, residue=b % 3, alpha=alpha, exact_bG=zero, heuristic_bG=m, C_gauss=C,
                heuristic_roots=nroots)


def run_heur(out_path, workers=2):
    """Heuristic equation of the note against the exact zeros (beta1 = 0, beta2 <= 0.03); appends to the JSON."""
    with open(out_path) as fh:
        out = json.load(fh)
    tasks = [(r["b"], r["beta2"], r["C_gauss"], _near(r, r["C_gauss"])) for r in out["rows"]
             if r["tag"] in ("cross", "main") and r["beta1"] == 0.0 and r["beta2"] <= 0.03 and r["lags"] is None]
    with Pool(workers) as pool:
        rows = pool.map(_heur_task, tasks, chunksize=1)
    out["heuristic"] = rows
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=0)
    print("\n== heuristic lattice equation (note, Section 5) against the exact zeros, beta1 = 0 ==")
    print("   columns: b, beta2, b*beta2, alpha, exact bG*-C, heuristic m-C, difference")
    worst = {}
    for r in sorted(rows, key=lambda r: (r["beta2"], r["b"])):
        e, hh = r["exact_bG"] - r["C_gauss"], r["heuristic_bG"] - r["C_gauss"]
        key = r["beta2"]
        worst[key] = max(worst.get(key, 0.0), abs(e - hh))
        print("b=%5d beta2=%7.0e b*beta2=%8.3g alpha=%8.3g  exact %+.4e  heuristic %+.4e  diff %+.2e  roots=%d" % (
            r["b"], r["beta2"], r["b"] * r["beta2"], r["alpha"], e, hh, hh - e, r["heuristic_roots"]))
    for key in sorted(worst):
        print("beta2=%g: largest |heuristic - exact| over the grid of b: %.3e" % (key, worst[key]))


def _task(args):
    b, beta1, beta2, tag = args[:4]
    lags = args[4] if len(args) > 4 else None
    smooth = args[5] if len(args) > 5 else 0.0
    if tag == "beta2to1":                      # scan in G itself (b = 1)
        zeros, f_lo, f_hi = find_zero(b, beta1, beta2, lags, lo=-0.9, hi=0.9, nscan=37, smooth=smooth)
    else:
        zeros, f_lo, f_hi = find_zero(b, beta1, beta2, lags, smooth=smooth)
    return dict(tag=tag, b=b, beta1=beta1, beta2=beta2, residue=b % 3, zeros=zeros, phi_at_scan_ends=[f_lo, f_hi],
                lags=lags, smooth=smooth)


def run_check():
    print("== check 1: H9 formula against brute-force enumeration (truncated memory) ==")
    worst = 0.0
    for b in (4, 7, 12):
        atoms, probs = atoms_lattice(b)
        for lags in (2, 3):
            for beta1, beta2 in ((0.0, 0.5), (0.5, 0.5), (0.3, 0.1), (0.0, 0.9), (0.9, 0.9), (0.0, 0.01)):
                for G in (0.013, -0.2, 0.31, 1.0 / b):
                    e, tail = phi_exact(G, atoms, probs, beta1, beta2, lags)
                    bf = phi_brute(G, atoms, probs, beta1, beta2, lags)
                    worst = max(worst, abs(e - bf))
                    if abs(e - bf) > 1e-9:
                        print("MISMATCH", b, lags, beta1, beta2, G, e, bf, tail)
    print("largest |formula - enumeration| over 144 cases: %.3e" % worst)
    print("== check 2: step halving, infinite memory ==")
    worst2 = 0.0
    for b in (10, 100, 1000):
        atoms, probs = atoms_lattice(b)
        for beta1, beta2 in ((0.0, 0.9), (0.9, 0.9), (0.0, 0.01), (0.01, 0.01), (0.0, 0.5)):
            for s in (0.07, -0.4, 0.9):
                e1, t1 = phi_exact(s / b, atoms, probs, beta1, beta2)
                e2, t2 = phi_exact(s / b, atoms, probs, beta1, beta2, refine=2)
                worst2 = max(worst2, abs(e1 - e2))
    print("largest |phi(step) - phi(step/2)|: %.3e" % worst2)
    print("== check 2b: infinite memory (recursion) against a truncation at 400 lags ==")
    worst3 = 0.0
    for b in (10, 100):
        atoms, probs = atoms_lattice(b)
        for beta1, beta2 in ((0.0, 0.9), (0.9, 0.9), (0.5, 0.5), (0.0, 0.1), (0.9, 0.95)):
            for s in (0.07, -0.4):
                e1, _ = phi_exact(s / b, atoms, probs, beta1, beta2)
                e2, _ = phi_exact(s / b, atoms, probs, beta1, beta2, lags=400)
                worst3 = max(worst3, abs(e1 - e2))
    print("largest |phi(infinite) - phi(400 lags)|: %.3e" % worst3)
    print("== check 3: Gaussian constant ==")
    for beta1 in (0.0, 0.5, 0.9):
        c, J, T = gauss_constant(beta1, 1e-9)
        print("beta2=1e-9 beta1=%.1f  C=%.8f  paper-I value (1-b1^2)/(6(1+b1+b1^2))=%.8f"
              % (beta1, c, (1 - beta1 ** 2) / (6 * (1 + beta1 + beta1 ** 2))))
    for beta2 in (0.99, 0.999):
        for beta1 in (0.0, 0.9):
            c, J, T = gauss_constant(beta1, beta2)
            print("beta1=%.1f beta2=%.3f  C=%.8f  (1-b1)(1-b2)/(2(1-b1 b2))=%.8f"
                  % (beta1, beta2, c, (1 - beta1) * (1 - beta2) / (2 * (1 - beta1 * beta2))))
    c1, _, _ = gauss_constant(0.0, 0.5, lags=1)
    print("one lag: C=%.10f (sign descent, 1/6=%.10f)" % (c1, 1 / 6))
    print("== check 4: sign-descent field for b = 1 mod 3 (remark of the note on beta2 -> 0) ==")
    # b = 3 q + 1, b xi = -b + 3 K with K ~ Bin(b, 1/3): for -2 < b G < 1, E sign(G + xi) = P(K >= q + 1) - P(K <= q)
    q = np.arange(0, 10001)
    bb = 3 * q + 1
    field = 1.0 - 2.0 * binom.cdf(q, bb, 1.0 / 3.0)
    worst4 = float(field.max())
    print("b = 1, 4, ..., 30001: largest value of the field on -2 < b G < 1: %.3e (negative: the zero is b G = 1); "
          "smallest |field| sqrt(b): %.4f" % (worst4, float((np.abs(field) * np.sqrt(bb)).min())))
    return dict(max_abs_err_formula_vs_enumeration=worst, max_abs_change_step_halving=worst2,
                max_abs_infinite_vs_400_lags=worst3, max_sign_descent_field_b_1_mod_3=worst4)


def run_all(out_path, workers=2):
    checks = run_check()
    bs_main = [b0 + r for b0 in (9, 30, 99, 300, 999, 3000, 9999, 30000) for r in (0, 1, 2)]
    tasks = []
    for beta2 in (0.01, 0.1, 0.5, 0.9):                     # (c): residue classes, infinite memory
        for beta1 in (0.0, beta2):
            for b in bs_main:
                tasks.append((b, beta1, beta2, "main"))
    for beta2 in (1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 3e-2, 0.3):  # (b): crossover in b * beta2
        for b in bs_main:
            tasks.append((b, 0.0, beta2, "cross"))
    for lags in (2, 3, 4, 6):                               # truncated memory: remainder b^(-(min(k,3)-1)/2) ?
        for beta1 in (0.0, 0.5):
            for b in bs_main:
                tasks.append((b, beta1, 0.5, "trunc", lags))
    for beta1, beta2 in ((0.9, 0.5), (0.9, 0.999), (0.5, 0.1)):   # beta1^2 >= beta2 (statistic unbounded) and Adam's
        for b in bs_main:                                         # default (0.9, 0.999): b <= 302 (grid of 2e5 points)
            if beta2 < 0.99 or b <= 302:
                tasks.append((b, beta1, beta2, "other"))
    b2_list = (0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999)
    for smooth in (0.0, 0.5):                               # note, Theorem B: b = 1, beta2 -> 1, lattice / density
        for beta1 in (0.0, 0.9):
            for beta2 in b2_list:
                if beta1 * beta1 < beta2:
                    tasks.append((1, beta1, beta2, "beta2to1", None, smooth))
    with Pool(workers) as pool:
        rows = pool.map(_task, tasks, chunksize=1)
    consts = {}
    for row in rows:
        key = "%g,%g,%s" % (row["beta1"], row["beta2"], row["lags"])
        if key not in consts:
            consts[key] = gauss_constant(row["beta1"], row["beta2"], row["lags"])[0]
        row["C_gauss"] = consts[key]
        if row["tag"] == "cross":
            row["lattice_term_heuristic"] = lattice_term_heuristic(row["b"], row["beta2"], row["C_gauss"])
        if row["tag"] == "beta2to1":
            b1, b2 = row["beta1"], row["beta2"]
            c = (1 - b1) * (1 - b2) / (1 - b1 * b2)
            m2 = 2.0 + row["smooth"] ** 2
            row["c"] = c
            row["law_H3"] = c * 2.0 / (2.0 * m2)           # c E[xi^3] / (2 E[xi^2]), E[xi^3] = 2
    sign_rows = [dict(b=b, residue=b % 3, bG=sign_zero(b)[0], unique=sign_zero(b)[1]) for b in bs_main]
    out = dict(
        noise="samples in {-1,2} w.p. 2/3,1/3: sigma^2=2, kappa_3=2, span h=3; batch mean -1+3 Bin(b,1/3)/b; "
              "'smooth' = standard deviation of a Gaussian convolved with the sample law (0: lattice)",
        prediction="b G*_b -> C(beta1,beta2) kappa_3/sigma^2 = C_gauss (tags main, cross, trunc); "
                   "G* ~ c E[xi^3]/(2 E[xi^2]) as beta2 -> 1 at b = 1 (tag beta2to1)",
        method="H9 one-dimensional integral, strided recursions over lags, trapezoid in log(lambda); zeros by scan "
               "of b G on [-2.6,2.6] (53 points; tag beta2to1: G on [-0.9,0.9], 37 points) and bisection to 1e-11",
        checks=checks, sign_descent=sign_rows, rows=rows, gauss_constants=consts)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=0)
    report(out)


def _near(row, target):
    """Zero closest to the target (nan if the scan found none)."""
    z = row["zeros"]
    return min(z, key=lambda t: abs(t - target)) if z else float("nan")


def report(out):
    print("\n== sign descent (beta2 = 0): b G*_b by residue of b mod 3 ==")
    for r in out["sign_descent"]:
        print("b=%5d  res=%d  bG*=%+.0f  unique=%s" % (r["b"], r["residue"], r["bG"], r["unique"]))
    groups = {}
    for row in out["rows"]:
        if row["tag"] != "beta2to1":
            groups.setdefault((row["tag"], row["beta1"], row["beta2"], row["lags"]), []).append(row)
    for (tag, beta1, beta2, lags), rows in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2],
                                                                                  kv[0][3] or 0)):
        C = rows[0]["C_gauss"]
        print("\n== %s  beta1=%g beta2=%g  lags=%s  C_gauss=%.8f ==" % (tag, beta1, beta2, lags, C))
        rows = sorted(rows, key=lambda r: r["b"])
        for i in range(0, len(rows), 3):
            tri = rows[i:i + 3]
            vals = [_near(t, C) for t in tri]
            nz = [len(t["zeros"]) for t in tri]
            spread = max(vals) - min(vals)
            line = "b=%5d..%5d  bG* = %s  #zeros=%s  spread=%.3e  b*beta2=%.3g  bG*-C = %s" % (
                tri[0]["b"], tri[-1]["b"], " ".join("%+.7f" % v for v in vals), nz, spread, tri[0]["b"] * beta2,
                " ".join("%+.2e" % (v - C) for v in vals))
            if tag == "cross":
                line += "  heuristic lattice term = %s" % " ".join(
                    "%+.2e" % t["lattice_term_heuristic"] for t in tri)
            print(line)
    print("\n== beta2 -> 1 at batch size one: G* / (c E[xi^3] / (2 E[xi^2])) ==")
    rows = sorted([r for r in out["rows"] if r["tag"] == "beta2to1"],
                  key=lambda r: (r["beta1"], r["smooth"], r["beta2"]))
    for r in rows:
        g = _near(r, r["law_H3"])
        ratio = g / r["law_H3"]
        print("beta1=%.1f  %-8s beta2=%.3f  G*=%.9f  law=%.9f  ratio=%.6f  (ratio-1)/(1-beta2)=%+.4f  #zeros=%d" % (
            r["beta1"], "lattice" if r["smooth"] == 0 else "density", r["beta2"], g, r["law_H3"], ratio,
            (ratio - 1) / (1 - r["beta2"]), len(r["zeros"])))


def report_heur(out):
    rows = out.get("heuristic", [])
    if not rows:
        return
    print("\n== heuristic lattice equation (note, Section 5) against the exact zeros, beta1 = 0 ==")
    worst = {}
    for r in sorted(rows, key=lambda r: (r["beta2"], r["b"])):
        e, hh = r["exact_bG"] - r["C_gauss"], r["heuristic_bG"] - r["C_gauss"]
        worst[r["beta2"]] = max(worst.get(r["beta2"], 0.0), abs(e - hh))
        print("b=%5d beta2=%7.0e b*beta2=%8.3g alpha=%8.3g  exact bG*-C %+.4e  heuristic %+.4e  diff %+.2e" % (
            r["b"], r["beta2"], r["b"] * r["beta2"], r["alpha"], e, hh, hh - e))
    for key in sorted(worst):
        print("beta2=%g: largest |heuristic - exact| over the grid of b: %.3e" % (key, worst[key]))


def run_wor(out_path, n=300):
    """Sampling without replacement from a population of n values (n/3 equal to 2, the others to -1): the batch mean
    is -1 + 3 K / b with K hypergeometric. Prediction (note, Section 6): b G* ~ C(beta1,beta2) (n - 2b)/(n - 2), and
    exactly G*(b) = -((n - b)/b) G*(n - b), G*(n/2) = 0."""
    rows = []
    for beta1, beta2 in ((0.0, 0.5), (0.5, 0.5), (0.9, 0.99)):
        C = gauss_constant(beta1, beta2)[0]
        for b in (30, 60, 100, 150, 200, 240, 270):
            K = np.arange(max(0, b - (n - n // 3)), min(b, n // 3) + 1)
            pr = hypergeom.pmf(K, n, n // 3, b)
            keep = pr > 1e-22
            atoms, probs = -1.0 + 3.0 * K[keep] / b, pr[keep]
            f = lambda s: phi_exact(s / b, atoms, probs, beta1, beta2)[0]
            lo, hi = -2.0, 2.0
            flo, fhi = f(lo), f(hi)
            assert flo < 0 < fhi
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                if f(mid) > 0:
                    hi = mid
                else:
                    lo = mid
            z = 0.5 * (lo + hi)
            rows.append(dict(n=n, b=b, beta1=beta1, beta2=beta2, bG=z, C_gauss=C,
                             law=C * (n - 2.0 * b) / (n - 2.0)))
            print("wor n=%d b=%3d beta1=%g beta2=%g  bG*=%+.6f  C (n-2b)/(n-2)=%+.6f  with replacement C=%+.6f" % (
                n, b, beta1, beta2, z, rows[-1]["law"], C))
    with open(out_path) as fh:
        out = json.load(fh)
    out["wor"] = rows
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=0)


def _wor_zero(n, b, beta1, beta2):
    """Zero of b G for batches of size b drawn without replacement from the population of `run_wor`."""
    K = np.arange(max(0, b - (n - n // 3)), min(b, n // 3) + 1)
    pr = hypergeom.pmf(K, n, n // 3, b)
    keep = pr > 1e-22
    atoms, probs = -1.0 + 3.0 * K[keep] / b, pr[keep]
    f = lambda s: phi_exact(s / b, atoms, probs, beta1, beta2)[0]
    lo, hi = -2.0, 2.0
    assert f(lo) < 0 < f(hi)
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def run_review(out_path, n=300):
    """Tables added in the contradiction phase (referees' findings A3, A4, A5 = N4, N2 of the note's review log).
    Parts 1-3 only re-read the stored zeros; part 4 computes 20 new zeros without replacement (seconds) and stores
    them under the key `wor_residues` of the same JSON."""
    with open(out_path) as fh:
        out = json.load(fh)
    groups = {}
    for row in out["rows"]:
        if row["tag"] != "beta2to1":
            groups.setdefault((row["tag"], row["beta1"], row["beta2"], row["lags"]), []).append(row)

    def triples(key):
        rows = sorted(groups[key], key=lambda r: r["b"])
        C = rows[0]["C_gauss"]
        res = []
        for i in range(0, len(rows), 3):
            tri = rows[i:i + 3]
            d = [_near(t, C) - C for t in tri]                       # b G* - C
            bd = [t["b"] * x for t, x in zip(tri, d)]                # b (b G* - C): removes the drift of c_2 / b
            res.append(dict(b=tri[0]["b"], raw=max(d) - min(d), det=(max(bd) - min(bd)) / tri[1]["b"],
                            mean=sum(d) / 3.0, C=C))
        return res

    def slopes(ts, field):
        return ["%.3f" % (-math.log(ts[i + 1][field] / ts[i][field]) / math.log(ts[i + 1]["b"] / ts[i]["b"]))
                if ts[i][field] > 0 and ts[i + 1][field] > 0 else "nan" for i in range(len(ts) - 1)]

    print("\n== review 1: residue spread of b G* - C_k over (b, b+1, b+2), raw and detrended ==")
    print("(detrended = spread of b (b G* - C_k) divided by b: removes the variation 2 c_2 / b^2 of the regular term;"
          " zeros are bisected to 1e-11, so spreads below about 1e-10 are noise)")
    for beta1 in (0.0, 0.5):
        for lags in (2, 3, 4, 6, None):
            ts = triples(("trunc" if lags else "main", beta1, 0.5, lags))
            print("beta1=%g beta2=0.5 lags=%s" % (beta1, lags))
            print("  b        : " + " ".join("%9d" % t["b"] for t in ts))
            print("  raw      : " + " ".join("%9.2e" % t["raw"] for t in ts))
            print("  detrended: " + " ".join("%9.2e" % t["det"] for t in ts))
            print("  local exponents (minus the slope in log b), raw      : " + " ".join(slopes(ts, "raw")))
            print("  local exponents (minus the slope in log b), detrended: " + " ".join(slopes(ts, "det")))

    print("\n== review 2: residue spread (detrended) against the regular term (mean of b G* - C over 3 residues),"
          " beta1 = 0, infinite memory ==")
    for tag, beta2 in (("main", 0.5), ("cross", 0.3), ("main", 0.1), ("cross", 0.03), ("main", 0.01)):
        for t in triples((tag, 0.0, beta2, None)):
            print("beta2=%-5g b=%5d  spread=%.3e  b*spread=%8.3g  mean=%+.3e  spread/|mean|=%9.3g  spread/C=%.3e" % (
                beta2, t["b"], t["det"], t["b"] * t["det"], t["mean"], t["det"] / abs(t["mean"]), t["det"] / t["C"]))

    print("\n== review 3: raw residue spread relative to C in the crossover, beta1 = 0 ==")
    for tag, beta2 in (("cross", 1e-3), ("cross", 3e-3), ("main", 0.01), ("cross", 0.03)):
        for t in triples((tag, 0.0, beta2, None)):
            print("beta2=%-6g b=%5d  b*beta2=%8.3g  spread=%.4f  spread/C=%.3f  0.632/sqrt(b beta2)/C=%.3f" % (
                beta2, t["b"], t["b"] * beta2, t["raw"], t["raw"] / t["C"],
                0.632 / math.sqrt(t["b"] * beta2) / t["C"]))

    print("\n== review 4: without replacement, n = %d, (beta1, beta2) = (0, 0.5): all residues of b ==" % n)
    C = gauss_constant(0.0, 0.5)[0]
    rows = []
    for b in list(range(27, 34)) + list(range(57, 64)) + list(range(97, 103)):
        z = _wor_zero(n, b, 0.0, 0.5)
        rows.append(dict(n=n, b=b, beta1=0.0, beta2=0.5, bG=z, C_gauss=C,
                         law_nm2=C * (n - 2.0 * b) / (n - 2.0), law_n=C * (n - 2.0 * b) / n))
        print("wor n=%d b=%3d (b mod 3 = %d)  bG*=%+.6f  bG* - C(n-2b)/(n-2) = %+.2e  bG* - C(n-2b)/n = %+.2e" % (
            n, b, b % 3, z, z - rows[-1]["law_nm2"], z - rows[-1]["law_n"]))
    for b0 in (27, 30, 57, 60, 97, 100):
        tri = [r for r in rows if b0 <= r["b"] < b0 + 3]
        print("mean over b=%d..%d: bG* - C(n-2b)/(n-2) = %+.2e   bG* - C(n-2b)/n = %+.2e   (difference of the two "
              "laws at b=%d: %.2e)" % (b0, b0 + 2, sum(r["bG"] - r["law_nm2"] for r in tri) / 3.0,
                                       sum(r["bG"] - r["law_n"] for r in tri) / 3.0, b0 + 1,
                                       tri[1]["law_nm2"] - tri[1]["law_n"]))
    out["wor_residues"] = rows
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=0)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 2
    if mode == "check":
        run_check()
    elif mode == "run":
        run_all(os.path.join("adam", "results", "t3_lattice.json"), workers)
    elif mode == "all":
        run_all(os.path.join("adam", "results", "t3_lattice.json"), workers)
        run_wor(os.path.join("adam", "results", "t3_lattice.json"))
    elif mode == "wor":
        run_wor(os.path.join("adam", "results", "t3_lattice.json"))
    elif mode == "heur":
        run_heur(os.path.join("adam", "results", "t3_lattice.json"), workers)
    elif mode == "review":
        run_review(os.path.join("adam", "results", "t3_lattice.json"))
    elif mode == "report":
        with open(os.path.join("adam", "results", "t3_lattice.json")) as fh:
            out = json.load(fh)
        report(out)
        for r in out.get("wor", []):
            print("wor n=%d b=%3d beta1=%g beta2=%g  bG*=%+.6f  C (n-2b)/(n-2)=%+.6f  with replacement C=%+.6f" % (
                r["n"], r["b"], r["beta1"], r["beta2"], r["bG"], r["law"], r["C_gauss"]))
        report_heur(out)
