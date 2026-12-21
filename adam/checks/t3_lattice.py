#!/usr/bin/env python3
"""T3 (Adam study): exact stationary mean field of Adam under LATTICE minibatch noise.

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
    python3 adam/checks/t3_lattice.py check    # brute-force validation of the formula (2 and 3 lags), prints
    python3 adam/checks/t3_lattice.py run      # tables by residue class + crossover scan -> adam/results/t3_lattice.json
"""
import json
import math
import os
import sys
import itertools
from multiprocessing import Pool

import numpy as np
from scipy.stats import binom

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
        S = np.empty_like(R)
        prev = np.full(n, r_low / (1.0 - beta1))
        for q in range(R.shape[0]):
            prev = R[q] + beta1 * prev
            S[q] = prev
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


def phi_exact(G, atoms, probs, beta1, beta2, lags=None, refine=1):
    """Mean field E[m / sqrt(v)] at frozen gradient G for a noise with finitely many atoms (H9 formula)."""
    y = G + atoms
    n, d, logmu = _grid(beta2, refine)
    mu = np.exp(logmu)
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


def find_zero(b, beta1, beta2, lags=None, refine=1, lo=-2.6, hi=2.6, nscan=53):
    """Sign changes of s -> phi(s / b) on [lo, hi]; returns the list of zeros of b G (bisection, 1e-11)."""
    atoms, probs = atoms_lattice(b)
    f = lambda s: phi_exact(s / b, atoms, probs, beta1, beta2, lags, refine)[0]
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


def _task(args):
    b, beta1, beta2, tag = args
    zeros, f_lo, f_hi = find_zero(b, beta1, beta2)
    return dict(tag=tag, b=b, beta1=beta1, beta2=beta2, residue=b % 3, zeros=zeros, phi_at_scan_ends=[f_lo, f_hi])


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
    return dict(max_abs_err_formula_vs_enumeration=worst, max_abs_change_step_halving=worst2)


def run_all(out_path):
    checks = run_check()
    bs_main = [b0 + r for b0 in (9, 30, 99, 300, 999, 3000) for r in (0, 1, 2)]
    tasks = []
    for beta2 in (0.01, 0.1, 0.5, 0.9):
        for beta1 in (0.0, beta2):
            for b in bs_main:
                tasks.append((b, beta1, beta2, "main"))
    bs_cross = [b0 + r for b0 in (9, 30, 99, 300, 999, 3000) for r in (0, 1, 2)]
    for beta2 in (1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 3e-2, 0.3):
        for b in bs_cross:
            tasks.append((b, 0.0, beta2, "cross"))
    with Pool(2) as pool:
        rows = pool.map(_task, tasks, chunksize=4)
    consts = {}
    for row in rows:
        key = "%g,%g" % (row["beta1"], row["beta2"])
        if key not in consts:
            consts[key] = gauss_constant(row["beta1"], row["beta2"])[0]
        row["C_gauss"] = consts[key]
    sign_rows = [dict(b=b, residue=b % 3, bG=sign_zero(b)[0], unique=sign_zero(b)[1]) for b in bs_main]
    out = dict(
        noise="samples in {-1,2} w.p. 2/3,1/3: sigma^2=2, kappa_3=2, span h=3; batch mean -1+3 Bin(b,1/3)/b",
        prediction="b G*_b -> C(beta1,beta2) kappa_3/sigma^2 = C_gauss",
        method="H9 one-dimensional integral, strided recursions over lags, trapezoid in log(lambda); zeros by scan "
               "of b G on [-2.6,2.6] (53 points) and bisection to 1e-11",
        checks=checks, sign_descent=sign_rows, rows=rows, gauss_constants=consts)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=1)
    report(out)


def report(out):
    print("\n== sign descent (beta2 = 0): b G*_b by residue of b mod 3 ==")
    for r in out["sign_descent"]:
        print("b=%5d  res=%d  bG*=%+.0f  unique=%s" % (r["b"], r["residue"], r["bG"], r["unique"]))
    groups = {}
    for row in out["rows"]:
        groups.setdefault((row["tag"], row["beta1"], row["beta2"]), []).append(row)
    for (tag, beta1, beta2), rows in sorted(groups.items()):
        C = rows[0]["C_gauss"]
        print("\n== %s  beta1=%g beta2=%g  C_gauss=%.8f ==" % (tag, beta1, beta2, C))
        rows = sorted(rows, key=lambda r: r["b"])
        for i in range(0, len(rows), 3):
            tri = rows[i:i + 3]
            vals = [t["zeros"][0] if len(t["zeros"]) == 1 else float("nan") for t in tri]
            nz = [len(t["zeros"]) for t in tri]
            spread = max(vals) - min(vals)
            print("b=%5d..%5d (res %s)  bG* = %s  #zeros=%s  spread=%.3e  b*beta2=%.3g  b*(bG*-C)= %s" % (
                tri[0]["b"], tri[-1]["b"], [t["residue"] for t in tri],
                " ".join("%+.7f" % v for v in vals), nz, spread, tri[0]["b"] * beta2,
                " ".join("%+.3f" % (t["b"] * (v - C)) for t, v in zip(tri, vals))))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    if mode == "check":
        run_check()
    elif mode == "run":
        run_all(os.path.join("adam", "results", "t3_lattice.json"))
    elif mode == "report":
        with open(os.path.join("adam", "results", "t3_lattice.json")) as fh:
            report(json.load(fh))
