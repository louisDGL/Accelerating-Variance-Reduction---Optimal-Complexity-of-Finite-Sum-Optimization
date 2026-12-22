#!/usr/bin/env python3
"""Numerical attack on note T3 (paper/adam/notes/t3_discrete.tex): independent re-implementation.

Nothing is imported from the author's script adam/checks/t3_lattice.py. Three evaluators of Adam's stationary mean
field phi(G) = E[m / sqrt(v)] (dimension one, eps = 0) for a noise with finitely many atoms:

  * enum2 / enum3: direct enumeration over the atoms of 2 or 3 lags (no quadrature at all);
  * lap: the Laplace formula 1/sqrt(v) = pi^(-1/2) int lam^(-1/2) exp(-lam v) dlam, written from the statement of the
    note, with log-sum-exp evaluation of C(mu) = E exp(-mu y^2) and R(mu) = E[y exp(-mu y^2)] / C(mu), a trapezoid in
    log(lam) of step log(1/beta2)/m (m chosen so that the step is <= H0, default 0.07, i.e. a different grid from the
    author's), explicit treatment of the lags that fall below the grid;
  * mc: plain Monte Carlo of the stationary chain (only for Proposition dither and for beta1^2 >= beta2).

Noise of the note: samples in {-1, 2} with probabilities 2/3, 1/3 (sigma^2 = 2, kappa_3 = 2, span 3), so the batch
mean is xi = (3 K - b)/b, K ~ Bin(b, 1/3); sampling without replacement: K ~ Hypergeom(300, 100, b).

Usage (repository root):  python3 adam/checks/t3_attack.py [mode ...]
  modes: valid, gauss, inf, trunc, fit, small, beta2to1, wor, wor2, dither, boundary, scan, extra, skew, misc, all
  (default all; all = every mode, about 25 minutes on one core; FIT_KS=2,3 restricts the mode fit)
Results are printed and stored in adam/results/t3_attack.json (small).
"""
import json
import math
import os
import sys
import time

import numpy as np
from scipy.optimize import brentq
from scipy.signal import lfilter
from scipy.stats import binom, hypergeom

H0 = 0.07
MU_LO, MU_HI = 1e-40, 1e52
OUT = os.path.join("adam", "results", "t3_attack.json")
RES = {}


# ----------------------------------------------------------------------------------------------------------- laws
def lattice_law(b, cut=1e-24):
    K = np.arange(b + 1)
    p = binom.pmf(K, b, 1.0 / 3.0)
    keep = p > cut
    return (3.0 * K[keep] - b) / b, p[keep] / p[keep].sum()


def wor_law(n, b, cut=1e-24):
    H = np.arange(0, b + 1)
    p = hypergeom.pmf(H, n, n // 3, b)
    keep = p > cut
    return (3.0 * H[keep] - b) / b, p[keep] / p[keep].sum()


# --------------------------------------------------------------------------------------------- Laplace evaluator
def _CR(mu, y, p, sm):
    """log C(mu) and R(mu) on a vector mu for atoms y (prob p) convolved with N(0, sm^2) (sm = 0: atoms)."""
    out_logc = np.empty(mu.shape)
    out_r = np.empty(mu.shape)
    lp = np.log(p)
    chunk = max(1, 4000000 // max(1, y.size))
    for s in range(0, mu.size, chunk):
        m = mu[s:s + chunk]
        if sm > 0:
            den = 1.0 + 2.0 * m * sm * sm
            me = m / den
        else:
            den = np.ones_like(m)
            me = m
        E = lp[None, :] - me[:, None] * (y * y)[None, :]
        M = E.max(axis=1)
        X = np.exp(E - M[:, None])
        sc = X.sum(axis=1)
        out_logc[s:s + chunk] = M + np.log(sc) - 0.5 * np.log(den)
        out_r[s:s + chunk] = (X @ y) / sc / den
    return out_logc, out_r


def phi_lap(G, x, p, b1, b2, lags=None, sm=0.0, h0=H0):
    y = G + x
    Ey = float(p @ y)
    L = math.log(1.0 / b2)
    m = max(1, int(math.ceil(L / h0)))
    d = L / m
    u0 = 1.0 - b2
    nrow = int(math.ceil(math.log(MU_HI / MU_LO) / L)) + 1
    N = nrow * m
    logmu = math.log(MU_LO) + d * np.arange(N)
    logc, r = _CR(np.exp(logmu), y, p, sm)
    LC = logc.reshape(nrow, m)
    R = r.reshape(nrow, m)
    if lags is None:
        # S[q] = (1-b1) R[q] + b1 S[q-1], S[-1] = Ey (lags below the grid have R = Ey)
        if b1 == 0.0:
            S = R.copy()
        else:
            S, _ = lfilter([1.0 - b1], [1.0, -b1], R, axis=0, zi=np.full((1, m), b1 * Ey))
        logP = np.cumsum(LC, axis=0)
    else:
        S = np.zeros_like(R)
        logP = np.zeros_like(LC)
        for j in range(lags):
            wj = (1.0 - b1) * b1 ** j
            Rs = np.full_like(R, Ey)
            Ls = np.zeros_like(LC)
            if j < nrow:
                Rs[j:] = R[:nrow - j]
                Ls[j:] = LC[:nrow - j]
            S += wj * Rs
            logP += Ls
    lam = np.exp(logmu) / u0
    f = np.sqrt(lam) * S.reshape(N) * np.exp(logP.reshape(N))
    val = d * (f.sum() - 0.5 * (f[0] + f[-1]))
    wsum = 1.0 if lags is None else 1.0 - b1 ** lags
    val += 2.0 * math.sqrt(lam[0]) * wsum * Ey
    return val / math.sqrt(math.pi)


# ------------------------------------------------------------------------------------------- direct enumeration
def phi_enum(G, x, p, b1, b2, lags):
    y = G + x
    w = [(1 - b1) * b1 ** j for j in range(lags)]
    u = [(1 - b2) * b2 ** j for j in range(lags)]
    if lags == 2:
        num = w[0] * y[:, None] + w[1] * y[None, :]
        den = u[0] * (y * y)[:, None] + u[1] * (y * y)[None, :]
        with np.errstate(invalid="ignore", divide="ignore"):
            q = np.where(den > 0, num / np.sqrt(np.where(den > 0, den, 1.0)), 0.0)
        return float(p @ q @ p)
    if lags == 3:
        tot = 0.0
        num12 = w[1] * y[:, None] + w[2] * y[None, :]
        den12 = u[1] * (y * y)[:, None] + u[2] * (y * y)[None, :]
        P12 = p[:, None] * p[None, :]
        for i in range(y.size):
            num = w[0] * y[i] + num12
            den = u[0] * y[i] * y[i] + den12
            with np.errstate(invalid="ignore", divide="ignore"):
                q = np.where(den > 0, num / np.sqrt(np.where(den > 0, den, 1.0)), 0.0)
            tot += p[i] * float((q * P12).sum())
        return tot
    raise ValueError


# ---------------------------------------------------------------------------------------- Gaussian constants
def gauss_C(b1, b2, lags=None, h0=H0):
    """C = -T/(6J), J = sum_j w_j E[N_j^2/sqrt V], T = sum_j w_j E[(N_j^4 - 3 N_j^2)/sqrt V], own quadrature."""
    L = math.log(1.0 / b2)
    m = max(1, int(math.ceil(L / h0)))
    d = L / m
    u0 = 1.0 - b2
    nrow = int(math.ceil(math.log(1e30 / 1e-40) / L)) + 1
    N = nrow * m
    mu = np.exp(math.log(1e-40) + d * np.arange(N))
    logc = -0.5 * np.log1p(2 * mu)
    rJ = 1.0 / (1 + 2 * mu)
    rT = -6.0 * mu / (1 + 2 * mu) ** 2
    out = []
    for r, low in ((rJ, 1.0), (rT, 0.0)):
        R = r.reshape(nrow, m)
        LC = logc.reshape(nrow, m)
        if lags is None:
            S, _ = lfilter([1.0 - b1], [1.0, -b1], R, axis=0, zi=np.full((1, m), b1 * low))
            logP = np.cumsum(LC, axis=0)
        else:
            S = np.zeros_like(R)
            logP = np.zeros_like(LC)
            for j in range(lags):
                Rs = np.full_like(R, low)
                Ls = np.zeros_like(LC)
                Rs[j:] = R[:nrow - j]
                Ls[j:] = LC[:nrow - j]
                S += (1 - b1) * b1 ** j * Rs
                logP += Ls
        f = np.sqrt(mu / u0) * S.reshape(N) * np.exp(logP.reshape(N))
        out.append(d * (f.sum() - 0.5 * (f[0] + f[-1])) / math.sqrt(math.pi))
    J, T = out
    return -T / (6 * J), J, T


# ------------------------------------------------------------------------------------------------- zero finding
def zero_bG(b, b1, b2, lags=None, law=None, lo=-2.6, hi=2.6, nscan=27, sm=0.0, evaluator="lap", center=None,
            width=None):
    x, p = law if law is not None else lattice_law(b)
    if evaluator == "lap":
        f = lambda s: phi_lap(s / b, x, p, b1, b2, lags, sm)
    else:
        f = lambda s: phi_enum(s / b, x, p, b1, b2, lags)
    if center is not None:
        lo, hi = center - width, center + width
    ss = np.linspace(lo, hi, nscan)
    ff = np.array([f(s) for s in ss])
    roots = []
    for i in range(nscan - 1):
        if ff[i] == 0:
            roots.append(float(ss[i]))
        elif ff[i] * ff[i + 1] < 0:
            roots.append(brentq(f, ss[i], ss[i + 1], xtol=1e-14, rtol=1e-14, maxiter=200))
    return roots, (float(ff[0]), float(ff[-1]))


def author_rows():
    try:
        with open(os.path.join("adam", "results", "t3_lattice.json")) as fh:
            return json.load(fh)
    except OSError:
        return None


def author_zero(A, tag, b, b1, b2, lags=None, smooth=0.0):
    for r in A["rows"]:
        if (r["tag"] == tag and r["b"] == b and r["beta1"] == b1 and r["beta2"] == b2 and r["lags"] == lags
                and r["smooth"] == smooth):
            return r["zeros"]
    return None


def say(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------------------------------------------- modes
def mode_valid():
    """lap against enum for 2 and 3 lags, at points G that are and are not atoms; lap step halving."""
    rows = []
    for (b, b1, b2) in ((7, 0.0, 0.5), (7, 0.5, 0.5), (12, 0.9, 0.3), (30, 0.3, 0.05), (1, 0.0, 0.9)):
        x, p = lattice_law(b)
        for G in (0.0, 1.0, 1.0 / 7.0, 0.123, -0.37, 1.0 / b):
            for k in (2, 3):
                e = phi_enum(G, x, p, b1, b2, k)
                l = phi_lap(G, x, p, b1, b2, lags=k)
                rows.append(abs(e - l))
    say("valid: max |lap - enum| over %d cases (2,3 lags, atoms and non-atoms) = %.2e" % (len(rows), max(rows)))
    x, p = lattice_law(3001)
    a = phi_lap(0.1 / 3001, x, p, 0.0, 0.5)
    b_ = phi_lap(0.1 / 3001, x, p, 0.0, 0.5, h0=H0 / 2)
    c_ = phi_lap(0.1 / 3001, x, p, 0.0, 0.5, h0=0.15)
    say("valid: step halving at b=3001, beta2=0.5: %.3e ; step 0.15 vs 0.07: %.3e" % (abs(a - b_), abs(a - c_)))
    x, p = lattice_law(30)
    a = phi_lap(0.2 / 30, x, p, 0.0, 0.5)
    t = phi_lap(0.2 / 30, x, p, 0.0, 0.5, lags=300)
    say("valid: infinite vs 300 lags at b=30: %.2e" % abs(a - t))
    RES["valid"] = {"max_lap_vs_enum": max(rows), "n_cases": len(rows)}


def mode_gauss():
    claims = {(0, 0.01): 0.16371, (0, 0.1): 0.15113, (0, 0.5): 0.10962, (0, 0.9): 0.038075, (0.5, 0.5): 0.083832,
              (0.9, 0.9): 0.022066, (0.9, 0.999): 4.9384e-4, (0.9, 0.5): 0.025398677895918827,
              (0.5, 0.1): 0.08041405184265707}
    out = {}
    for (b1, b2), cl in claims.items():
        C, J, T = gauss_C(b1, b2)
        C2, _, _ = gauss_C(b1, b2, h0=H0 / 2)
        out["%g,%g" % (b1, b2)] = C
        say("gauss: C(%g,%g) = %.7g (halved step %.1e)   note: %.7g   c/2 = %.5g" % (
            b1, b2, C, abs(C - C2), cl, (1 - b1) * (1 - b2) / (1 - b1 * b2) / 2))
    for (b1, k) in ((0.0, 2), (0.0, 3), (0.0, 4), (0.0, 6), (0.5, 2), (0.5, 3)):
        C, _, _ = gauss_C(b1, 0.5, lags=k)
        out["%g,0.5,k%d" % (b1, k)] = C
        say("gauss: C_%d(%g,0.5) = %.10g" % (k, b1, C))
    for b1 in (0.5, 0.9):
        C, _, _ = gauss_C(b1, 1e-9)
        say("gauss: C(%g,1e-9) = %.4f   signum constant %.4f" % (b1, C, (1 - b1 ** 2) / (6 * (1 + b1 + b1 ** 2))))
    RES["gauss"] = out


def mode_inf(A):
    """Infinite memory: residues at b ~ 3e4 for beta2 = 0.5, 0.1, 0.01, other pairs; push b to 1e6 at small beta2."""
    out = []
    cases = [(0.0, 0.5, 30000), (0.0, 0.5, 3000), (0.0, 0.01, 30000), (0.0, 0.1, 30000), (0.5, 0.5, 30000),
             (0.9, 0.9, 30000), (0.0, 0.9, 30000)]
    for (b1, b2, b0) in cases:
        C = gauss_C(b1, b2)[0]
        vals = []
        for b in (b0, b0 + 1, b0 + 2):
            z, _ = zero_bG(b, b1, b2, center=C, width=0.3, nscan=7)
            a = author_zero(A, "main", b, b1, b2) if A else None
            vals.append(z[0] - C)
            out.append({"b1": b1, "b2": b2, "b": b, "bG": z, "C": C, "author": a})
            say("inf: (%g,%g) b=%d  bG-C = %.6e  b(bG-C) = %.5g  nroots=%d  author bG-C = %s" % (
                b1, b2, b, z[0] - C, b * (z[0] - C), len(z), "%.6e" % (a[0] - C) if a else "-"))
        say("inf:   residue spread %.3e" % (max(vals) - min(vals)))
    RES["inf"] = out


def mode_small(A):
    """beta2 small: lattice part beyond b = 3e4 (does it fall below 1/b?), and the half-lock-in point."""
    out = []
    for b2 in (0.01, 0.03):
        C = gauss_C(0.0, b2)[0]
        for b0 in (3000, 30000, 100000, 300000, 1000000):
            vals = []
            for b in (b0, b0 + 1, b0 + 2):
                z, _ = zero_bG(b, 0.0, b2, center=C, width=0.4, nscan=9)
                vals.append(z[0] - C)
            spread = max(vals) - min(vals)
            out.append({"b2": b2, "b": b0, "bG_minus_C": vals, "spread": spread})
            say("small: beta2=%g b=%d  bG-C (res 0,1,2 of b0..b0+2) = %s  spread %.3e  b*spread %.3g" % (
                b2, b0, " ".join("%.3e" % v for v in vals), spread, b0 * spread))
    RES["small"] = out


def mode_trunc(A):
    """Finite memory at beta2 = 0.5: enumeration (independent of any quadrature) against lap and the note."""
    out = []
    for (k, b1, b0, ev) in ((2, 0.0, 30000, "enum"), (2, 0.0, 3000, "enum"), (3, 0.0, 300, "enum"),
                            (3, 0.0, 3000, "enum"), (2, 0.5, 3000, "enum")):
        C = gauss_C(b1, 0.5, lags=k)[0]
        for b in (b0, b0 + 1, b0 + 2):
            x, p = lattice_law(b, cut=1e-17 if k == 3 else 1e-24)
            t0 = time.time()
            ze, _ = zero_bG(b, b1, 0.5, lags=k, law=(x, p), center=C, width=0.15, nscan=4, evaluator="enum")
            zl, _ = zero_bG(b, b1, 0.5, lags=k, center=C, width=0.15, nscan=4)
            a = author_zero(A, "trunc", b, b1, 0.5, lags=k) if A else None
            out.append({"k": k, "b1": b1, "b": b, "enum": ze, "lap": zl, "C_k": C, "author": a})
            say("trunc: k=%d b1=%g b=%d  enum bG-C_k=%s  lap=%s  author=%s  (%.0fs)" % (
                k, b1, b, ["%.5e" % (z - C) for z in ze], ["%.5e" % (z - C) for z in zl],
                ["%.5e" % (z - C) for z in a] if a else "-", time.time() - t0))
    RES["trunc"] = out


def mode_fit(A):
    """Exponent of the residue-dependent part with k lags (beta2 = 0.5, beta1 = 0): least-squares slope."""
    out = {}
    bs = [300, 1000, 3000, 10000, 30000, 100000]
    ks = [int(v) for v in os.environ.get("FIT_KS", "2,3,4,6").split(",")]
    for k in ks:
        C = gauss_C(0.0, 0.5, lags=k)[0]
        sp, spd, mean, allv = [], [], [], []
        for b0 in bs:
            bb = np.array([b0, b0 + 1, b0 + 2], dtype=float)
            vals = np.array([zero_bG(int(b), 0.0, 0.5, lags=k, center=C, width=0.15, nscan=4)[0][0] - C for b in bb])
            sp.append(float(vals.max() - vals.min()))
            # detrended: remove the regular term c/b (c = mean of b (bG - C_k) over the three b), which drifts by
            # about 2c/b^2 across b0..b0+2 and is not a lattice effect
            cc = float(np.mean(vals * bb))
            dv = vals - cc / bb
            spd.append(float(dv.max() - dv.min()))
            mean.append(cc)
            allv.append(list(vals))
        lb = np.log(bs)
        res = {"b": bs, "vals": allv, "spread": sp, "spread_detrended": spd, "c_regular": mean}
        for lab, arr in (("raw", sp), ("detrended", spd)):
            s1 = np.polyfit(lb, np.log(arr), 1)[0]
            s2 = np.polyfit(lb[2:], np.log(arr[2:]), 1)[0]
            loc = np.diff(np.log(arr)) / np.diff(lb)
            res["slope_all_" + lab] = float(s1)
            res["slope_b>=3000_" + lab] = float(s2)
            res["local_" + lab] = [float(v) for v in loc]
            say("fit: k=%d %s spreads %s" % (k, lab, " ".join("%.3e" % s for s in arr)))
            say("fit: k=%d %s slope (all b) %.4f, (b>=3000) %.4f, local %s; claimed %.2f" % (
                k, lab, s1, s2, " ".join("%.3f" % v for v in loc), -(k - 1) / 2))
        out[k] = res
    RES["fit"] = out


def mode_beta2to1(A):
    out = []
    xl = np.array([-1.0, 2.0])
    pl = np.array([2 / 3, 1 / 3])
    for b1 in (0.0, 0.9):
        for b2 in (0.99, 0.995, 0.999):
            d = 1 - b2
            c = (1 - b1) * d / (1 - b1 * b2)
            for sm in (0.0, 0.5):
                s2 = 2.0 + sm * sm
                Gh = c * 2.0 / (2 * s2)
                f = lambda G: phi_lap(G, xl, pl, b1, b2, sm=sm)
                z = brentq(f, 0.5 * Gh, 1.5 * Gh, xtol=1e-16, rtol=1e-15)
                a = author_zero(A, "beta2to1", 1, b1, b2, smooth=sm) if A else None
                rat = (z / Gh - 1) / d
                out.append({"b1": b1, "b2": b2, "smooth": sm, "G": z, "Ghat": Gh, "ratio": rat, "author": a})
                say("beta2to1: b1=%g b2=%g smooth=%g  G*=%.10e Ghat=%.6e (G*/Ghat-1)/delta=%.5f  author %s" % (
                    b1, b2, sm, z, Gh, rat, "%.5f" % ((a[0] / Gh - 1) / d) if a else "-"))
    # edge of the hypothesis delta <= (1-beta1^2)/2 : beta1 = sqrt(1 - 2 delta), and just outside
    for d in (0.02, 0.01, 0.005, 0.0025):
        for lab, b1 in (("edge", math.sqrt(1 - 2 * d)), ("out x4", math.sqrt(1 - d / 2))):
            b2 = 1 - d
            c = (1 - b1) * d / (1 - b1 * b2)
            Gh = c / 2
            f = lambda G: phi_lap(G, xl, pl, b1, b2)
            z = brentq(f, 0.2 * Gh, 3 * Gh, xtol=1e-16, rtol=1e-15)
            out.append({"b1": b1, "b2": b2, "case": lab, "G": z, "Ghat": Gh})
            say("beta2to1 %s: delta=%g b1=%.6f  (G*-Ghat)/delta^2 = %.4f  (G*/Ghat-1)/delta = %.4f" % (
                lab, d, b1, (z - Gh) / d ** 2, (z / Gh - 1) / d))
    RES["beta2to1"] = out


def mode_wor(A):
    out = []
    for (b1, b2, b) in ((0.0, 0.5, 30), (0.0, 0.5, 100), (0.0, 0.5, 150), (0.0, 0.5, 270), (0.9, 0.99, 30)):
        C = gauss_C(b1, b2)[0]
        z, _ = zero_bG(b, b1, b2, law=wor_law(300, b), center=0.0, width=0.5, nscan=6)
        law = C * (300 - 2 * b) / 298
        out.append({"b1": b1, "b2": b2, "b": b, "bG": z, "law": law})
        say("wor: (%g,%g) n=300 b=%d  bG*=%s  C(n-2b)/(n-2)=%.5f  C(n-2b)/n=%.5f" % (
            b1, b2, b, ["%.5f" % v for v in z], law, C * (300 - 2 * b) / 300))
    RES["wor"] = out


def mode_wor2(A):
    """Is the agreement with C (n-2b)/(n-2) at n = 300, b = 30 (7e-5) beyond the size of the second-order term?
    Compare residues b = 29..33 without replacement, and the same b with replacement."""
    out = []
    C = gauss_C(0.0, 0.5)[0]
    for b in (27, 28, 29, 30, 31, 32, 33, 60, 61, 62):
        zw, _ = zero_bG(b, 0.0, 0.5, law=wor_law(300, b), center=0.0, width=0.5, nscan=6)
        zr, _ = zero_bG(b, 0.0, 0.5, center=C, width=0.3, nscan=7)
        law1 = C * (300 - 2 * b) / 298
        law2 = C * (300 - 2 * b) / 300
        out.append({"b": b, "wor": zw[0], "wr": zr[0], "law_n-2": law1, "law_n": law2})
        say("wor2: b=%d  without repl. bG*=%.5f (vs (n-2b)/(n-2): %+.1e, vs (n-2b)/n: %+.1e) | with repl. bG*-C=%+.1e" % (
            b, zw[0], zw[0] - law1, zw[0] - law2, zr[0] - C))
    RES["wor2"] = out


def skew_law(b, k, cut=1e-24):
    """Batch mean of b samples in {-1, k} with P(k) = 1/(k+1): sigma^2 = k, kappa_3 = k(k-1), span k+1."""
    K = np.arange(b + 1)
    p = binom.pmf(K, b, 1.0 / (k + 1))
    keep = p > cut
    return ((k + 1.0) * K[keep] - b) / b, p[keep] / p[keep].sum()


def mode_skew(A):
    """Strongly skewed two-point lattice law (k = 99: h/sigma = 10.05, (h/2 pi sigma)^2 = 2.56, M/sigma = 9.95),
    infinite memory, beta1 = 0: residue (phase of b/(k+1)) effects at b ~ 3e4 for beta2 = 0.5, 0.1, 0.01."""
    out = []
    k = 99
    for b2 in (0.5, 0.1, 0.01):
        C = gauss_C(0.0, b2)[0]
        target = C * (k - 1.0)                       # C kappa_3 / sigma^2
        vals = []
        for b in (30000, 30025, 30050, 30075, 30100):
            z, _ = zero_bG(b, 0.0, b2, law=skew_law(b, k), center=target, width=0.5 * target + 2.0, nscan=9)
            vals.append(z[0] - target)
            out.append({"k": k, "b2": b2, "b": b, "bG": z, "target": target})
        say("skew: k=%d beta2=%g  C kappa3/sigma^2=%.5f  bG*-target at b=30000+{0,25,50,75,100}: %s  spread %.3e (rel. %.1e)" % (
            k, b2, target, " ".join("%+.3e" % v for v in vals), max(vals) - min(vals), (max(vals) - min(vals)) / target))
    RES["skew"] = out


def mode_misc(A):
    """beta2 = 0 lock-in (sign descent, exact binomial), the binomial fact of Remark nonunif, the jump formula of
    Lemma elem (v) by enumeration, and a cross-check of phi against adam/lab/meanfield.py (another agent's code)."""
    out = {}
    lock = {}
    for b in (9, 10, 11, 30, 31, 32, 99, 100, 101, 300, 301, 302, 999, 1000, 1001, 3000, 3001, 3002, 9999, 10000,
              10001, 30000, 30001, 30002):
        at = 3.0 * np.arange(b + 1) - b
        p = binom.pmf(np.arange(b + 1), b, 1.0 / 3.0)
        ss = np.linspace(-2.5, 2.5, 5001)
        ph = np.array([p[at > -s].sum() - p[at < -s].sum() for s in ss])
        ch = np.nonzero(np.sign(ph[:-1]) * np.sign(ph[1:]) <= 0)[0]
        lock[b] = sorted(set(float(np.round(ss[i], 2)) for i in ch))
    say("misc: beta2=0 (sign descent) sign change of phi at bG = %s" % lock)
    q = np.arange(0, 10001)
    v = binom.cdf(q, 3 * q + 1, 1.0 / 3.0)
    say("misc: min over b=3q+1<=30001 of P(Bin(b,1/3)<=q) = %.6f (> 1/2: %s)" % (v.min(), bool((v > 0.5).all())))
    jumps = []
    for (b, b1, b2, k, G) in ((4, 0.5, 0.5, 2, 1.0), (4, 0.5, 0.5, 3, 1.0), (5, 0.0, 0.3, 2, 0.4), (6, 0.9, 0.2, 3, 0.5)):
        x, p = lattice_law(b)
        P = p[np.argmin(abs(x + G))]
        w = [(1 - b1) * b1 ** j for j in range(k)]
        u = [(1 - b2) * b2 ** j for j in range(k)]
        pred = 2 * P ** k * sum(w) / math.sqrt(sum(u))
        jump = phi_enum(G + 1e-9, x, p, b1, b2, k) - phi_enum(G - 1e-9, x, p, b1, b2, k)
        jumps.append([b, b1, b2, k, G, jump, pred])
        say("misc: jump of phi_{b,k} at an atom: b=%d b1=%g b2=%g k=%d G=%g: %.8f, Lemma elem (v): %.8f" % (
            b, b1, b2, k, G, jump, pred))
    cross = []
    try:
        sys.path.insert(0, os.path.join("adam", "lab"))
        import meanfield as mf
        for (b, b1, b2, s) in ((3001, 0.0, 0.5, 0.1096), (300, 0.5, 0.5, 0.2), (31, 0.9, 0.9, 0.03),
                               (1000, 0.0, 0.01, 0.5), (30, 0.0, 0.001, 0.9)):
            law = mf.lattice_batch_law([-1.0, 2.0], [2 / 3, 1 / 3], b)
            a = mf.phi_exact(law, s / b, b1, b2)
            a = a[0] if isinstance(a, tuple) else a
            x, p = lattice_law(b)
            mine = phi_lap(s / b, x, p, b1, b2)
            cross.append([b, b1, b2, s, float(a), mine])
            say("misc: phi at bG=%g, b=%d, (%g,%g): meanfield.py %.15e, this script %.15e, diff %.1e" % (
                s, b, b1, b2, a, mine, abs(a - mine)))
    except Exception as exc:                      # the other agent's module may change; not needed for the rest
        say("misc: meanfield.py cross-check skipped (%s)" % exc)
    gtr = []
    for (b1, b2) in ((0.0, 0.5), (0.5, 0.5), (0.9, 0.5), (0.5, 0.1), (0.9, 0.9)):
        C, J, T = gauss_C(b1, b2)
        row = []
        for K in (6, 10, 20, 40):
            CK, JK, TK = gauss_C(b1, b2, lags=K)
            row.append([K, (abs(JK - J) + abs(TK - T)) / (b1 ** K + b2 ** K)])
        gtr.append([b1, b2, row])
        say("misc: Lemma gauss (ii) (|J_K-J|+|T_K-T|)/(b1^K+b2^K) at (%g,%g), K=6,10,20,40: %s" % (
            b1, b2, " ".join("%.3g" % r[1] for r in row)))
    out = {"lock_in": {str(k): v for k, v in lock.items()}, "min_median_prob": float(v.min()), "jumps": jumps,
           "meanfield_cross": cross, "gauss_trunc_ratio": gtr}
    RES["misc"] = out


def _stationary_v(rng, n, G, b, b2, nlag):
    x = (3.0 * rng.binomial(b, 1 / 3, size=(n, nlag)) - b) / b
    u = (1 - b2) * b2 ** np.arange(nlag)
    return ((G + x) ** 2) @ u


def mode_dither(A):
    """Proposition dither: sqrt(1-beta2) phi_b(G) = E sign(G + xi0 + tau W), W density (1+w^2)^(-3/2)/2,
    tau^2 = beta2 v'/(1-beta2), v' independent copy of v. Monte Carlo with common random numbers vs exact lap."""
    rng = np.random.default_rng(12345)
    n = 2000000
    out = []
    for (b, b2, s) in ((10, 0.3, 0.5), (10, 0.05, 1.0), (31, 0.5, 0.1), (4, 0.01, -0.3)):
        G = s / b
        x, p = lattice_law(b)
        ex = math.sqrt(1 - b2) * phi_lap(G, x, p, 0.0, b2)
        vp = _stationary_v(rng, n, G, b, b2, 80)
        xi0 = (3.0 * rng.binomial(b, 1 / 3, size=n) - b) / b
        T = rng.standard_t(2, size=n) / math.sqrt(2.0)
        tau = np.sqrt(b2 * vp / (1 - b2))
        sg = np.sign(G + xi0 + tau * T)
        # same draws, direct statistic m/sqrt(v) with v = u0 g0^2 + beta2 v'
        g0 = G + xi0
        direct = math.sqrt(1 - b2) * g0 / np.sqrt((1 - b2) * g0 ** 2 + b2 * vp)
        out.append({"b": b, "b2": b2, "G": G, "exact": ex, "mc_sign": float(sg.mean()),
                    "se_sign": float(sg.std() / math.sqrt(n)), "mc_direct": float(direct.mean()),
                    "se_direct": float(direct.std() / math.sqrt(n))})
        say("dither: b=%d b2=%g bG=%g exact %.6f | E sign(G+xi+tau W) = %.6f +- %.6f | direct MC %.6f +- %.6f (n=%d)" % (
            b, b2, s, ex, sg.mean(), sg.std() / math.sqrt(n), direct.mean(), direct.std() / math.sqrt(n), n))
    RES["dither"] = out


def mode_boundary(A):
    """beta1^2 >= beta2 (outside Theorem A) and the edge beta1 -> sqrt(beta2): infinite memory, lattice law."""
    out = []
    for (b1, b2, b0, tag) in ((0.9, 0.5, 30000, "other"), (0.5, 0.1, 30000, "other"), (0.7, 0.5, 3000, None),
                              (0.7, 0.5, 30000, None), (0.75, 0.5, 30000, None), (0.95, 0.5, 30000, None),
                              (0.99, 0.5, 3000, None)):
        C = gauss_C(b1, b2)[0]
        vals = []
        for b in (b0, b0 + 1, b0 + 2):
            z, ends = zero_bG(b, b1, b2, center=C, width=0.3, nscan=7)
            a = author_zero(A, tag, b, b1, b2) if (A and tag) else None
            vals.append(z[0] - C if z else float("nan"))
            out.append({"b1": b1, "b2": b2, "b": b, "bG": z, "C": C, "author": a})
            say("boundary: (%g,%g) b=%d C=%.6f bG-C=%s author=%s nroots=%d" % (
                b1, b2, b, C, ["%.4e" % (v - C) for v in z], ["%.4e" % (v - C) for v in a] if a else "-", len(z)))
    RES["boundary"] = out


def mode_scan(A):
    """Fine scans of s = bG (step 0.004 on [-2.6, 2.6], and coarse on [-3b, 3b]) for extra sign changes,
    at the small batch sizes of the note where the lattice is strongest."""
    out = []
    for (b1, b2) in ((0.0, 1e-3), (0.0, 0.01), (0.0, 0.1), (0.5, 0.5), (0.9, 0.9), (0.9, 0.5), (0.5, 0.1),
                     (0.7, 0.5), (0.95, 0.3)):
        for b in (9, 10, 11, 30, 31, 32):
            x, p = lattice_law(b)
            ss = np.concatenate([np.linspace(-2.6, 2.6, 1301), np.linspace(-3 * b, 3 * b, 301)])
            ss.sort()
            ff = np.array([phi_lap(s / b, x, p, b1, b2) for s in ss])
            ch = np.nonzero(np.sign(ff[:-1]) * np.sign(ff[1:]) < 0)[0]
            zs = [float(0.5 * (ss[i] + ss[i + 1])) for i in ch]
            a = None
            for tag in ("main", "other", "cross"):
                a = a or (author_zero(A, tag, b, b1, b2) if A else None)
            out.append({"b1": b1, "b2": b2, "b": b, "sign_changes": zs, "author": a})
            flag = "" if len(zs) == 1 else "   <-- %d sign changes" % len(zs)
            say("scan: (%g,%g) b=%d sign changes at bG ~ %s author %s%s" % (
                b1, b2, b, ["%.3f" % z for z in zs], ["%.4f" % z for z in a] if a else "-", flag))
    RES["scan"] = out


def mode_extra(A):
    """Crossover entries, half lock-in point, finite memory with beta1^2 > beta2, the (0.9, 0.999) entry."""
    out = []
    for (b2, b0) in ((1e-3, 300), (1e-3, 3000), (1e-3, 350), (1e-4, 3500), (3e-3, 117)):
        C = gauss_C(0.0, b2)[0]
        vals = []
        for b in (b0, b0 + 1, b0 + 2):
            z, _ = zero_bG(b, 0.0, b2, lo=-1.6, hi=1.6, nscan=33)
            a = author_zero(A, "cross", b, 0.0, b2) if A else None
            vals.append(z[0] - C)
            say("extra cross: beta2=%g b=%d bG-C=%s author=%s" % (b2, b, ["%.5f" % (v - C) for v in z],
                                                                ["%.5f" % (v - C) for v in a] if a else "-"))
        out.append({"b2": b2, "b": b0, "vals": vals, "spread": max(vals) - min(vals)})
        say("extra cross: beta2=%g b=%d..%d  b*beta2=%.3f spread %.4f" % (b2, b0, b0 + 2, b0 * b2, max(vals) - min(vals)))
    for (b1, b2, k, b0) in ((0.9, 0.1, 2, 3000), (0.9, 0.1, 2, 30000), (0.9, 0.1, 3, 300), (0.9, 0.1, 3, 3000)):
        C = gauss_C(b1, b2, lags=k)[0]
        vals = []
        for b in (b0, b0 + 1, b0 + 2):
            x, p = lattice_law(b, cut=1e-17 if k == 3 else 1e-24)
            z, _ = zero_bG(b, b1, b2, lags=k, law=(x, p), center=C, width=0.3, nscan=7, evaluator="enum")
            vals.append(z[0] - C)
        out.append({"b1": b1, "b2": b2, "k": k, "b": b0, "C_k": C, "vals": vals})
        say("extra finite: (%g,%g) k=%d b=%d C_k=%.6f bG-C_k=%s spread %.3e" % (
            b1, b2, k, b0, C, ["%.3e" % v for v in vals], max(vals) - min(vals)))
    C = gauss_C(0.9, 0.999)[0]
    for b in (300, 301, 302):
        z, _ = zero_bG(b, 0.9, 0.999, center=C, width=0.05, nscan=5)
        a = author_zero(A, "other", b, 0.9, 0.999) if A else None
        say("extra (0.9,0.999) b=%d b(bG-C)=%.4e author %s" % (b, b * (z[0] - C), "%.4e" % (b * (a[0] - C)) if a else "-"))
    RES["extra"] = out


def main():
    modes = sys.argv[1:] or ["all"]
    if "all" in modes:
        modes = ["valid", "gauss", "inf", "trunc", "fit", "small", "beta2to1", "wor", "wor2", "dither", "boundary",
                 "scan", "extra", "skew", "misc"]
    A = author_rows()
    for md in modes:
        t0 = time.time()
        fn = globals()["mode_" + md]
        if md in ("valid", "gauss"):
            fn()
        else:
            fn(A)
        say("[%s done in %.0f s]" % (md, time.time() - t0))
        old = {}
        if os.path.exists(OUT):                 # merge: other modes may have been written by another process
            with open(OUT) as fh:
                old = json.load(fh)
        for key, val in RES.items():
            if isinstance(val, dict) and isinstance(old.get(key), dict):
                old[key].update({str(kk): vv for kk, vv in val.items()})
            else:
                old[key] = val
        with open(OUT, "w") as fh:
            json.dump(old, fh, indent=1, default=float)


if __name__ == "__main__":
    main()
