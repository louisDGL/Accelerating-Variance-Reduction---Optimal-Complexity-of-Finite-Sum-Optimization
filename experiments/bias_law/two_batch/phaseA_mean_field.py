"""Phase A of the two-batch study: zeros of the mean fields, without any dynamics.

Additive-noise model. The stochastic gradient at a point whose exact gradient is G is G + xi_b, xi_b the mean of b
i.i.d. centred K x d noise matrices with i.i.d. entries Exp(1) - 1 (variance 1, third cumulant 2). The entries of
xi_b are then exactly Gamma(b, 1)/b - 1, and a nested pair is xi_2b = (xi_b + xi_b')/2 with xi_b, xi_b' independent.

Fields (Phi_b(G) = E polar(G + xi_b), polar = sign for 1 x 1, normalization for 1 x d):
    plain, batch b      Phi_b              zero G_b      (the bias of Muon at batch b:  -G_b is a nuclear median)
    plain, batch 2b     Phi_2b             zero G_2b     (Muon with the gradient budget of the corrected step)
    corrected           sqrt(2) Phi_2b - Phi_b           (the two-batch step; R1 and R2 have this same mean field)
    naive               2 Phi_2b - Phi_b                 (Richardson weight; predicted zero: 0.2265 G_b)
By exchangeability of the entries the zeros are multiples c 11^T of the all-ones matrix: the scalar equation
<field(c 11^T), 11^T> = 0 is solved with common random numbers (one sample of S nested pairs per replication), and
the Monte-Carlo error is the standard error over independent replications. For 1 x 1 the fields are exact
(regularized incomplete gamma function) and the zeros are found by bracketing.

Sizes: 1x1 (exact), 1xd and 2xd (closed forms: the projection of polar(c 11^T + N) on 11^T is an explicit function of
five sufficient statistics of N, so that 10^8 samples are cheap), and any K x d by SVD (slow: small S).

Usage:  python3 phaseA_mean_field.py SIZE [--S 2000000] [--reps 50] [--bmax 256] [--workers 8]
        SIZE in 1x1, 1x3, 2x3, 3x3, ...   Output: results/bias_law/two_batch/phaseA_<SIZE>.json
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.optimize import brentq
from scipy.special import gammainc

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(ROOT, "results", "bias_law", "two_batch")
SQ2 = float(np.sqrt(2.0))
NAIVE_RATIO = (SQ2 - 1.0) / (2.0 * SQ2 - 1.0)        # predicted zero of 2 Phi_2b - Phi_b over the zero of Phi_b


# ----------------------------------------------------------------------------------------------------------------------
# 1 x 1: exact
# ----------------------------------------------------------------------------------------------------------------------
def f_exact(b, g):
    """E sign(g + xi_b) for xi_b = Gamma(b, 1)/b - 1."""
    return 1.0 - 2.0 * gammainc(b, b * (1.0 - g))


def zeros_1x1(b):
    plain = brentq(lambda g: f_exact(b, g), -0.9, 0.9, xtol=1e-16, rtol=1e-15)
    plain2 = brentq(lambda g: f_exact(2 * b, g), -0.9, 0.9, xtol=1e-16, rtol=1e-15)
    w = 0.4 / np.sqrt(b)

    def bracketed(alpha):
        h = lambda g: alpha * f_exact(2 * b, g) - f_exact(b, g)
        assert h(-w) < 0 < h(w), (b, alpha, h(-w), h(w))
        return brentq(h, -w, w, xtol=1e-18, rtol=1e-15)

    return {"b": b, "plain": plain, "plain2": plain2, "corr": bracketed(SQ2), "naive": bracketed(2.0)}


# ----------------------------------------------------------------------------------------------------------------------
# projections p(c) = sum of the entries of polar(c 11^T + N), for a stack of noise matrices N
# ----------------------------------------------------------------------------------------------------------------------
class Proj1:
    """1 x d: polar(v) = v / |v|."""

    def __init__(self, N):
        v = N[:, 0, :]
        self.d = v.shape[1]
        self.r = v.sum(1)
        self.a = (v * v).sum(1)

    def __call__(self, c):
        return (self.r + self.d * c) / np.sqrt(self.a + 2.0 * c * self.r + self.d * c * c)


class Proj2:
    """2 x d, full row rank: polar(M) = (M M^T)^(-1/2) M, with the closed-form inverse square root of a 2 x 2 matrix:
    for A = [[a, e], [e, f]], s = sqrt(det A), t = sqrt(a + f + 2 s): A^(-1/2) = [[f + s, -e], [-e, a + s]] / (s t)."""

    def __init__(self, N):
        u, v = N[:, 0, :], N[:, 1, :]
        self.d = u.shape[1]
        self.a0 = (u * u).sum(1); self.f0 = (v * v).sum(1); self.e0 = (u * v).sum(1)
        self.r1 = u.sum(1); self.r2 = v.sum(1)

    def __call__(self, c):
        d = self.d
        a = self.a0 + 2.0 * c * self.r1 + d * c * c
        f = self.f0 + 2.0 * c * self.r2 + d * c * c
        e = self.e0 + c * (self.r1 + self.r2) + d * c * c
        s = np.sqrt(np.maximum(a * f - e * e, 0.0))
        t = np.sqrt(a + f + 2.0 * s)
        return ((f + s - e) * (self.r1 + d * c) + (a + s - e) * (self.r2 + d * c)) / (s * t)


class ProjSVD:
    def __init__(self, N):
        self.N = N

    def __call__(self, c):
        U, s, Vt = np.linalg.svd(self.N + c, full_matrices=False)
        return np.einsum('sik,skj->s', U, Vt)


def make_proj(N):
    K = N.shape[1]
    return Proj1(N) if K == 1 else Proj2(N) if K == 2 else ProjSVD(N)


def secant(h, c0, c1, tol=1e-10, itmax=12):
    h0, h1 = h(c0), h(c1)
    for _ in range(itmax):
        if h1 == h0:
            break
        c2 = c1 - h1 * (c1 - c0) / (h1 - h0)
        c0, h0, c1 = c1, h1, c2
        h1 = h(c1)
        if abs(c1 - c0) < tol:
            break
    return c1, h1


def one_replication(args):
    K, d, b, rep, S, base_seed = args
    rng = np.random.default_rng(np.random.SeedSequence([base_seed, K, d, b, rep]))
    N1 = rng.gamma(b, 1.0, size=(S, K, d)) / b - 1.0
    N2 = rng.gamma(b, 1.0, size=(S, K, d)) / b - 1.0
    p1, p2, pm = make_proj(N1), make_proj(N2), make_proj(0.5 * (N1 + N2))
    del N1, N2
    Kd = K * d
    hb = lambda c: 0.5 * (p1(c).mean() + p2(c).mean()) / Kd            # Phi_b, 2 S samples
    h2 = lambda c: pm(c).mean() / Kd                                   # Phi_2b, S samples
    hc = lambda c: SQ2 * h2(c) - hb(c)
    hn = lambda c: 2.0 * h2(c) - hb(c)
    out = {"b": b, "rep": rep, "hb0": hb(0.0), "h2b0": h2(0.0)}
    eps = 0.02 / np.sqrt(b)
    out["slope_b"] = (hb(eps) - hb(-eps)) / (2 * eps)
    out["slope_2b"] = (h2(eps) - h2(-eps)) / (2 * eps)
    out["plain"], out["res_plain"] = secant(hb, 0.0, 0.3 / b)
    out["plain2"], out["res_plain2"] = secant(h2, 0.0, 0.15 / b)
    out["corr"], out["res_corr"] = secant(hc, 0.0, 0.02 / b)
    out["naive"], out["res_naive"] = secant(hn, 0.0, 0.07 / b)
    return out


def summarize(rows, K, d):
    """Mean and standard error over the replications, per batch size; nuclear norm of c 11^T is |c| sqrt(K d)."""
    scale = float(np.sqrt(K * d))
    summ = []
    for b in sorted({r["b"] for r in rows}):
        rb = [r for r in rows if r["b"] == b]
        R = len(rb)
        row = {"b": b, "reps": R}
        for key in ("plain", "plain2", "corr", "naive", "hb0", "h2b0", "slope_b", "slope_2b"):
            v = np.array([r[key] for r in rb])
            row[key] = float(v.mean())
            row[key + "_se"] = float(v.std(ddof=1) / np.sqrt(R)) if R > 1 else 0.0
        ratio = np.array([r["naive"] / r["plain"] for r in rb])
        row["naive_over_plain"] = float(ratio.mean())
        row["naive_over_plain_se"] = float(ratio.std(ddof=1) / np.sqrt(R)) if R > 1 else 0.0
        row["nuc_scale"] = scale
        summ.append(row)
    return summ


def fit_slope(rows, key, bmin, bmax, n_boot=400, seed=0):
    """Log-log slope of |zero| against b over bmin <= b <= bmax, from the per-batch means; bootstrap over replications."""
    bs = [b for b in sorted({r["b"] for r in rows}) if bmin <= b <= bmax]
    data = {b: np.array([r[key] for r in rows if r["b"] == b]) for b in bs}

    def slope(means):
        if np.any(np.sign(means) != np.sign(means[0])) or np.any(means == 0):
            return np.nan
        return float(np.polyfit(np.log(bs), np.log(np.abs(means)), 1)[0])

    est = slope(np.array([data[b].mean() for b in bs]))
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        boots.append(slope(np.array([rng.choice(data[b], len(data[b])).mean() for b in bs])))
    boots = np.array(boots)
    ok = np.isfinite(boots)
    return {"key": key, "bmin": bmin, "bmax": bmax, "slope": est,
            "boot_se": float(boots[ok].std()) if ok.sum() > 10 else None, "boot_valid": int(ok.sum()), "n_boot": n_boot}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("size")
    ap.add_argument("--S", type=int, default=2_000_000)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--bmax", type=int, default=256)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261209)
    a = ap.parse_args()
    K, d = (int(x) for x in a.size.split("x"))
    os.makedirs(OUT, exist_ok=True)
    bs = [2 ** k for k in range(0, 20) if 2 ** k <= a.bmax]
    t0 = time.time()
    if (K, d) == (1, 1):
        rows = [zeros_1x1(b) for b in [2 ** k for k in range(0, 13)]]
        for r in rows:
            r["naive_over_plain"] = r["naive"] / r["plain"]
        res = {"size": "1x1", "method": "exact (regularized incomplete gamma function), bracketing", "rows": rows,
               "naive_ratio_predicted": NAIVE_RATIO}
        for r in rows:
            print(f"b={r['b']:5d}  plain b*g={r['b'] * r['plain']:.5f}  plain(2b) b*g={r['b'] * r['plain2']:.5f}  "
                  f"corr g={r['corr']:+.3e} (b^2*g={r['b'] ** 2 * r['corr']:+.3e})  naive/plain={r['naive_over_plain']:.4f}")
    else:
        tasks = [(K, d, b, rep, a.S, a.seed) for b in bs for rep in range(a.reps)]
        rows = []
        with Pool(a.workers) as pool:
            for i, r in enumerate(pool.imap_unordered(one_replication, tasks, chunksize=1)):
                rows.append(r)
                if (i + 1) % max(1, len(tasks) // 20) == 0:
                    print(f"  {i + 1}/{len(tasks)} replications, {time.time() - t0:.0f} s", flush=True)
        summ = summarize(rows, K, d)
        fits = [fit_slope(rows, "plain", 4, a.bmax), fit_slope(rows, "corr", 2, 32), fit_slope(rows, "corr", 4, 64),
                fit_slope(rows, "corr", 1, 16), fit_slope(rows, "naive", 4, a.bmax)]
        res = {"size": a.size, "K": K, "d": d, "S_pairs_per_replication": a.S, "reps": a.reps, "seed": a.seed,
               "noise": "i.i.d. entries Exp(1) - 1; batch means exact Gamma(b,1)/b - 1; nested pair xi_2b = (xi_b + xi_b')/2",
               "method": "scalar equation along 11^T, common random numbers, secant; s.e. over replications",
               "naive_ratio_predicted": NAIVE_RATIO, "summary": summ, "fits": fits, "replications": rows,
               "seconds": time.time() - t0}
        sc = np.sqrt(K * d)
        for r in summ:
            print(f"b={r['b']:4d}  plain b|G|*={r['b'] * sc * r['plain']:.4f}+-{r['b'] * sc * r['plain_se']:.4f}  "
                  f"corr |G|*={sc * r['corr']:+.3e}+-{sc * r['corr_se']:.1e} (b^2 x {r['b'] ** 2 * sc * r['corr']:+.4f})  "
                  f"naive/plain={r['naive_over_plain']:.4f}+-{r['naive_over_plain_se']:.4f}  "
                  f"slope ratio={r['slope_2b'] / r['slope_b']:.4f}")
        for f in fits:
            print("  fit", f)
    path = os.path.join(OUT, f"phaseA_{a.size}.json")
    with open(path, "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"written {path} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
