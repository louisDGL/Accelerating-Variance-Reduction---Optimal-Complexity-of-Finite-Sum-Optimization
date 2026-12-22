#!/usr/bin/env python3
"""Numerical attack on note T4 (paper/adam/notes/t4_finite_sums.tex), agent T4-attack, 2026-12-22.

Own implementation from the statements of the note; the paper's instance generators (muon/lab, read only) are used for
the data X, Y, lam only, and the minimizers are recomputed here from the normal equations (least squares).
Parts (run all with no argument, or select with --parts A,B,...):
  A  Lemma dir: B_t = sup over t (monotone?), sharp constant c* = sup (|a| - aO)/Delta against c = (1+B)max(1,B),
     adversarial search (random + local optimization), |O| <= B.
  B  Floors of table-fed Adam at a constant learning rate (eps = 0), least squares n=40, d=6, K=3, kappa=100, seed 5:
     many chains, common random numbers across eta and (b1, b2); D/eta^2 over the second half.
  C  Geometric cooldowns eta_t = 0.05 q^(t/n): fraction of chains on schedule (D_T/eta_T^2 < 1e3 after 150 passes),
     24 chains per q, threshold against q* = b2^(n/2) for several (b2, n); independent sampling against reshuffling.
  D  Per-sample condition numbers R_P^2/mu_P of Table kappa (least-squares rows and one softmax identity entry),
     recomputed; best diagonal metric found by direct optimization on the rotated instances.
  E  SAGA at its certified step against SAGA at tuned steps on ls-cond (axis) and the raw table metric (power 1).
Usage from the repository root:  OPENBLAS_NUM_THREADS=1 nice -n 19 python3 adam/checks/t4_attack.py [--parts A,B]
Writes adam/results/t4_attack.json (small).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (os.path.join(ROOT, "muon", "experiments"), os.path.join(ROOT, "muon"), ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)
OUT = os.path.join(ROOT, "adam", "results", "t4_attack.json")


# ------------------------------------------------------------------------------------------------------------------
# data (paper generators, read only) and my own least-squares minimizer
# ------------------------------------------------------------------------------------------------------------------
def ls_data(n, d=6, K=3, kappa=100.0, alpha=1.0, seed=5, rotate=True):
    from lab import problems
    p = problems.make_matrix_ls(n=n, d=d, K=K, kappa=kappa, alpha=alpha, seed=seed, rotate=rotate)
    X, Y, lam = np.asarray(p.X, float), np.asarray(p.Y, float), float(p.lam)
    A = X.T @ X / n + lam * np.eye(d)
    Ws = np.linalg.solve(A, (Y.T @ X / n).T).T          # W A = Y^T X / n
    g = (Ws @ X.T - Y.T) @ X / n + lam * Ws
    assert np.abs(g).max() < 1e-12, np.abs(g).max()
    return X, Y, lam, Ws


# ------------------------------------------------------------------------------------------------------------------
# A. Lemma dir
# ------------------------------------------------------------------------------------------------------------------
def adam_weights(b1, b2, t):
    k = np.arange(t + 1)
    w = (1 - b1) * b1 ** k / (1 - b1 ** (t + 1))
    u = (1 - b2) * b2 ** k / (1 - b2 ** (t + 1))
    return w, u


def part_A(rng):
    out = {}
    pairs = [(0.9, 0.999), (0.9, 0.99), (0.9, 0.9), (0.9, 0.85), (0.9, 0.82), (0.99, 0.999), (0.5, 0.3),
             (0.0, 0.5), (0.95, 0.91), (0.3, 0.1)]
    print("A. Lemma dir: B (limit formula), sup_t B_t, argmax t; sharp c* (adversarial) vs c = (1+B)max(1,B)")
    for b1, b2 in pairs:
        r = b1 * b1 / b2
        Blim = math.sqrt((1 - b1) ** 2 / ((1 - b2) * (1 - r)))
        ts = np.arange(0, 20000)
        S = np.cumsum(r ** ts)
        Bt2 = (1 - b1) ** 2 * (1 - b2 ** (ts + 1)) / ((1 - b2) * (1 - b1 ** (ts + 1)) ** 2) * S
        Bsup, targ = math.sqrt(Bt2.max()), int(Bt2.argmax())
        mono = bool(np.all(np.diff(Bt2) >= -1e-12))
        B = max(Bsup, Blim)
        c = (1 + B) * max(1.0, B)
        # sharp constant: c*(w,u) = sup over a, delta of (|a| - a O)/Delta.  Scale: a = 1.  Search over delta.
        T = int(min(400, 30 / (1 - b2) + 30 / (1 - b1 + 1e-12)))
        w, u = adam_weights(b1, b2, T)
        Bt = math.sqrt((w * w / u).sum())

        def ratio(dl):
            g = 1.0 + dl
            M, N = w @ g, math.sqrt(u @ (g * g))
            O = M / N if N > 0 else 0.0
            Dl = math.sqrt(u @ (dl * dl))
            # Delta < 1e-6: 1 - O is dominated by rounding (a first search found a spurious ratio 4.5e3 at
            # Delta = 2e-20; in 60-digit arithmetic it is 0.02), so such histories are skipped
            return (1.0 - O) / Dl if Dl > 1e-6 else -np.inf, abs(O)

        best, maxO = -np.inf, 0.0
        cand = []
        for s in np.geomspace(1e-3, 1e3, 25):          # structured candidates: delta = -s * (w/u scaled), spikes
            for base in (w / u, -w / u, np.ones(T + 1), (w / u) - (w / u).mean() + 1e-3):
                cand.append(-s * base / np.abs(base).max())
        for _ in range(3000):
            sc = 10 ** rng.uniform(-2, 2)
            cand.append(sc * rng.standard_normal(T + 1) * (rng.random(T + 1) < rng.uniform(0.02, 1)))
        for dl in cand:
            rr, o = ratio(dl)
            maxO = max(maxO, o)
            if rr > best:
                best, bestdl = rr, dl
        # local improvement (coordinate-free random walk on the best)
        cur, curv = bestdl.copy(), best
        for it in range(4000):
            prop = cur + 0.05 * np.abs(cur).max() * rng.standard_normal(T + 1) * (rng.random(T + 1) < 0.1)
            rr, o = ratio(prop)
            maxO = max(maxO, o)
            if rr > curv:
                cur, curv = prop, rr
        best = max(best, curv)
        out[f"{b1},{b2}"] = {"B_limit": Blim, "B_sup_t": Bsup, "argmax_t": targ, "B_t_monotone": mono,
                             "c_note": c, "c_star_found": best, "max_absO_over_Bt": maxO / Bt, "T_lags": T}
        print(f"  ({b1},{b2}): B lim {Blim:.4f} sup_t {Bsup:.4f} (t={targ}, monotone {mono}); c note {c:.3f}, "
              f"sharp c* found {best:.3f} (must be <= c), max|O|/B_T {maxO / Bt:.4f}")
    return out


# ------------------------------------------------------------------------------------------------------------------
# table-fed Adam, vectorized over chains, least squares in error coordinates (E = W - W_*, R = stored residual errors)
# ------------------------------------------------------------------------------------------------------------------
def adam_table_chains(X, lam, E0, eta, idx, b1, b2, eps=0.0, bias=True, record=None):
    """E0: C x K x d. eta: T x C. idx: T x C sample indices. Returns final squared distances (C,) and recorded ones."""
    n, d = X.shape
    C, K, _ = E0.shape
    E = E0.copy()
    R = np.einsum("ckd,nd->cnk", E, X)                    # table at W0
    Xt = X.T.copy()
    m = np.zeros_like(E)
    v = np.zeros_like(E)
    ar = np.arange(C)
    rec = {}
    T = idx.shape[0]
    for t in range(T):
        i = idx[t]
        xi = X[i]                                         # C x d
        ri = np.einsum("ckd,cd->ck", E, xi)
        ebar = np.matmul(R.transpose(0, 2, 1), X) / n     # exact mean of the table errors, C x K x d
        omega = ebar + lam * E + (ri - R[ar, i])[:, :, None] * xi[:, None, :]
        m = b1 * m + (1 - b1) * omega
        v = b2 * v + (1 - b2) * omega * omega
        if bias:
            mh, vh = m / (1 - b1 ** (t + 1)), v / (1 - b2 ** (t + 1))
        else:
            mh, vh = m, v
        den = np.sqrt(vh) + eps
        step = np.divide(mh, den, out=np.zeros_like(mh), where=den > 0)
        R[ar, i] = ri
        E -= eta[t][:, None, None] * step
        if record is not None and t in record:
            rec[t] = (E * E).sum(axis=(1, 2))
    return (E * E).sum(axis=(1, 2)), rec


def part_B(rng):
    X, Y, lam, Ws = ls_data(40)
    n, d = X.shape
    K = Ws.shape[0]
    C = 48
    T = 60000
    late = set(range(T // 2, T, 500))
    E0 = rng.standard_normal((C, K, d))                   # W0 = W_* + N(0,1), one start per chain (CRN)
    idx = rng.integers(0, n, (T, C))                      # CRN across eta and (b1, b2)
    out = {}
    print(f"B. floors at constant eta, eps=0, {C} chains, {T} iterations; D/eta^2 over the second half (60 samples per chain)")
    for b1, b2 in ((0.9, 0.9), (0.9, 0.99), (0.0, 0.0)):
        for e in (1e-2, 1e-3):
            t0 = time.time()
            _, rec = adam_table_chains(X, lam, E0, np.full((T, C), e), idx, b1, b2, record=late)
            vals = np.array([rec[t] for t in sorted(rec)]) / e ** 2          # 60 x C
            chain_means = vals.mean(axis=0)
            chain_meds = np.median(vals, axis=0)
            pooled_med = float(np.median(vals))
            boots = [float(np.median(vals[:, rng.integers(0, C, C)])) for _ in range(400)]
            lo, hi = np.quantile(boots, [0.025, 0.975])
            out[f"{b1},{b2},eta={e:g}"] = {"mean": float(chain_means.mean()),
                                           "mean_se": float(chain_means.std(ddof=1) / math.sqrt(C)),
                                           "pooled_median": pooled_med, "median_ci95": [float(lo), float(hi)],
                                           "q10_q90": [float(np.quantile(vals, 0.1)), float(np.quantile(vals, 0.9))],
                                           "one_run_median_chain0": float(chain_meds[0]),
                                           "single_run_medians_q05_q95": [float(np.quantile(chain_meds, 0.05)),
                                                                          float(np.quantile(chain_meds, 0.95))]}
            o = out[f"{b1},{b2},eta={e:g}"]
            print(f"  ({b1},{b2}) eta={e:g}: mean {o['mean']:.1f} +- {1.96 * o['mean_se']:.1f}; pooled median "
                  f"{pooled_med:.1f} [95% {lo:.1f}, {hi:.1f}]; 10-90% [{o['q10_q90'][0]:.1f}, {o['q10_q90'][1]:.1f}]; "
                  f"single-run medians 5-95% [{o['single_run_medians_q05_q95'][0]:.1f}, "
                  f"{o['single_run_medians_q05_q95'][1]:.1f}]  ({time.time() - t0:.0f} s)", flush=True)
    for b1, b2 in ((0.9, 0.9), (0.9, 0.99), (0.0, 0.0)):
        a, b = out[f"{b1},{b2},eta=0.01"], out[f"{b1},{b2},eta=0.001"]
        print(f"  ratio of pooled medians eta=1e-2 / 1e-3, ({b1},{b2}): {a['pooled_median'] / b['pooled_median']:.3f}")
    return out


def part_C(rng, quick=False):
    out = {}
    lr0 = 0.05
    C = 24
    print(f"C. geometric cooldowns eta_t = 0.05 q^(t/n), 150 passes, {C} chains per q (CRN across q); on schedule if "
          "D_T/eta_T^2 < 1e3 (in parentheses: number with D_T/eta_T^2 < 1e6, i.e. not fallen off)")

    def scan(n, b1, b2, qs, order="iid", passes=150, seed=0):
        X, Y, lam, Ws = ls_data(n)
        d = X.shape[1]
        K = Ws.shape[0]
        T = passes * n
        g = np.random.default_rng(seed)
        E0 = lr0 * g.standard_normal((C, K, d))
        if order == "iid":
            idx1 = g.integers(0, n, (T, C))
        else:
            idx1 = np.concatenate([np.stack([g.permutation(n) for _ in range(C)], axis=1) for _ in range(passes)])
        nq = len(qs)
        E0a = np.tile(E0, (nq, 1, 1))
        idx = np.tile(idx1, (1, nq))
        qv = np.repeat(np.array(qs), C)
        eta = lr0 * qv[None, :] ** (np.arange(T)[:, None] / n)
        Dend, _ = adam_table_chains(X, lam, E0a, eta, idx, b1, b2)
        ratio = Dend / (lr0 * qv ** passes) ** 2
        res = {}
        for j, q in enumerate(qs):
            rr = ratio[j * C:(j + 1) * C]
            res[f"{q:g}"] = {"frac_on": float(np.mean(rr < 1e3)), "n_on": int(np.sum(rr < 1e3)),
                             "n_below_1e6": int(np.sum(rr < 1e6)),
                             "median_ratio": float(np.median(rr)), "max_ratio": float(rr.max())}
        return res

    cases = [(40, 0.9, 0.99, [0.74, 0.78, 0.80, 0.81, 0.82, 0.83, 0.84, 0.86, 0.90], "iid"),
             (40, 0.9, 0.995, [0.86, 0.88, 0.89, 0.90, 0.91, 0.92, 0.94], "iid"),
             (20, 0.9, 0.99, [0.86, 0.88, 0.89, 0.90, 0.91, 0.92, 0.94], "iid"),
             (40, 0.9, 0.99, [0.78, 0.80, 0.81, 0.82, 0.83, 0.84, 0.86], "perm"),
             (40, 0.9, 0.9, [0.54, 0.58, 0.62, 0.66, 0.70, 0.74], "iid"),
             (40, 0.9, 0.9, [0.54, 0.58, 0.62, 0.66, 0.70, 0.74], "perm"),
             (40, 0.0, 0.0, [0.54, 0.58, 0.62, 0.66, 0.70, 0.74, 0.78], "iid"),
             (40, 0.0, 0.0, [0.54, 0.58, 0.62, 0.66, 0.70, 0.74, 0.78], "perm")]
    if quick == "long":          # part L: the same near the threshold q* = b2^(n/2), with 4 times the horizon
        cases = [(40, 0.9, 0.99, [0.79, 0.80, 0.81, 0.82, 0.83], "iid", 600),
                 (20, 0.9, 0.99, [0.88, 0.89, 0.90, 0.91, 0.92], "iid", 600),
                 (40, 0.9, 0.995, [0.87, 0.88, 0.89, 0.90, 0.91, 0.92], "iid", 600),
                 (40, 0.9, 0.9, [0.66, 0.70, 0.74], "iid", 600),
                 (40, 0.9, 0.9, [0.66, 0.70, 0.74], "perm", 600)]
    else:
        cases = [c + (150,) for c in cases]
    for n, b1, b2, qs, order, passes in cases:
        t0 = time.time()
        res = scan(n, b1, b2, qs, order, passes)
        qstar = b2 ** (n / 2) if b2 > 0 else float("nan")
        key = f"n={n},b1={b1},b2={b2},{order},passes={passes}"
        out[key] = {"q_star_b2^(n/2)": qstar, "by_q": res}
        print(f"  {key} (q* = b2^(n/2) = {qstar:.3f}): " +
              ", ".join(f"q={q}: {res[q]['n_on']}/{C} ({res[q]['n_below_1e6']})" for q in res) + f"  ({time.time() - t0:.0f} s)", flush=True)
    return out


# ------------------------------------------------------------------------------------------------------------------
# D. condition numbers of SAGA in a fixed metric (least squares: exact, global = local)
# ------------------------------------------------------------------------------------------------------------------
def kappa_entry_ls(X, lam, P):
    """P: K x d entrywise metric. R_P^2 = max_ik sum_j x_ij^2 / P_kj + lam max 1/P; mu_P = min_k lambda_min(
    diag(P_k)^(-1/2) A diag(P_k)^(-1/2)), A = X^T X/n + lam I."""
    n, d = X.shape
    A = X.T @ X / n + lam * np.eye(d)
    q = (X ** 2) @ (1.0 / P).T
    R2 = q.max() + lam * (1.0 / P).max()
    mu = min(np.linalg.eigvalsh(A / np.sqrt(np.outer(Pk, Pk)))[0] for Pk in P)
    return R2 / mu


def kappa_cov_ls(X, lam, f):
    n, d = X.shape
    A = X.T @ X / n + lam * np.eye(d)
    h, V = np.linalg.eigh(A)
    g = np.maximum(h, f * h.max())
    M = (V / g) @ V.T                                     # inverse metric (right)
    q = np.einsum("id,de,ie->i", X, M, X)
    R2 = q.max() + lam * np.linalg.eigvalsh(M)[-1]
    w, U = np.linalg.eigh(M)
    Mh = (U * np.sqrt(w)) @ U.T
    mu = np.linalg.eigvalsh(Mh @ A @ Mh)[0]
    return R2 / mu


def part_D(rng):
    import common as Cm
    FLOORS = (0.0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
    DAMPS = (0.0, 0.001, 0.01, 0.1, 1.0, 10.0)
    specs = {"ls-mem": Cm.spec("ls", 1000, 50, 10, 1e3, 1.0), "ls-cond": Cm.spec("ls", 200, 40, 8, 1e4, 2.0),
             "ls-orth": Cm.spec("ls", 500, 20, 20, 1e5, 2.0, noise=0.1, planted="orthogonal"),
             "ls-cond-axis": Cm.spec("ls", 200, 40, 8, 1e4, 2.0, rotate=False)}
    from lab import problems
    out = {}
    print("D. R_P^2/mu_P, least squares (my code); best over the note's floors/dampings; optimized diagonal")
    for name, s in specs.items():
        kw = {k: v for k, v in s.items() if k != "loss"}
        p = problems.make_matrix_ls(**kw)
        X, Y, lam = np.asarray(p.X, float), np.asarray(p.Y, float), float(p.lam)
        n, d = X.shape
        K = Y.shape[1]
        A = X.T @ X / n + lam * np.eye(d)
        Ws = np.linalg.solve(A, (Y.T @ X / n).T).T
        Rs = Ws @ X.T - Y.T                                # K x n residuals at W_*
        V = (Rs ** 2) @ (X ** 2) / n                       # K x d Fisher diagonal
        h = np.repeat((np.diag(A))[None, :], K, axis=0)    # Hessian diagonal (with lam)
        res = {"identity": kappa_entry_ls(X, lam, np.ones((K, d))),
               "covariance": min(kappa_cov_ls(X, lam, f) for f in FLOORS)}
        for nm, base in (("F^1/2", np.sqrt(V)), ("F^1", V), ("H^1/2", np.sqrt(h)), ("H^1", h)):
            vals = [kappa_entry_ls(X, lam, np.maximum(base, f * base.max())) for f in FLOORS]
            vals += [kappa_entry_ls(X, lam, base + dl * base.max()) for dl in DAMPS]
            res[nm] = min(vals)
        # direct optimization of a column metric p_j (the same for every output: A is shared by the K outputs)
        from scipy.optimize import minimize

        X2 = X ** 2

        def f(lp):                                         # same metric p_j for every output (A is shared)
            ip = np.exp(-lp)
            R2 = (X2 @ ip).max() + lam * ip.max()
            mu = np.linalg.eigvalsh(A * np.sqrt(np.outer(ip, ip)))[0]
            return math.log(R2 / mu)
        best = np.inf
        for start in (np.zeros(d), np.log(np.diag(A))):
            r1 = minimize(f, start, method="Powell", options={"maxfev": 15000, "xtol": 1e-3, "ftol": 1e-6})
            best = min(best, math.exp(r1.fun))
        assert abs(math.exp(f(np.zeros(d))) - res["identity"]) < 1e-6 * res["identity"]
        res["optimized_diag"] = best
        out[name] = res
        print(f"  {name}: " + ", ".join(f"{k} {v:.0f}" for k, v in res.items()) +
              f"  (identity/optimized = {res['identity'] / best:.2f})", flush=True)
    return out


# ------------------------------------------------------------------------------------------------------------------
# E. SAGA at tuned steps on ls-cond (axis)
# ------------------------------------------------------------------------------------------------------------------
def saga_metric_chains(X, Y, lam, Ws, P_fn, gam_mult, passes, seeds, refresh=False):
    """Vectorized SAGA (batch one, iid indices) in an entrywise metric; chains = (seed, step multiplier).
    P_fn(R) -> K x d metric from the stored residuals R (n x K) of one chain. Step gam_mult / (4 R_P^2)."""
    n, d = X.shape
    K = Y.shape[1]
    combos = [(s, gm) for s in seeds for gm in gam_mult]
    C = len(combos)
    W = np.zeros((C, K, d))
    R = np.repeat((-Y)[None, :, :], C, axis=0)           # residuals at W0 = 0: W x - y
    X2 = X ** 2

    def gam_of(P):
        q = X2 @ (1.0 / P).T
        return 1.0 / (4.0 * (q.max() + lam * (1.0 / P).max()))
    P = np.stack([P_fn(R[c]) for c in range(C)])
    gam = np.array([gm * gam_of(P[c]) for c, (s, gm) in enumerate(combos)])
    rngs = [np.random.default_rng(s) for s, _ in combos]
    ar = np.arange(C)
    D0 = float((Ws ** 2).sum())
    hist = []
    for p_ in range(passes):
        if refresh and p_ > 0:
            P = np.stack([P_fn(R[c]) for c in range(C)])
            gam = np.array([gm * gam_of(P[c]) for c, (s, gm) in enumerate(combos)])
        gbar = np.matmul(R.transpose(0, 2, 1), X) / n
        I = np.stack([g.integers(0, n, n) for g in rngs], axis=1)
        for t in range(n):
            i = I[t]
            xi = X[i]
            ri = np.einsum("ckd,cd->ck", W, xi) - Y[i]
            dz = (ri - R[ar, i])[:, :, None] * xi[:, None, :]
            omega = gbar + lam * W + dz
            gbar += dz / n
            R[ar, i] = ri
            W -= gam[:, None, None] * omega / P
        if (p_ + 1) % 10 == 0:
            hist.append(((W - Ws) ** 2).sum(axis=(1, 2)) / D0)
    D = np.array(hist)                                    # (passes/10) x C
    return combos, D


def part_E(rng):
    import common as Cm
    from lab import problems
    out = {}
    print("E. SAGA on ls-cond (axis) and ls-cond: relative squared distance after 100 passes, seeds 5, 6, 7")
    for name, rot in (("ls-cond-axis", False), ("ls-cond", True)):
        s = Cm.spec("ls", 200, 40, 8, 1e4, 2.0, rotate=rot)
        kw = {k: v for k, v in s.items() if k != "loss"}
        p = problems.make_matrix_ls(**kw)
        X, Y, lam = np.asarray(p.X, float), np.asarray(p.Y, float), float(p.lam)
        n, d = X.shape
        A = X.T @ X / n + lam * np.eye(d)
        Ws = np.linalg.solve(A, (Y.T @ X / n).T).T
        mults = [1, 2, 4, 8, 16, 32, 64]
        t0 = time.time()
        K = Y.shape[1]
        combos, D = saga_metric_chains(X, Y, lam, Ws, lambda R: np.ones((K, d)), mults, 100, [5, 6, 7])
        res = {}
        for gm in mults:
            vals = [D[-1, c] for c, (s_, g_) in enumerate(combos) if g_ == gm]
            res[f"identity x{gm}"] = [float(x) for x in vals]
        X2 = X ** 2

        def fisher1(R, delta=1e-3):
            V = (R ** 2).T @ X2 / n
            return V + delta * V.max()
        combos2, D2 = saga_metric_chains(X, Y, lam, Ws, fisher1, [1, 2, 4, 8], 100, [5, 6, 7], refresh=True)
        for gm in [1, 2, 4, 8]:
            vals = [D2[-1, c] for c, (s_, g_) in enumerate(combos2) if g_ == gm]
            res[f"table F^1 refreshed x{gm}"] = [float(x) for x in vals]
            vals80 = [D2[7, c] for c, (s_, g_) in enumerate(combos2) if g_ == gm]
            res[f"table F^1 refreshed x{gm} at 80 passes"] = [float(x) for x in vals80]
        out[name] = res
        for k, v in res.items():
            print(f"  {name} {k}: " + ", ".join(f"{x:.2e}" for x in v), flush=True)
        print(f"  ({time.time() - t0:.0f} s)", flush=True)
    return out


def part_F(rng):
    """Certified constants: L_max^inf / L_max^op on four instances; floor constant C of Theorem adam (b) on the small
    least-squares instance (n = 40, A = n), with the exact L_inf (d = 6: all sign patterns) and with the upper bound."""
    import common as Cm
    from lab import problems
    out = {}
    print("F. certified constants")
    for name, s in {"ls-mem": Cm.spec("ls", 1000, 50, 10, 1e3, 1.0), "ls-cond": Cm.spec("ls", 200, 40, 8, 1e4, 2.0),
                    "soft-mem": Cm.spec("softmax", 1000, 50, 10, 1e3, 1.0),
                    "soft-sq": Cm.spec("softmax", 500, 20, 20, 1e4, 2.0)}.items():
        kw = {k: v for k, v in s.items() if k != "loss"}
        mk = problems.make_softmax if s["loss"] == "softmax" else problems.make_matrix_ls
        p = mk(**kw)
        X = np.asarray(p.X, float)
        K = s["K"]
        cinf, cl = (1.0, 0.5) if s["loss"] == "softmax" else (float(K), 1.0)
        r = cinf * (np.abs(X).sum(1) ** 2).max() / (cl * (X ** 2).sum(1).max())
        out[name] = {"Lmax_inf_over_Lmax_op": float(r)}
        print(f"  {name}: L_max^inf / L_max^op = {r:.1f}")
    X, Y, lam, Ws = ls_data(40)
    n, d = X.shape
    K = 3
    A = X.T @ X / n + lam * np.eye(d)
    l1 = np.abs(X).sum(1) ** 2
    Lmax, Lbar = K * l1.max(), K * l1.mean()
    mu = 1.0 / np.diag(np.linalg.inv(A)).max()
    import itertools
    Linf_exact = K * max(np.array(sg) @ A @ np.array(sg) for sg in itertools.product((-1.0, 1.0), repeat=d))
    Linf_bound = K * min(d * np.linalg.eigvalsh(A)[-1], np.abs(A).sum())
    for b1, b2 in ((0.9, 0.9), (0.9, 0.99)):
        r_ = b1 * b1 / b2
        B = math.sqrt((1 - b1) ** 2 / ((1 - b2) * (1 - r_)))
        c = (1 + B) * max(1.0, B)
        k = np.arange(int(80 / (1 - b2)))
        ub = (1 - b2) * b2 ** k / (1 - b2 ** (k + 1))
        for tag, Linf in (("exact", Linf_exact), ("bound", Linf_bound)):
            G1 = B * (np.sqrt(ub) * ((Lmax + Lbar) * n + Linf * k)).sum()
            Leff = B * B * Linf + 2 * c * G1
            C = max(Leff / mu / 8, 0.5) * Leff
            out[f"floor_C_{b1},{b2}_{tag}"] = float(C)
            print(f"  small instance, ({b1},{b2}), L_inf {tag} = {Linf:.3f}: B = {B:.3f}, c = {c:.3f}, "
                  f"Gamma(1) = {G1:.3g}, floor constant C = {C:.3g}")
    return out


def part_G(rng):
    """eps > 0 at eta = 1e-3, (0.9, 0.99), small least-squares instance: D/eta^2 over the second half and at the end."""
    X, Y, lam, Ws = ls_data(40)
    n, d = X.shape
    C, T = 16, 60000
    E0 = rng.standard_normal((C, 3, d))
    idx = rng.integers(0, n, (T, C))
    late = set(range(T // 2, T, 500))
    out = {}
    print(f"G. eps > 0, eta = 1e-3, (0.9, 0.99), {C} chains (CRN), {T} iterations")
    for eps in (1e-8, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2):
        Dend, rec = adam_table_chains(X, lam, E0, np.full((T, C), 1e-3), idx, 0.9, 0.99, eps=eps, record=late)
        vals = np.array([rec[t] for t in sorted(rec)]) / 1e-6
        out[f"{eps:g}"] = {"pooled_median_late": float(np.median(vals)), "median_end": float(np.median(Dend) / 1e-6),
                           "max_end": float(Dend.max() / 1e-6)}
        print(f"  eps={eps:g} (eta/eps={1e-3 / eps:g}): pooled median D/eta^2 late {np.median(vals):.3g}, "
              f"end median {np.median(Dend) / 1e-6:.3g}, end max {Dend.max() / 1e-6:.3g}", flush=True)
    return out


def part_H(rng):
    """Proposition scale with my implementation: runs from E0 and from s E0 with learning rates s eta_t, s = 1e-3 and
    1e3, (0.9, 0.99), 4000 iterations, bias corrections on (they multiply m and v by factors that depend on t only)."""
    X, Y, lam, Ws = ls_data(40)
    n, d = X.shape
    C, T = 8, 4000
    E0 = rng.standard_normal((C, 3, d))
    idx = rng.integers(0, n, (T, C))
    eta = 0.05 * 0.995 ** np.arange(T)
    out = {}
    print("H. scale covariance (Proposition scale), relative difference of E_T / s and E_T")
    for eps in (0.0, 1e-8):
        for s in (1e-3, 1e3):
            a, _ = adam_table_chains(X, lam, E0, np.repeat(eta[:, None], C, 1), idx, 0.9, 0.99, eps=eps)
            b, _ = adam_table_chains(X, lam, s * E0, s * np.repeat(eta[:, None], C, 1), idx, 0.9, 0.99, eps=eps)
            rel = float(np.max(np.abs(b / s ** 2 - a) / a))
            out[f"eps={eps:g},s={s:g}"] = rel
            print(f"  eps={eps:g}, s={s:g}: max relative difference of the squared distances {rel:.2e}")
    return out


def part_I(rng):
    """Extreme pairs at a constant learning rate, eps = 0 (outside the hypothesis b1^2 < b2 of Theorem adam, and b2
    near 0 or 1): floor D/eta^2 over the second half, eta = 1e-2 and 1e-3 with common random numbers."""
    X, Y, lam, Ws = ls_data(40)
    n, d = X.shape
    C, T = 16, 40000
    E0 = rng.standard_normal((C, 3, d))
    idx = rng.integers(0, n, (T, C))
    late = set(range(T // 2, T, 400))
    out = {}
    print(f"I. extreme (b1, b2) at constant eta, eps = 0, {C} chains, {T} iterations")
    for b1, b2 in ((0.99, 0.9), (0.95, 0.9), (0.999, 0.99), (0.0, 0.01), (0.9, 0.999)):
        row = {}
        for e in (1e-2, 1e-3):
            _, rec = adam_table_chains(X, lam, E0, np.full((T, C), e), idx, b1, b2, record=late)
            vals = np.array([rec[t] for t in sorted(rec)]) / e ** 2
            row[f"{e:g}"] = {"pooled_median": float(np.median(vals)), "chain_mean_max": float(vals.mean(0).max())}
        out[f"{b1},{b2}"] = row
        print(f"  ({b1},{b2}) b1^2<b2: {b1 * b1 < b2}: pooled median D/eta^2 = {row['0.01']['pooled_median']:.1f} "
              f"(eta=1e-2), {row['0.001']['pooled_median']:.1f} (eta=1e-3); largest chain mean "
              f"{row['0.01']['chain_mean_max']:.1f}, {row['0.001']['chain_mean_max']:.1f}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="A,B,C,D,E")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    parts = a.parts.split(",")
    rng = np.random.default_rng(20261222)
    res = {}
    if os.path.exists(OUT):
        with open(OUT) as fh:
            res = json.load(fh)
    t0 = time.time()
    for P in parts:
        g = np.random.default_rng(20261222 + ord(P))
        if P == "C":
            res[P] = part_C(g, False)
        elif P == "L":
            res[P] = part_C(g, "long")
        else:
            res[P] = {"A": part_A, "B": part_B, "D": part_D, "E": part_E, "F": part_F, "G": part_G, "H": part_H, "I": part_I}[P](g)
    res["seconds_last_run"] = time.time() - t0
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"wrote {os.path.relpath(OUT, ROOT)} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
