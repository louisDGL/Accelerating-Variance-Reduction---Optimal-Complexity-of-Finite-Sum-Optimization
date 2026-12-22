#!/usr/bin/env python3
"""T6: bias law of whitened matrix steps with memory (Shampoo-type two-sided, one-sided), numbers of the note
paper/adam/notes/t6_matrix_family.tex.

Rules, for stochastic gradients g_t = G + xi_t in R^{m x n} (m <= n here):
  M = EMA_{beta1}(g),  L = EMA_{beta2}(g g^T),  R = EMA_{beta2}(g^T g)
  (S) D = L^{-1/4} M R^{-1/4}          (O) D = L^{-1/2} M          (beta1 = beta2 = 0: D = polar(g) for both)

Computations.
  gauss : the Gaussian constants j, t_A, t_B of formula (jt) of the note (Theorem "two-moment structure"), by a
          stationary chain of standard Gaussian matrices:  j N = sum_k w_k E<P(L,R)[X_k], X_k>,
          t_A = sum_k w_k E<P(L,R)[X_k], X_k>(|X_k|^2 - N - 2),
          t_B = sum_k w_k E<P(L,R)[X_k], X_k X_k^T X_k - (m+n+1) X_k>,  P(L,R)[H] = L^{-1/4} H R^{-1/4} or L^{-1/2} H,
          then a_1 = -alpha/(6 j), a_2 = -beta/(6 j) with (alpha, beta) the solution of the counting system.
  sim   : Monte Carlo of the stationary mean field for the per-sample law z = (e - 1) Q + (N - <N,Q> Q), e ~ Exp(1),
          N standard Gaussian, |Q|_F = 1 (covariance I, E[z |z|^2] = 2 Q, E[z z^T z] = 2 Q Q^T Q), batch size b,
          common random numbers across G, zero by a secant iteration with a scalar Jacobian, fit of (a_1, a_2).
          --nocv2 switches off the second control variate (first-order delta-method term, used for beta2 >= 0.9).
  lag   : same as sim with L, R built from the older gradients only (lagged preconditioner; momentum before the
          whitening), batch size 8.
  b1    : (contradiction phase) batch size one, z = delta x^T with two-point entries (1.5 w.p. 4/13, -2/3 w.p. 9/13),
          isotropic (2x3) or anisotropic columns (2x4, scales 1, .2, .2, .2); rules S, OL = L^{-1/2} M, OR = M R^{-1/2};
          zero of the simulated field against the leading law in 1 - beta2 for a general covariance (exact enumeration).
  report: (default) prints every number of the note from adam/results/t6_matrix.json and from closed forms
          (--latex also prints the rows of the three tables of the note).

Usage (from the repository root):
  python3 adam/checks/t6_matrix.py                         # report (light, about one minute: Monte Carlo of q_{m,n})
  python3 adam/checks/t6_matrix.py --job gauss --scale 1   # heavy, prints one JSON line per configuration (cluster)
  python3 adam/checks/t6_matrix.py --job sim --size 2x3 --scale 1
  python3 adam/checks/t6_matrix.py --merge FILE [FILE ...] [--tag SUFFIX]   # collect the JSON lines of job outputs

The stored records were produced by the commands listed in PROVENANCE below (each through the cluster helper
adam/tools/cluster.py; the number of worker processes is the number of cores of the job, and the random streams
depend on it, so a rerun reproduces the numbers statistically, not bit for bit, unless --workers is the same).
"""
import argparse, json, math, os, sys, time
import multiprocessing as mp
import numpy as np

BETAS = [(0.0, 0.0), (0.0, 0.5), (0.0, 0.9), (0.9, 0.9), (0.9, 0.99)]
SIZES = [(2, 2), (2, 3), (3, 5)]
BATCHES = [8, 32]
OUT = os.path.join("adam", "results", "t6_matrix.json")
T2_C = {(0.0, 0.0): 1 / 6, (0.0, 0.5): 0.109622, (0.0, 0.9): 0.0380745, (0.9, 0.9): 0.0220660,
        (0.9, 0.99): 0.00444979, (0.0, 0.99): 0.00483335}        # scalar constants of note T2 (table tab:C), for the 1 x 1 check


PROVENANCE = [
    "kind gauss      : --job gauss --scale 0.3   (16 cores; default seed 20261222; sizes 1x1, 2x2, 2x3, 3x5)",
    "kind gauss      : --job gauss --size 1x1 --scale 3 --rules S --betas 0:0,0:0.5,0:0.9,0.9:0.9,0.9:0.99,0:0.99 "
    "--seed 99100   (16 cores; replaces the 1x1 records of the first job)",
    "kind gauss      : --job gauss --size 2x2,2x3,3x5 --scale 0.5 --betas 0:0.99 --seed 99200   (16 cores)",
    "kind sim        : --job sim --size 2x2 --scale 1.04 --seed 777000 (16 cores); --size 2x3 --scale 0.8 (16 cores); "
    "--size 3x5 --scale 0.44 (24 cores), same seed",
    "kind sim_r1     : --job sim --size 2x2 --scale 0.26 (16 cores); --size 2x3 --scale 0.2 (16 cores); "
    "--size 3x5 --scale 0.11 (24 cores); default seed; merged with --tag _r1",
    "kind lag        : --job lag --size 2x3 --scale 0.4 --betas 0:0.9,0.9:0.9,0.9:0.99 --seed 99300   (16 cores)",
    "kind sim_nocv2_a: --job sim --size 2x2 --betas 0:0.9,0.9:0.99 --rules S --nocv2 --scale 1.2 --seed 5151 "
    "(16 cores); merged with --tag _a",
    "kind sim_nocv2  : --job sim --size 2x2 --betas 0.9:0.99 --rules S --nocv2 --scale 2.5 --seed 6161   (16 cores)",
    "kind b1         : --job b1 --workers 2 --seed 424200   (local, 2 processes; contradiction phase, editor; batch size "
    "one, rank-one two-point laws, per-configuration seeds)",
]

USE_CV2 = True                              # --nocv2 switches the second control variate off (check of its exact mean)


def exponents(rule):
    return (-0.25, -0.25) if rule == "S" else (-0.5, 0.0)


def cmix(b1, b2):
    return (1 - b1) * (1 - b2) / (1 - b1 * b2)


def Qmatrix(m, n):
    """Fixed generic m x n matrix (m <= n) of Frobenius norm one with distinct singular values."""
    rng = np.random.default_rng(1000 * m + n)
    U, _ = np.linalg.qr(rng.standard_normal((m, m)))
    V, _ = np.linalg.qr(rng.standard_normal((n, n)))
    q = np.array({1: [1.0], 2: [0.9, 0.436], 3: [0.8, 0.5, 0.33]}[m])
    q = q / np.linalg.norm(q)
    S = np.zeros((m, n)); S[np.arange(m), np.arange(m)] = q
    return U @ S @ V.T, U, V, q


def sym_pow(S, p):
    lam, V = np.linalg.eigh(S)
    return (V * (lam ** p)[:, None, :]) @ np.swapaxes(V, 1, 2)


def burn_in(b1, b2):
    bm = max(b1, b2)
    return 0 if bm == 0 else int(max(60, 14 / (1 - bm)))


# ----------------------------------------------------------------------------------------------------------------
# direct simulation of the stationary mean field (standardized units: gamma = sqrt(b) G / sigma, noise covariance I)
# ----------------------------------------------------------------------------------------------------------------
def sim_field(args):
    """Group means of D - control variates at the frozen gradient gamma (common random numbers: fixed seed)."""
    (m, n, rule, b1, b2, b, gamma, seed, C, T, stride, ngroups, lag) = args
    rng = np.random.default_rng(seed)
    Q = Qmatrix(m, n)[0]
    pL, pR = exponents(rule)
    kap = 2.0 / math.sqrt(b)
    Pbar = n ** pL * m ** pR
    use2 = USE_CV2 and b2 >= 0.9           # second control variate (exact mean) when L, R fluctuate little
    kL = pL * n ** (pL - 1) * m ** pR
    kR = pR * n ** pL * m ** (pR - 1)
    c = cmix(b1, b2)
    QQQ = Q @ Q.T @ Q
    Lbar = n * np.eye(m) + gamma @ gamma.T
    Rbar = m * np.eye(n) + gamma.T @ gamma
    mean2 = c * (kL * ((m + 1) * gamma + kap * QQQ) + kR * ((n + 1) * gamma + kap * QQQ))
    if lag:                                # L, R exclude the current gradient: coupling sum_{k>=1} w_k u_{k-1} = beta1 c
        mean2 = b1 * mean2
    M = np.broadcast_to(gamma, (C, m, n)).copy()
    L = np.broadcast_to(Lbar, (C, m, m)).copy()
    R = np.broadcast_to(Rbar, (C, n, n)).copy()
    needR = (pR != 0)
    acc = np.zeros((C, m, n)); cnt = 0
    burn = burn_in(b1, b2)
    sqb = math.sqrt(b)
    for t in range(burn + T):
        Z = rng.standard_normal((C, m, n))
        a = (rng.standard_gamma(b, C) - b) / sqb
        proj = np.einsum('cij,ij->c', Z, Q)
        g = gamma + Z + (a - proj)[:, None, None] * Q
        gT = np.swapaxes(g, 1, 2)
        M = b1 * M + (1 - b1) * g
        Lp, Rp = L, R                      # buffers before the current gradient
        if b2 > 0:
            L = b2 * L + (1 - b2) * (g @ gT)
            if needR:
                R = b2 * R + (1 - b2) * (gT @ g)
        if t < burn or (t - burn) % stride:
            continue
        Lu, Ru = (Lp, Rp) if lag else (L, R)
        if b2 == 0:                        # only with beta1 = 0: polar factor of the current gradient
            U_, _, Vt_ = np.linalg.svd(M, full_matrices=False)
            D = U_ @ Vt_
        else:
            D = sym_pow(Lu, pL) @ M
            if needR:
                D = D @ sym_pow(Ru, pR)
        D = D - Pbar * (M - gamma)
        if use2:
            cv = kL * ((Lu - Lbar) @ M)
            if needR:
                cv = cv + kR * (M @ (Ru - Rbar))
            D = D - (cv - mean2)
        acc += D; cnt += 1
    acc /= cnt
    return acc.reshape(ngroups, C // ngroups, m, n).mean(axis=1)


def fit_a(gam, m, n, b):
    """gamma* = (2 a1 Q + 2 a2 Q Q^T Q)/sqrt(b)  ->  (a1, a2, relative norm of what the two moments do not explain)."""
    Q, U, V, q = Qmatrix(m, n)
    Y = U.T @ gam @ V * math.sqrt(b) / 2
    d = np.diag(Y)[:m].copy()
    if m == 1:
        return float(d[0] / q[0]), float('nan'), 0.0
    A = np.stack([q, q ** 3], 1)
    coef = np.linalg.lstsq(A, d, rcond=None)[0]
    res = Y.copy(); res[np.arange(m), np.arange(m)] -= A @ coef
    return float(coef[0]), float(coef[1]), float(np.linalg.norm(res) / np.linalg.norm(Y))


def find_zero(pool, W, m, n, rule, b1, b2, b, C, T, stride, ngroups, seed0, iters=4, lag=False):
    pL, pR = exponents(rule)
    jhat = n ** pL * m ** pR
    gamma = np.zeros((m, n)); gprev = None; pprev = None; hist = []
    for it in range(iters):
        res = pool.map(sim_field, [(m, n, rule, b1, b2, b, gamma, seed0 + w, C, T, stride, ngroups, lag) for w in range(W)])
        grp = np.concatenate(res)
        phi = grp.mean(0)
        if it > 0:
            dg = gamma - gprev
            jhat = float(((phi - pprev) * dg).sum() / (dg * dg).sum())
        hist.append(dict(it=it, gamma_norm=float(np.linalg.norm(gamma)), field_norm=float(np.linalg.norm(phi)), jhat=jhat))
        gprev, pprev = gamma, phi
        gamma = gamma - phi / jhat
    zg = gprev[None] - grp / jhat          # zero re-estimated on each independent group (first order)
    fits = np.array([fit_a(z, m, n, b) for z in zg])
    a1, a2, off = fit_a(gamma, m, n, b)
    ng = len(zg)
    Q = Qmatrix(m, n)[0]
    return dict(kind=("lag" if lag else "sim") + ("" if USE_CV2 else "_nocv2"), m=m, n=n, rule=rule, beta1=b1, beta2=b2, b=b, a1=a1, a2=a2,
                a1_se=float(fits[:, 0].std(ddof=1) / math.sqrt(ng)), a2_se=float(fits[:, 1].std(ddof=1) / math.sqrt(ng)),
                offres=off, gamma_star=gamma.tolist(), gamma_se=(zg.std(0, ddof=1) / math.sqrt(ng)).tolist(),
                jhat=jhat, last_step_rel=float(np.linalg.norm(gamma - gprev) / max(np.linalg.norm(gamma), 1e-300)),
                groups=ng, chain_steps=int(W * C * T), evals=iters, hist=hist,
                proj_Q=float((gamma * Q).sum()), proj_Q_se=float(np.array([(z * Q).sum() for z in zg]).std(ddof=1) / math.sqrt(ng)))


# ----------------------------------------------------------------------------------------------------------------
# Gaussian constants by a stationary chain of standard Gaussian matrices
# ----------------------------------------------------------------------------------------------------------------
def gauss_chain(args):
    (m, n, rule, b1, b2, seed, C, T, stride, ngroups) = args
    rng = np.random.default_rng(seed)
    pL, pR = exponents(rule)
    N = m * n
    Pbar = n ** pL * m ** pR
    needR = (pR != 0)
    L = np.broadcast_to(n * np.eye(m), (C, m, m)).copy()
    R = np.broadcast_to(m * np.eye(n), (C, n, n)).copy()
    mem = b1 > 0
    if mem:
        SJ = np.zeros((C, m, n, m, n)); SA = np.zeros_like(SJ); SB = np.zeros_like(SJ)
    acc = np.zeros((C, 3)); cnt = 0
    burn = burn_in(b1, b2)
    for t in range(burn + T):
        X = rng.standard_normal((C, m, n))
        XT = np.swapaxes(X, 1, 2)
        XXt = X @ XT
        fro = np.einsum('cij,cij->c', X, X)
        YA = X * (fro - N - 2)[:, None, None]
        YB = XXt @ X - (m + n + 1) * X
        if b2 > 0:
            L = b2 * L + (1 - b2) * XXt
            if needR:
                R = b2 * R + (1 - b2) * (XT @ X)
        if mem:
            SJ = b1 * SJ + (1 - b1) * np.einsum('cab,cij->cabij', X, X)
            SA = b1 * SA + (1 - b1) * np.einsum('cab,cij->cabij', X, YA)
            SB = b1 * SB + (1 - b1) * np.einsum('cab,cij->cabij', X, YB)
        if t < burn or (t - burn) % stride:
            continue
        if b2 == 0:                        # beta1 = 0: polar factor
            U_, _, Vt_ = np.linalg.svd(X, full_matrices=False)
            PX = U_ @ Vt_
        elif not mem:
            PX = sym_pow(L, pL) @ X
            if needR:
                PX = PX @ sym_pow(R, pR)
        if not mem:
            vJ = np.einsum('cij,cij->c', PX, X) - Pbar * (fro - N)
            vA = np.einsum('cij,cij->c', PX, YA) - Pbar * np.einsum('cij,cij->c', X, YA)
            vB = np.einsum('cij,cij->c', PX, YB) - Pbar * np.einsum('cij,cij->c', X, YB)
        else:
            A = sym_pow(L, pL)
            if needR:
                B = sym_pow(R, pR)
                f = lambda S: np.einsum('cia,cbj,cabij->c', A, B, S, optimize=PATH[(m, n)])
            else:
                f = lambda S: np.einsum('cia,cabib->c', A, S)
            tr = lambda S: np.einsum('cabab->c', S)
            vJ = f(SJ) - Pbar * (tr(SJ) - N)
            vA = f(SA) - Pbar * tr(SA)
            vB = f(SB) - Pbar * tr(SB)
        acc[:, 0] += vJ; acc[:, 1] += vA; acc[:, 2] += vB; cnt += 1
    acc /= cnt
    return acc.reshape(ngroups, C // ngroups, 3).mean(axis=1)


PATH = {}


def _path(m, n):
    if (m, n) not in PATH:
        A = np.zeros((2, m, m)); B = np.zeros((2, n, n)); S = np.zeros((2, m, n, m, n))
        PATH[(m, n)] = np.einsum_path('cia,cbj,cabij->c', A, B, S, optimize='optimal')[0]


def consts_from(vJ, tA, tB, m, n):
    """(j, a1, a2) from the three Gaussian expectations; for m = 1 only a1 + a2 is defined (returned as a1, nan)."""
    N = m * n
    j = vJ / N
    if m == 1 or n == 1:
        alpha = 3 * tA / (N * (N + 2))
        return j, -alpha / (6 * j), float('nan')
    s = m + n + 1
    Amat = (N / 3) * np.array([[N + 2, s], [s, 0.5 * (N + s + 2)]])
    alpha, beta = np.linalg.solve(Amat, np.array([tA, tB]))
    return j, -alpha / (6 * j), -beta / (6 * j)


def gauss_config(pool, W, m, n, rule, b1, b2, C, T, stride, ngroups, seed0):
    res = pool.map(gauss_chain, [(m, n, rule, b1, b2, seed0 + w, C, T, stride, ngroups) for w in range(W)])
    grp = np.concatenate(res)
    mean = grp.mean(0)
    j, a1, a2 = consts_from(mean[0], mean[1], mean[2], m, n)
    per = np.array([consts_from(g[0], g[1], g[2], m, n) for g in grp])
    ng = len(grp)
    se = per.std(0, ddof=1) / math.sqrt(ng)
    return dict(kind="gauss", m=m, n=n, rule=rule, beta1=b1, beta2=b2, j=float(j), a1=float(a1), a2=float(a2),
                j_se=float(se[0]), a1_se=float(se[1]), a2_se=float(se[2]), tA=float(mean[1]), tB=float(mean[2]),
                vJ=float(mean[0]), groups=ng, chain_steps=int(W * C * T))


# ----------------------------------------------------------------------------------------------------------------
# contradiction phase (editor): batch size one, discrete rank-one laws, general covariance; job "b1"
# ----------------------------------------------------------------------------------------------------------------
TWO_PT = (np.array([1.5, -2.0 / 3.0]), np.array([4.0 / 13.0, 9.0 / 13.0]))   # mean 0, variance 1, third moment 5/6
B1_RULES = {"S": (0.25, 0.25), "OL": (0.5, 0.0), "OR": (0.0, 0.5)}            # L^-p M R^-q; OL whitens on the left
B1_CASES = [("iso", 2, 3, "S"), ("iso", 2, 3, "OL"), ("iso", 2, 3, "OR"),
            ("aniso", 2, 4, "OL"), ("aniso", 2, 4, "OR"), ("aniso", 2, 4, "S")]


def b1_scales(law, n):
    """Column scales of z = delta x^T, x_j = s_j eps_j: all one ("iso": covariance I) or (1, 0.2, ..., 0.2) ("aniso")."""
    return np.ones(n) if law == "iso" else np.array([1.0] + [0.2] * (n - 1))


def mpow(S, e):
    lam, V = np.linalg.eigh(S)
    return (V * lam ** e) @ V.T


def dpow(S, p, H):
    """Frechet derivative of S -> S^(-p) at S in the direction(s) H (divided differences in the eigenbasis of S)."""
    lam, V = np.linalg.eigh(S)
    f = lam ** (-p)
    dl = lam[:, None] - lam[None, :]
    same = np.abs(dl) < 1e-12 * lam.max()
    K = np.where(same, -p * lam[:, None] ** (-p - 1) + 0 * dl, (f[:, None] - f[None, :]) / np.where(same, 1.0, dl))
    return V @ (K * (V.T @ H @ V)) @ V.T


def b1_predict(law, m, n, p, q, b1, b2):
    """Leading law in 1 - beta2 at batch size one, general covariance (formula after (fixedb) of the note), by exact
    enumeration of the 2^(m+n) atoms of z = delta x^T (entries of delta and eps i.i.d. two-point):
    G* = -c Lb^p (E[d(L^-p)[z z^T] z] Rb^-q + Lb^-p E[z d(R^-q)[z^T z]]) Rb^q,  Lb = E[z z^T], Rb = E[z^T z]."""
    import itertools
    vals, pr = TWO_PT
    s = b1_scales(law, n)
    Z = []; P = []
    for idx in itertools.product(range(2), repeat=m + n):
        ii = list(idx)
        Z.append(np.outer(vals[ii[:m]], s * vals[ii[m:]])); P.append(np.prod(pr[ii]))
    Z = np.array(Z); P = np.array(P); ZT = np.swapaxes(Z, 1, 2)
    E = lambda X: np.einsum('a,aij->ij', P, X)
    Lb = E(Z @ ZT); Rb = E(ZT @ Z)
    t = np.zeros((m, n))
    if p:
        t = t + E(dpow(Lb, p, Z @ ZT) @ Z) @ mpow(Rb, -q)
    if q:
        t = t + mpow(Lb, -p) @ E(Z @ dpow(Rb, q, ZT @ Z))
    pred = -cmix(b1, b2) * mpow(Lb, p) @ t @ mpow(Rb, q)
    return pred, Lb, Rb, E(Z * (Z ** 2).sum((1, 2))[:, None, None]), E(Z @ ZT @ Z)


def b1_field(args):
    """Group means of D - Lb^-p (M - G) Rb^-q (control variate of mean exactly zero) at the frozen gradient G."""
    (law, m, n, p, q, b1, b2, G, seed, C, T, ngroups, Lb, Rb) = args
    rng = np.random.default_rng(seed)
    vals, pr = TWO_PT
    s = b1_scales(law, n)
    PL = mpow(Lb, -p); PR = mpow(Rb, -q)
    M = np.broadcast_to(G, (C, m, n)).copy()
    L = np.broadcast_to(Lb + G @ G.T, (C, m, m)).copy()
    R = np.broadcast_to(Rb + G.T @ G, (C, n, n)).copy()
    burn = int(8 / (1 - b2))
    acc = np.zeros((C, m, n))
    for t in range(burn + T):
        d = vals[(rng.random((C, m)) > pr[0]).astype(int)]
        x = s * vals[(rng.random((C, n)) > pr[0]).astype(int)]
        g = G + d[:, :, None] * x[:, None, :]
        gT = np.swapaxes(g, 1, 2)
        M = b1 * M + (1 - b1) * g
        if p:
            L = b2 * L + (1 - b2) * (g @ gT)
        if q:
            R = b2 * R + (1 - b2) * (gT @ g)
        if t < burn:
            continue
        D = M
        if p:
            D = sym_pow(L, -p) @ D
        if q:
            D = D @ sym_pow(R, -q)
        acc += D - PL @ (M - G) @ PR
    acc /= T
    return acc.reshape(ngroups, C // ngroups, m, n).mean(axis=1)


def b1_zero(pool, W, law, m, n, name, b1, b2, C, T, seed0, iters=3):
    """Zero of the simulated mean field at batch size one; Newton steps with the leading Jacobian G -> Lb^-p G Rb^-q."""
    p, q = B1_RULES[name]
    pred, Lb, Rb, A, B = b1_predict(law, m, n, p, q, b1, b2)
    PLi = mpow(Lb, p); PRi = mpow(Rb, q)
    G = np.zeros((m, n))
    for it in range(iters):
        res = pool.map(b1_field, [(law, m, n, p, q, b1, b2, G, seed0 + w, C, T, 8, Lb, Rb) for w in range(W)])
        grp = np.concatenate(res)
        Gprev = G
        G = G - PLi @ grp.mean(0) @ PRi
    zg = Gprev[None] - PLi @ grp @ PRi     # zero re-estimated on each independent group
    ng = len(zg)
    ratio = lambda z: float((z * pred).sum() / (pred * pred).sum())
    rg = np.array([ratio(z) for z in zg]); nz = np.array([np.linalg.norm(z) for z in zg])
    r = ratio(G)
    return dict(kind="b1", m=m, n=n, rule=law + ":" + name, beta1=b1, beta2=b2, b=1, law=law, p=p, q=q,
                pred_norm=float(np.linalg.norm(pred)), zero_norm=float(np.linalg.norm(G)),
                zero_norm_se=float(nz.std(ddof=1) / math.sqrt(ng)), ratio=r, ratio_se=float(rg.std(ddof=1) / math.sqrt(ng)),
                orth=float(np.linalg.norm(G - r * pred) / np.linalg.norm(pred)),
                last_step_rel=float(np.linalg.norm(G - Gprev) / np.linalg.norm(G)), groups=ng, chain_steps=int(W * C * T),
                evals=iters, seed=seed0, zero=G.tolist(), pred=pred.tolist(), normA=float(np.linalg.norm(A)),
                normB=float(np.linalg.norm(B)), Lbar=Lb.tolist(), Rbar=Rb.tolist())


def run_b1(scale, workers, seed0, betas):
    W = workers or len(os.sched_getaffinity(0))
    pool = mp.Pool(W)
    t0 = time.time()
    for (b1, b2) in betas:
        for i, (law, m, n, name) in enumerate(B1_CASES):
            r = b1_zero(pool, W, law, m, n, name, b1, b2, 4096, int(1500 * scale), seed0 + 1000 * i + int(1e6 * b2))
            r["seconds"] = round(time.time() - t0, 1)
            print("T6JSON " + json.dumps(r), flush=True)
    pool.close()



# ----------------------------------------------------------------------------------------------------------------
# closed forms
# ----------------------------------------------------------------------------------------------------------------
def limit_coeffs(rule, m, n):
    """alpha_2(m, n): a_2 ~ c alpha_2 as beta2 -> 1 (a_1 = O((1-beta2)^2)); Theorem 3 of the note."""
    return (m + n) / (4.0 * m * n) if rule == "S" else 1.0 / (2.0 * n)


def paper1(m, n, q):
    """Constants of paper I (Theorem two), divided by 6 (normalization of this note)."""
    den = (m - 1) * (n - 1) * (m + 2) * (n + 2)
    a1 = 3 * ((m - 1) * (n - 1) - 2 * (m + n + 1) * q) / den
    a2 = 6 * ((m * n + 2) * q + (m - 1) * (n - 1)) / den
    return a1 / 6, a2 / 6


def q_mc(m, n, samples=2_000_000, seed=7):
    """q_{m,n} = E sum_{i != j} s_i s_j/(s_i + s_j) / E sum_i s_i for a standard Gaussian m x n matrix (paper I), with its
    standard error from 40 batches."""
    rng = np.random.default_rng(seed)
    nb = 40; k = samples // nb
    num = np.zeros(nb); den = np.zeros(nb)
    for i in range(nb):
        s = np.linalg.svd(rng.standard_normal((k, m, n)), compute_uv=False)
        pr = s[:, :, None] * s[:, None, :] / (s[:, :, None] + s[:, None, :])
        num[i] = pr.sum() - np.einsum('kii->k', pr).sum(); den[i] = s.sum()
    q = num.sum() / den.sum()
    qb = num / den
    return q, qb.std(ddof=1) / math.sqrt(nb)


# ----------------------------------------------------------------------------------------------------------------
# drivers
# ----------------------------------------------------------------------------------------------------------------
def steps_plan(kind, m, n, rule, b1, b2, scale):
    """(chains per worker, steps per worker, stride)."""
    stride = 4 if b1 > 0 else 1
    C = 1024
    base = {"sim": 6000, "gauss": 12000}[kind]
    if b1 > 0:
        base *= 3
    if kind == "sim" and b2 == 0.5:
        base *= 2
    T = int(base * scale)
    return C, T, stride


def run_job(job, sizes, scale, workers, seed0, betas, rules):
    W = workers or len(os.sched_getaffinity(0))
    for (m, n) in sizes:
        _path(m, n)
    pool = mp.Pool(W)
    t0 = time.time()
    for (m, n) in sizes:
        for (b1, b2) in betas:
            for rule in rules:
                if (b1, b2) == (0.0, 0.0) and rule == "O":
                    continue               # same map as (S): the polar factor
                if (m, n) == (1, 1) and rule == "O":
                    continue
                if job == "gauss":
                    C, T, stride = steps_plan("gauss", m, n, rule, b1, b2, scale)
                    r = gauss_config(pool, W, m, n, rule, b1, b2, C, T, stride, 4, seed0)
                    r["seconds"] = round(time.time() - t0, 1)
                    print("T6JSON " + json.dumps(r), flush=True)
                else:
                    for b in ([8] if job == "lag" else BATCHES):
                        C, T, stride = steps_plan("sim", m, n, rule, b1, b2, scale)
                        r = find_zero(pool, W, m, n, rule, b1, b2, b, C, T, stride, 4, seed0, lag=(job == "lag"))
                        r["seconds"] = round(time.time() - t0, 1)
                        print("T6JSON " + json.dumps(r), flush=True)
    pool.close()


def merge(files, tag=""):
    recs = []
    for f in files:
        for line in open(f):
            if line.startswith("T6JSON "):
                r = json.loads(line[7:])
                r["kind"] = r["kind"] + tag
                recs.append(r)
    old = json.load(open(OUT)) if os.path.exists(OUT) else {}
    table = old.get("records", {})
    for r in recs:
        table[rkey(r["kind"], r["m"], r["n"], r["rule"], r["beta1"], r["beta2"], r.get("b"))] = r
    out = dict(note="paper/adam/notes/t6_matrix_family.tex", script="adam/checks/t6_matrix.py",
               conventions="G* = (a1 E[z |z|_F^2] + a2 E[z z^T z])/(sigma^2 b); records keyed kind|m|n|rule|beta1|beta2[|b]; "
                           "kind gauss = Gaussian constants, sim = zero of the simulated mean field, lag = same with L, R "
                           "excluding the current gradient, suffix _r1 = first, smaller, independent round; kind b1 (contradiction "
                           "phase) = batch size one, rank-one two-point law, rule = law:rule, zero of the simulated field against "
                           "the leading law in 1 - beta2 (general covariance), keys pred_norm, zero_norm, ratio",
               records=table, closed=old.get("closed", {}))
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"merged {len(recs)} records, {len(table)} in {OUT}")


def rkey(kind, m, n, rule, b1, b2, b=None):
    return "|".join(str(x) for x in (kind, m, n, rule, b1, b2)) + ("" if b is None else "|b%d" % b)


def second_order(rule, m, n, b1, b2):
    """(j, a1, a2) from the expansion (eq. second of the note) in 1 - beta2, relative order 1 - beta2 included."""
    p, q = (0.25, 0.25) if rule == "S" else (0.5, 0.0)
    c = cmix(b1, b2); s2 = (1 - b2) / (1 + b2); d2 = (1 - b1) * (1 - b2) ** 2 / (1 - b1 * b2 ** 2)
    jn = 1 - c * (p * (m + 1) / n + q * (n + 1) / m) + s2 * (p * (p + 1) * (m + 1) / (2 * n) + q * (q + 1) * (n + 1) / (2 * m)
                                                              + 2 * p * q / (m * n))
    A2 = (c * (p / n + q / m)
          - d2 * (p * (p + 1) * (m + 2) / n ** 2 + q * (q + 1) * (n + 2) / m ** 2 + p * q * (m + n + 4) / (m * n))
          + c * s2 * (p * (p + 1) * (p + 2) * (2 * m + 3) / (6 * n ** 2) + q * (q + 1) * (q + 2) * (2 * n + 3) / (6 * m ** 2)
                      + p * (p + 1) * q * (n * (m + 1) + 4) / (2 * n ** 2 * m) + p * q * (q + 1) * (m * (n + 1) + 4) / (2 * n * m ** 2)))
    A1 = (-d2 * (p * (p + 1) / n ** 2 + q * (q + 1) / m ** 2 + 2 * p * q / (m * n))
          + c * s2 * (p * (p + 1) * (p + 2) / (6 * n ** 2) + q * (q + 1) * (q + 2) / (6 * m ** 2)))
    return jn * n ** (-p) * m ** (-q), A1 / jn, A2 / jn


def check_identities():
    """Exact check (sum over a basis, Wick pairings) of the Gaussian identities used in the expansion in 1 - beta2:
    third Hermite component of X X^T X X^T X = 6[(2m+2n+4) B + 2 A]; E[W A W] = n A^T + n tr(A) I; E[W H V] = 2 H."""
    import itertools
    rng = np.random.default_rng(0)
    worst = 0.0
    for (m, n) in [(2, 2), (2, 3), (3, 5)]:
        z = rng.standard_normal((m, n))
        basis = []
        for a in range(m):
            for b in range(n):
                E = np.zeros((m, n)); E[a, b] = 1; basis.append(E)
        tot = np.zeros((m, n))
        for (r, s_) in itertools.combinations(range(5), 2):
            for E in basis:
                fs = [z] * 5; fs[r] = E; fs[s_] = E
                tot += fs[0] @ fs[1].T @ fs[2] @ fs[3].T @ fs[4]
        worst = max(worst, np.abs(tot - (2 * m + 2 * n + 4) * z @ z.T @ z - 2 * (z ** 2).sum() * z).max())
        A = rng.standard_normal((m, m)); H = rng.standard_normal((m, n))

        def wick4(f):
            t = 0
            for E1 in basis:
                for E2 in basis:
                    t = t + f(E1, E1, E2, E2) + f(E1, E2, E1, E2) + f(E1, E2, E2, E1)
            return t
        worst = max(worst, np.abs(wick4(lambda a, b, c, d: a @ b.T @ A @ c @ d.T) - n * n * A - n * A.T - n * np.trace(A) * np.eye(m)).max())
        worst = max(worst, np.abs(wick4(lambda a, b, c, d: a @ b.T @ H @ c.T @ d) - (n * m + 2) * H).max())
    return worst


def muon_factor(b1):
    return (1 - b1 ** 2) / (1 + b1 + b1 ** 2)


def fx(x, signed=False):
    """fixed notation with about four significant digits."""
    ax = abs(x)
    d = 5 if ax >= 0.01 else 6 if ax >= 0.001 else 7 if ax >= 0.0001 else 8
    return f"{x:+.{d}f}" if signed else f"{x:.{d}f}"


def fmt(x, se):
    """value(error on the last digits), two significant digits of the error."""
    if not (se > 0):
        return f"{x:.6g}"
    e = int(math.floor(math.log10(se))) - 1
    d = max(0, -e)
    return f"{x:.{d}f}({int(round(se / 10 ** e))})"


def report(latex=False):
    data = json.load(open(OUT)) if os.path.exists(OUT) else dict(records={}, closed={})
    rec = data.get("records", {})
    closed = {}
    print("== beta1 = beta2 = 0: constants of paper I divided by 6 (a_i of this note)")
    for (m, n) in SIZES:
        qm, qse = q_mc(m, n)
        q = (3 * math.sqrt(2) - 2) / 7 if (m, n) == (2, 2) else qm
        a1, a2 = paper1(m, n, q)
        a1p, a2p = paper1(m, n, q + qse)
        closed[f"paper1_{m}x{n}"] = dict(q=q, q_mc=qm, q_mc_se=qse, a1=a1, a2=a2, q_exact=(m, n) == (2, 2))
        g = rec.get(rkey("gauss", m, n, "S", 0.0, 0.0))
        extra = f"   chain MC: a1 = {fmt(g['a1'], g['a1_se'])}, a2 = {fmt(g['a2'], g['a2_se'])}" if g else ""
        src = f" (exact (3 sqrt 2 - 2)/7; MC of singular values {fmt(qm, qse)})" if (m, n) == (2, 2) else \
            f" +- {qse:.5f} (MC of singular values, 2e6 samples; moves a1 by {abs(a1p - a1):.1e}, a2 by {abs(a2p - a2):.1e})"
        print(f"  {m}x{n}: q = {q:.5f}{src}  a1 = {a1:+.6f}  a2 = {a2:+.6f}  a1+a2 = {a1 + a2:.6f}{extra}")
    print(f"== exact check of the Gaussian identities of the expansion (Hermite component of degree five, E[WAW], E[WHV]): "
          f"largest error {check_identities():.1e}")
    print("== scalar reduction of the expansion: (a1+a2)/(c/2) against T2's 1 + c + 3 s2 - 6 d2/c, both exponent splits")
    for (b1, b2) in [(0.0, 0.9), (0.9, 0.99), (0.0, 0.99)]:
        c = cmix(b1, b2); s2 = (1 - b2) / (1 + b2); d2 = (1 - b1) * (1 - b2) ** 2 / (1 - b1 * b2 ** 2)
        jS, a1S, a2S = second_order("S", 1, 1, b1, b2); jO, a1O, a2O = second_order("O", 1, 1, b1, b2)
        print(f"  ({b1},{b2}): (S) {(a1S + a2S) / (c / 2):.6f}  (O) {(a1O + a2O) / (c / 2):.6f}  T2 expansion {1 + c + 3 * s2 - 6 * d2 / c:.6f}"
              f"  (differences are of second order in 1 - beta2)")
    print("== beta2 -> 1: a_2 ~ c * alpha_2(m,n), a_1 = O(c (1-beta2)); c = (1-b1)(1-b2)/(1-b1 b2)")
    for (m, n) in [(1, 1)] + SIZES:
        print(f"  {m}x{n}: alpha_2(S) = (m+n)/(4mn) = {limit_coeffs('S', m, n):.5f}   alpha_2(O) = 1/(2n) = {limit_coeffs('O', m, n):.5f}")
    allb = sorted({(r["beta1"], r["beta2"]) for r in rec.values()} | set(BETAS))
    for (b1, b2) in allb:
        print(f"  c({b1},{b2}) = {cmix(b1, b2):.6f}   s2 = {(1 - b2) / (1 + b2):.6f}   d2 = {(1 - b1) * (1 - b2) ** 2 / (1 - b1 * b2 ** 2):.6g}")
    print("== 1 x 1 (Adam): a1 + a2 from the chain against the constant C of note T2")
    for (b1, b2) in allb:
        r = rec.get(rkey("gauss", 1, 1, "S", b1, b2))
        if r and (b1, b2) in T2_C:
            t2 = T2_C[(b1, b2)]
            print(f"  ({b1},{b2}): a1+a2 = {fmt(r['a1'], r['a1_se'])}   T2: C = {t2:.6g}   ratio - 1 = {r['a1'] / t2 - 1:+.2e}"
                  f"  ({(r['a1'] - t2) / r['a1_se']:+.1f} se)   j = {fmt(r['j'], r['j_se'])}")
    print("== Gaussian constants (chain Monte Carlo), value(standard error), and the expansion in 1 - beta2")
    rows = []
    summ = {}
    for (m, n) in SIZES:
        for (b1, b2) in allb:
            for rule in ("S", "O"):
                r = rec.get(rkey("gauss", m, n, rule, b1, b2))
                if not r:
                    continue
                c = cmix(b1, b2)
                lead = c * limit_coeffs(rule, m, n)
                txt = (f"  {m}x{n} {rule if (b1, b2) != (0.0, 0.0) else 'polar'} ({b1},{b2}): j = {fmt(r['j'], r['j_se'])}  a1 = {fmt(r['a1'], r['a1_se'])}"
                       f"  a2 = {fmt(r['a2'], r['a2_se'])}  a1+a2 = {r['a1'] + r['a2']:.6f}")
                row = [f"${m}\\times{n}$", rule if (b1, b2) != (0.0, 0.0) else "polar", f"$({b1:g},{b2:g})$", fmt(r['j'], r['j_se']),
                       fmt(r['a1'], r['a1_se']), fmt(r['a2'], r['a2_se'])]
                if b2 > 0:
                    j2, a12, a22 = second_order(rule, m, n, b1, b2)
                    txt += (f"  | leading c alpha_2 = {lead:.6f} (a2/lead = {r['a2'] / lead:.4f});  2nd order: j = {j2:.5f}, a1 = {a12:+.6f},"
                            f" a2 = {a22:.6f} (a2/2nd = {r['a2'] / a22:.4f})")
                    row += [fx(lead), fx(a12, True), fx(a22)]
                    summ.setdefault(b2, []).append((lead / r['a2'] - 1, r['a2'] / a22 - 1, (r['a2'] - a22) / r['a2_se'],
                                                    (r['a1'] - a12) / r['a1_se'], -r['a1'] / r['a2']))
                else:
                    row += ["--", "--", "--"]
                rows.append(row)
                print(txt)
    for b2 in sorted(summ):
        v = np.array(summ[b2])
        print(f"   beta2 = {b2}: {len(v)} cases; leading law above a2 by {100 * v[:, 0].min():.2f}% to {100 * v[:, 0].max():.2f}%;"
              f" a2/2nd - 1 from {100 * v[:, 1].min():+.2f}% to {100 * v[:, 1].max():+.2f}%"
              f" (in standard errors of the chain: a2 {v[:, 2].min():+.2f} to {v[:, 2].max():+.2f}, a1 {v[:, 3].min():+.2f} to {v[:, 3].max():+.2f});"
              f" |a1|/a2 from {100 * v[:, 4].min():.2f}% to {100 * v[:, 4].max():.2f}%")
    if latex:
        print("%% LaTeX rows, Gaussian table")
        for row in rows:
            print(" & ".join(row) + r"\\")
    print("== direct simulation: fitted (a1, a2) at finite b against the Gaussian constants (first-order law)")
    worst = {}
    rows = []
    chi = []
    extrap = []
    offs = []
    gaps = {}
    for (m, n) in SIZES:
        for (b1, b2) in allb:
            for rule in ("S", "O"):
                g = rec.get(rkey("gauss", m, n, rule, b1, b2))
                row = [f"${m}\\times{n}$", rule if (b1, b2) != (0.0, 0.0) else "polar", f"$({b1:g},{b2:g})$"]
                if g:
                    row += [fx(g['a1'], True), fx(g['a2'])]
                have = False
                for b in BATCHES:
                    r = rec.get(rkey("sim", m, n, rule, b1, b2, b)) or rec.get(rkey("sim_r1", m, n, rule, b1, b2, b))
                    if not r or not g:
                        continue
                    have = True
                    Q = Qmatrix(m, n)[0]
                    pred = (2 * g["a1"] * Q + 2 * g["a2"] * Q @ Q.T @ Q) / math.sqrt(b)
                    gs = np.array(r["gamma_star"]); se = np.array(r["gamma_se"])
                    rel = np.linalg.norm(gs - pred) / np.linalg.norm(pred)
                    relse = np.linalg.norm(se) / np.linalg.norm(pred)
                    d2 = (r["a2"] - g["a2"]) / g["a2"]
                    d2se = math.hypot(r["a2_se"], g["a2_se"]) / g["a2"]
                    print(f"  {m}x{n} {rule} ({b1},{b2}) b={b:2d}: a1 = {fmt(r['a1'], r['a1_se'])}  a2 = {fmt(r['a2'], r['a2_se'])}  off = {r['offres']:.3f}"
                          f"  last step {r['last_step_rel']:.0e} | law: a1 = {g['a1']:+.6f}, a2 = {g['a2']:.6f} | a2 sim/law - 1 = {d2:+.4f} +- {d2se:.4f}"
                          f" | |zero - law|/|law| = {rel:.4f} +- {relse:.4f} | chain steps {r['chain_steps']:.1e} x {r['evals']}")
                    row += [fmt(r['a1'], r['a1_se']), fmt(r['a2'], r['a2_se']), f"${100 * rel:.1f}\\pm{100 * relse:.1f}$"]
                    if b not in worst or rel > worst[b][0]:
                        worst[b] = (rel, relse, f"{m}x{n} {rule} ({b1},{b2})", d2, d2se)
                    noise = np.linalg.norm(se) / np.linalg.norm(gs)
                    offs.append((r["offres"], noise, r["offres"] / noise, f"{m}x{n} {rule} ({b1},{b2}) b={b}", r["last_step_rel"]))
                    gaps.setdefault((m, n, rule, b1, b2), {})[b] = (rel, relse)
                    r1 = rec.get(rkey("sim_r1", m, n, rule, b1, b2, b))
                    if r1 and r1 is not r:
                        chi.append(((r1["a2"] - r["a2"]) / math.hypot(r1["a2_se"], r["a2_se"])) ** 2)
                        chi.append(((r1["a1"] - r["a1"]) / math.hypot(r1["a1_se"], r["a1_se"])) ** 2)
                if have:
                    rows.append(row)
                r8 = rec.get(rkey("sim", m, n, rule, b1, b2, 8)) or rec.get(rkey("sim_r1", m, n, rule, b1, b2, 8))
                r32 = rec.get(rkey("sim", m, n, rule, b1, b2, 32)) or rec.get(rkey("sim_r1", m, n, rule, b1, b2, 32))
                if g and r8 and r32:           # Richardson extrapolation in 1/b, assuming a(b) = a + e/b
                    for nm in ("a1", "a2"):
                        ex = (4 * r32[nm] - r8[nm]) / 3
                        exse = math.hypot(4 * r32[nm + "_se"], r8[nm + "_se"]) / 3
                        tot = math.hypot(exse, g[nm + "_se"])
                        extrap.append((m, n, rule, b1, b2, nm, ex, exse, g[nm], (ex - g[nm]) / tot, (ex - g[nm]) / g["a2"]))
    for b in sorted(worst):
        w = worst[b]
        print(f"== b = {b}: largest |zero - law|/|law| = {w[0]:.4f} +- {w[1]:.4f} at {w[2]} (a2 sim/law - 1 = {w[3]:+.4f} +- {w[4]:.4f})")
    if offs:
        o = max(offs); orat = max(offs, key=lambda t: t[2])
        print(f"== part of the zero not explained by the two moments (relative norm): largest {o[0]:.4f} at {o[3]} (noise of the entries in the same "
              f"norm: {o[1]:.4f}); largest ratio to the noise {orat[2]:.2f} at {orat[3]}; mean ratio {np.mean([t[2] for t in offs]):.2f}")
        print(f"== secant iteration: largest relative last step {max(t[4] for t in offs):.1e} over {len(offs)} runs")
        both = [(k, v) for k, v in gaps.items() if 8 in v and 32 in v]
        if both:
            print("== gap to the first-order law, b = 8 against b = 32 (ratio 4 expected for a 1/b correction; the gap is a norm, biased upwards by noise)")
            for k, v in both:
                print(f"  {k[0]}x{k[1]} {k[2]} ({k[3]},{k[4]}): {100 * v[8][0]:.2f}% +- {100 * v[8][1]:.2f}  ->  {100 * v[32][0]:.2f}% +- {100 * v[32][1]:.2f}")
            print(f"   range at b = 8: {100 * min(v[8][0] for k, v in both):.2f}% to {100 * max(v[8][0] for k, v in both):.2f}%;"
                  f" at b = 32: {100 * min(v[32][0] for k, v in both):.2f}% to {100 * max(v[32][0] for k, v in both):.2f}%")
    if extrap:
        print("== extrapolation b -> infinity from b = 8, 32, (4 a(32) - a(8))/3, against the law")
        for e in extrap:
            print(f"  {e[0]}x{e[1]} {e[2]} ({e[3]},{e[4]}) {e[5]}: extrapolated {fmt(e[6], e[7])}  law {e[8]:+.6f}  difference {e[9]:+.2f} se, {100 * e[10]:+.2f}% of a2")
        z = np.array([e[9] for e in extrap]); rel = np.array([abs(e[10]) for e in extrap])
        print(f"   {len(z)} numbers: mean squared normalized difference {np.mean(z ** 2):.2f} (expected 1), largest |difference| {np.abs(z).max():.2f} se,"
              f" largest |difference|/a2 = {100 * rel.max():.2f}%")
    if chi:
        print(f"== two independent rounds of the simulation: mean squared normalized difference of (a1, a2) = {np.mean(chi):.2f} over {len(chi)} numbers (expected 1)")
    if latex:
        print("%% LaTeX rows, simulation table")
        for row in rows:
            print(" & ".join(row) + r"\\")
    print("== check of the second control variate: same configuration without it")
    for k in sorted(rec):
        r = rec[k]
        if not r["kind"].startswith("sim_nocv2"):
            continue
        s0 = rec.get(rkey("sim", r["m"], r["n"], r["rule"], r["beta1"], r["beta2"], r["b"])) or \
            rec.get(rkey("sim_r1", r["m"], r["n"], r["rule"], r["beta1"], r["beta2"], r["b"]))
        txt = f"  {r['m']}x{r['n']} {r['rule']} ({r['beta1']},{r['beta2']}) b={r['b']} [{r['kind']}]: without: a1 = {fmt(r['a1'], r['a1_se'])}  a2 = {fmt(r['a2'], r['a2_se'])}"
        if s0:
            txt += (f"   with: a1 = {fmt(s0['a1'], s0['a1_se'])}  a2 = {fmt(s0['a2'], s0['a2_se'])}   difference of a2: "
                    f"{(r['a2'] - s0['a2']) / math.hypot(r['a2_se'], s0['a2_se']):+.2f} se, of a1: {(r['a1'] - s0['a1']) / math.hypot(r['a1_se'], s0['a1_se']):+.2f} se")
        print(txt)
    print("== lagged preconditioner (L, R exclude the current gradient; momentum before the whitening), b = 8")
    for k in sorted(rec):
        r = rec[k]
        if r["kind"] != "lag":
            continue
        g = rec.get(rkey("gauss", r["m"], r["n"], r["rule"], r["beta1"], r["beta2"]))
        s8 = rec.get(rkey("sim", r["m"], r["n"], r["rule"], r["beta1"], r["beta2"], 8)) or \
            rec.get(rkey("sim_r1", r["m"], r["n"], r["rule"], r["beta1"], r["beta2"], 8))
        txt = f"  {r['m']}x{r['n']} {r['rule']} ({r['beta1']},{r['beta2']}): a1 = {fmt(r['a1'], r['a1_se'])}  a2 = {fmt(r['a2'], r['a2_se'])}"
        if s8:
            txt += (f"   same-time rule at b = 8: a2 = {fmt(s8['a2'], s8['a2_se'])};  ratio lagged/same-time = {r['a2'] / s8['a2']:.4f} +- "
                    f"{math.hypot(r['a2_se'] / s8['a2'], r['a2'] * s8['a2_se'] / s8['a2'] ** 2):.4f} (predicted, leading order: beta1 = {r['beta1']})")
        print(txt)
    print("== consequences: coefficient a1 + a2 (rank-one or independent-entry noise), per rule")
    crow = []
    for (m, n) in SIZES:
        cl = closed[f"paper1_{m}x{n}"]
        for (b1, b2) in allb:
            if (b1, b2) == (0.0, 0.0):
                continue
            gS = rec.get(rkey("gauss", m, n, "S", b1, b2)); gO = rec.get(rkey("gauss", m, n, "O", b1, b2))
            if not gS or not gO:
                continue
            mu = (cl["a1"] + cl["a2"]) * muon_factor(b1)
            t2 = T2_C.get((b1, b2), float("nan"))
            sg = muon_factor(b1) / 6
            print(f"  {m}x{n} ({b1},{b2}): (S) {gS['a1'] + gS['a2']:.6f}  (O) {gO['a1'] + gO['a2']:.6f}  Muon(beta1) {mu:.6f}  Adam C {t2:.6f}  signum(beta1) {sg:.6f}"
                  f"  | (S)/Muon = {(gS['a1'] + gS['a2']) / mu:.3f}  (O)/(S) = {(gO['a1'] + gO['a2']) / (gS['a1'] + gS['a2']):.3f}  (S)/Adam = {(gS['a1'] + gS['a2']) / t2:.3f}"
                  f"  [limits: (O)/(S) -> {2 * m / (m + n):.3f}, (S)/Adam -> {(m + n) / (2 * m * n):.3f}]")
            crow.append(" & ".join([f"${m}\\times{n}$", f"$({b1:g},{b2:g})$", f"{gS['a1'] + gS['a2']:.5f}", f"{gO['a1'] + gO['a2']:.5f}",
                                    f"{mu:.5f}", f"{t2:.5f}", f"{sg:.5f}", f"{(gS['a1'] + gS['a2']) / mu:.2f}",
                                    f"{(gO['a1'] + gO['a2']) / (gS['a1'] + gS['a2']):.3f}", f"{(gS['a1'] + gS['a2']) / t2:.3f}"]) + r"\\")
    if latex:
        print("%% LaTeX rows, consequences table")
        for row in crow:
            print(row)
    report_review(rec, closed)
    data["closed"] = closed
    data["provenance"] = PROVENANCE
    if rec:
        json.dump(data, open(OUT, "w"), indent=1)


def report_review(rec, closed):
    """Numbers added in the contradiction phase (editor): every figure of the note's review paragraphs."""
    print("== [review] bound on the direction: sum_k w_k u_k^(-1/2) (earlier version) against kappa^(1/2), kappa = sum_k w_k^2/u_k")
    for (b1, b2) in [(0.9, 0.9), (0.9, 0.99), (0.9, 0.999)]:
        print(f"  ({b1},{b2}): {(1 - b1) / (math.sqrt(1 - b2) * (1 - b1 / math.sqrt(b2))):.2f} against "
              f"{math.sqrt((1 - b1) ** 2 / ((1 - b2) * (1 - b1 ** 2 / b2))):.2f}")
    for b2 in (0.9, 0.99):
        v = []
        for r in rec.values():
            if r["kind"] == "gauss" and r["beta2"] == b2 and r["m"] > 1:
                v.append((second_order(r["rule"], r["m"], r["n"], r["beta1"], b2)[1] / r["a1"] - 1, r["a1_se"] / abs(r["a1"])))
        if v:
            v = np.array(v)
            print(f"== [review] a1 of the expansion (second) against the chain, beta2 = {b2}: |a1| overestimated by {100 * v[:, 0].min():+.0f}% to "
                  f"{100 * v[:, 0].max():+.0f}% ({len(v)} cases; standard error of the chain: {100 * v[:, 1].min():.0f}% to {100 * v[:, 1].max():.0f}% of a1)")
    print("== [review] shared random numbers: normalized deviations (a2 sim - a2 law)/se of (S) and (O), same size, betas, b")
    xs = []; ys = []; bs = []
    for (m, n) in SIZES:
        for (b1, b2) in BETAS[1:]:
            for b in BATCHES:
                dev = []
                for rule in "SO":
                    g = rec.get(rkey("gauss", m, n, rule, b1, b2)); r = rec.get(rkey("sim", m, n, rule, b1, b2, b))
                    if g and r:
                        dev.append((r["a2"] - g["a2"]) / r["a2_se"])
                if len(dev) == 2:
                    xs.append(dev[0]); ys.append(dev[1]); bs.append(b)
    if xs:
        xs = np.array(xs); ys = np.array(ys); bs = np.array(bs)
        d32 = np.concatenate([xs[bs == 32], ys[bs == 32]])
        print(f"  correlation between (S) and (O): {np.corrcoef(xs, ys)[0, 1]:.2f} over {len(xs)} pairs; at b = 32: "
              f"{np.corrcoef(xs[bs == 32], ys[bs == 32])[0, 1]:.2f} over {(bs == 32).sum()} pairs; at b = 32, {(d32 < 0).sum()} of {len(d32)} "
              f"deviations are negative, mean {d32.mean():+.2f} se")
    print("== [review] (S) against Muon(beta1) depends on the law: coefficient pairs (a1, a2) and ratios of the limit gradients, 2x2")
    cl = closed.get("paper1_2x2")
    if cl:
        for (b1, b2) in [(0.9, 0.9), (0.9, 0.99)]:
            g = rec.get(rkey("gauss", 2, 2, "S", b1, b2))
            if not g:
                continue
            mu = (muon_factor(b1) * cl["a1"], muon_factor(b1) * cl["a2"])
            laws = {"A = 0": (0.0, 1.0), "A = B": (1.0, 1.0), "B = A/2": (1.0, 0.5)}
            txt = "; ".join(f"{k}: (S)/Muon = {(g['a1'] * wa + g['a2'] * wb) / (mu[0] * wa + mu[1] * wb):.2f}" for k, (wa, wb) in laws.items())
            print(f"  ({b1},{b2}): Muon ({mu[0]:+.6f}, {mu[1]:.6f}); (S) ({g['a1']:+.7f}, {g['a2']:.7f}); {txt}")
    print("== [review] batch size one, rank-one two-point laws (job b1): zero of the simulated field against the leading law in 1 - beta2")
    b1r = {r["rule"]: r for r in rec.values() if r["kind"] == "b1"}
    for k in sorted(b1r):
        r = b1r[k]
        print(f"  {r['m']}x{r['n']} {k} ({r['beta1']},{r['beta2']}): |law| = {r['pred_norm']:.4e}  |zero| = {r['zero_norm']:.4e} +- {r['zero_norm_se']:.1e}"
              f"  <zero, law>/|law|^2 = {r['ratio']:.4f} +- {r['ratio_se']:.4f}  orthogonal part/|law| = {r['orth']:.4f}  last step {r['last_step_rel']:.0e}"
              f"  ({r['chain_steps']:.1e} chain steps x {r['evals']})")
    for law in ("iso", "aniso"):
        a, b_, s_ = b1r.get(law + ":OL"), b1r.get(law + ":OR"), b1r.get(law + ":S")
        if a and b_:
            rat = b_["zero_norm"] / a["zero_norm"]
            rse = rat * math.hypot(a["zero_norm_se"] / a["zero_norm"], b_["zero_norm_se"] / b_["zero_norm"])
            print(f"  {law}: |zero| right-sided / left-sided = {rat:.3f} +- {rse:.3f} (leading law {b_['pred_norm'] / a['pred_norm']:.3f}; "
                  f"isotropic rule n/m = {a['n'] / a['m']:.2f})" + (f"; two-sided / left-sided = {s_['zero_norm'] / a['zero_norm']:.3f} "
                  f"(leading law {s_['pred_norm'] / a['pred_norm']:.3f})" if s_ else ""))
    att = os.path.join("adam", "results", "t6_attack.json")
    if os.path.exists(att):
        A = json.load(open(att))
        print("== [review] numbers quoted from the attack referee's file adam/results/t6_attack.json (script adam/checks/t6_attack.py)")
        for k, r in A.get("sim", {}).items():
            if k.startswith("b1|") and "lead" in r:
                a = [x for x in r["a"] if x == x]; e = [x for x in r["se"] if x == x]
                tot = sum(a) if k.startswith("b1|rank1") else a[-1]
                print(f"  {k}: (a1 + a2 if rank1, else a2)/leading = {tot / r['lead']:.4f} +- {e[-1] / r['lead']:.4f}" +
                      (f"   a1/leading = {a[0] / r['lead']:+.4f} +- {e[0] / r['lead']:.4f}" if len(a) == 2 else ""))
        for k, r in A.get("sim", {}).items():
            if k[:2] in ("b8", "b3", "b1") and not k.startswith("b1|"):
                kk = k.split("|"); m_, n_ = (int(x) for x in kk[2].split("x"))
                g = rec.get(rkey("gauss", m_, n_, kk[3], float(kk[4]), float(kk[5])))
                if g:
                    print(f"  {k}: a2/law - 1 = {100 * (r['a'][1] / g['a2'] - 1):+.1f}% +- {100 * r['se'][1] / g['a2']:.1f}")
        import ast
        for k, r in A.get("recheck", {}).items():
            if k.startswith("sim|") and isinstance(r, dict) and "a" in r:
                kk = k.split("|"); cfg = ast.literal_eval(kk[1])
                g = rec.get(rkey("gauss", cfg[0], cfg[1], cfg[2], cfg[3], cfg[4]))
                if g:
                    print(f"  rerun {k}: a2/law - 1 = {100 * (r['a'][1] / g['a2'] - 1):+.1f}% +- {100 * r['se'][1] / g['a2']:.1f}")
        for k, r in A.get("lag", {}).items():
            if isinstance(r, dict):
                print(f"  lag {k}: a2 = {fmt(r['a'][1], r['se'][1])}  a1 = {fmt(r['a'][0], r['se'][0])}")
            else:
                print(f"  lag {k}: {r[0]:.4f} +- {r[1]:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", choices=["gauss", "sim", "lag", "b1"])
    ap.add_argument("--size", default="all")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--betas", default="all")
    ap.add_argument("--rules", default="S,O")
    ap.add_argument("--merge", nargs="+")
    ap.add_argument("--tag", default="", help="suffix added to the kind of merged records (e.g. _r1)")
    ap.add_argument("--latex", action="store_true")
    ap.add_argument("--nocv2", action="store_true", help="simulation without the second control variate")
    a = ap.parse_args()
    if a.nocv2:
        USE_CV2 = False
    if a.merge:
        merge(a.merge, a.tag)
    elif a.job:
        if a.size == "all":
            sizes = ([(1, 1)] if a.job == "gauss" else []) + SIZES
        else:
            sizes = [tuple(int(x) for x in s.split("x")) for s in a.size.split(",")]
        betas = BETAS if a.betas == "all" else [tuple(float(x) for x in s.split(":")) for s in a.betas.split(",")]
        if a.job == "b1":
            run_b1(a.scale, a.workers, a.seed, [(0.0, 0.99)] if a.betas == "all" else betas)
        else:
            run_job(a.job, sizes, a.scale, a.workers, a.seed, betas, a.rules.split(","))
    else:
        report(a.latex)
