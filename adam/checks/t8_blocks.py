#!/usr/bin/env python3
"""Note T8 (paper/adam/notes/t8_curvature_moment.tex), Sections 5 to 7: per-sample curvature in the metric of the
second moment, at the minimizer W* of the benchmark problems (scaled features, lam = 1/n).

W* is computed here by Newton's method on the full data (gradient norm printed). Notation: h = eigenvalues of
H + lam I on the gauge subspace (side D = (K-1) d), P_p = (H + lam I)^(-p), C_i the curvature of row i
(Q^T (diag p_i - p_i p_i^T) Q) (x) x_i x_i^T, B_i B_i^T = Q^T (diag p_i - p_i p_i^T) Q.

Printed per dataset (one point W*, no optimizer run):
  line 1  n, d, K, D, psi, gradient norm, smallest and largest h, sqrt(kappa).
  line 2  d_eff = tr(H (H + lam I)^-1) (also as the mean over the rows of tr(P_1 C_i): the trace identity),
          tau = max_i tr(P_1 C_i), ell = max_i lambda_max(P_1 C_i); bound of the matrix Chernoff theorem on L_B for one
          block (probability 1 - 1e-2) and for all the n/b blocks of one permutation; measured L_B on `NB` blocks of
          one permutation: median, largest; the lower bound max(1, d_eff/(b (K-1))).
  line 3  importance rows with q_i = 1/(2n) + tr(P_1 C_i)/(2 n d_eff): largest term; the method's law q_i = 1/(2n) +
          a_i/(2 sum a), a_i = (kappa_i + mean kappa)|x_i|^2: largest term B_q; s = 8 D rows drawn from it.
  line 4  sampled V at W* (edge form with two pairs per row in expectation; 5 draws, 3 if D > 300): smallest and largest
          eigenvalue of (H + lam I)^(-1/2) (V + lam I) (H + lam I)^(-1/2), for one feed of 8 D rows and for the state after
          6 feeds with beta2 = 1/2 and the floor 1/2 of the exact diagonal, 8 D rows and max(1024, 8 D) rows.
  line 5  exponents p = 0, 1/4, 1/2, 3/4, 1: k_max(p) = max over the NB blocks of the largest eigenvalue of
          P^(1/2) (H_B + lam I) P^(1/2) divided by the smallest eigenvalue of P^(1/2) (H + lam I) P^(1/2), for the exact
          metric, for the last sampled V of line 4, and the same with single rows in place of blocks
          (exact metric).
Usage: python3 adam/checks/t8_blocks.py [dataset ...]
"""
import os
import sys
import time
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench"))
import core  # noqa: E402

B = 128
NB = 60
PS = (0.0, 0.25, 0.5, 0.75, 1.0)
ALL = ["codrna", "phishing", "w8a", "protein", "connect4", "ijcnn1", "mushrooms", "seismic", "shuttle", "sensorless"]


def probs(X, W):
    Z = X @ W.T
    Z -= Z.max(axis=1, keepdims=True)
    P = np.exp(Z)
    return P / P.sum(axis=1, keepdims=True)


def hessian(X, P, Q, w=None):
    n, d = X.shape
    K1 = Q.shape[1]
    w = np.full(n, 1.0 / n) if w is None else w
    PQ = P @ Q
    H = np.zeros((K1, d, K1, d))
    for a in range(K1):
        for c in range(a, K1):
            cac = P @ (Q[:, a] * Q[:, c]) - PQ[:, a] * PQ[:, c]
            M = X.T @ (X * (cac * w)[:, None])
            H[a, :, c, :] = M
            H[c, :, a, :] = M.T
    return H.reshape(K1 * d, K1 * d)


def objective(X, y, W, lam):
    Z = X @ W.T
    m = Z.max(axis=1)
    lse = m + np.log(np.exp(Z - m[:, None]).sum(axis=1))
    return float((lse - Z[np.arange(len(y)), y]).mean() + 0.5 * lam * (W * W).sum())


def newton(X, y, K, lam, Q):
    n, d = X.shape
    Y = np.zeros((n, K))
    Y[np.arange(n), y] = 1.0
    W = np.zeros((K, d))
    f = objective(X, y, W, lam)
    for it in range(60):
        P = probs(X, W)
        G = (P - Y).T @ X / n + lam * W
        gn = float(np.sqrt((G * G).sum()))
        if gn < 1e-12:
            break
        H = hessian(X, P, Q)
        H[np.diag_indices_from(H)] += lam
        S = Q @ np.linalg.solve(H, (Q.T @ G).ravel()).reshape(K - 1, d)
        t = 1.0
        dec = float((G * S).sum())
        while t > 1e-6:
            fn = objective(X, y, W - t * S, lam)
            if fn <= f - 1e-4 * t * dec or dec < 1e-13:
                break
            t *= 0.5
        W = W - t * S
        f = objective(X, y, W, lam)
    return W, gn, it


def one(ds):
    t0 = time.time()
    prob = core.load_problem(ds, need_ref=False)
    X, y = np.asarray(prob._X), np.asarray(prob._y)
    n, d, K, lam = prob.n, prob.d, prob.K, prob.lam
    Q = core.gauge_basis(K)
    K1, D = K - 1, (K - 1) * d
    W, gn, it = newton(X, y, K, lam, Q)
    P = probs(X, W)
    H = hessian(X, P, Q)
    h, E = np.linalg.eigh(H)
    hl = np.maximum(h, 0.0) + lam
    r2 = (X * X).sum(axis=1)
    psi = 1 - r2.mean() ** 2 / (r2 * r2).mean()
    kap = 1.0 - (P * P).sum(axis=1)
    out = [f"{ds}: n {n} d {d} K {K} D {D} psi {psi:.3f} | Newton {it} steps, |grad| {gn:.1e} | h in [{hl.min():.3e}, "
           f"{hl.max():.3e}] sqrt(kappa) {np.sqrt(hl.max() / hl.min()):.1f} n/b {n / B:.0f}"]
    PQ = P @ Q
    C = np.einsum("ik,ka,kc->iac", P, Q, Q) - PQ[:, :, None] * PQ[:, None, :]

    def row_stats(Pm):
        """lambda_max and trace of P^(1/2) C_i P^(1/2) for every row."""
        T = Pm.reshape(K1, d, K1, d)
        G = np.empty((n, K1, K1))
        for a in range(K1):
            for c in range(a, K1):
                G[:, a, c] = np.einsum("ij,ij->i", X @ T[a, :, c, :], X)
                G[:, c, a] = G[:, a, c]
        tr = np.einsum("iac,iac->i", C, G)
        if K1 == 1:
            return tr, tr
        return np.linalg.eigvals(C @ G).real.max(axis=1), tr

    P1 = (E / hl) @ E.T
    lm, tr = row_stats(P1)
    deff = float((np.maximum(h, 0) / hl).sum())
    ell, tau = float(lm.max()), float(tr.max())
    rng = np.random.default_rng(12345)
    perm = rng.permutation(n)
    nblk = min(NB, n // B)

    def bfac(rows):
        """Factor Y (rows*K x D) with Y^T Y / b = data Hessian of the block."""
        p = P[rows]
        s = np.sqrt(p)
        F = s[:, None, :] * (Q.T[None] - (p @ Q)[:, :, None])          # (m, K1, K): Q^T (diag sqrt p - p sqrt p^T)
        Y = np.einsum("iak,ij->ikaj", F, X[rows])
        return Y.reshape(len(rows) * K, D)

    blocks = [bfac(perm[k * B:(k + 1) * B]) for k in range(nblk)] if D * B * K * nblk < 1.2e8 else None

    def block_max(half):
        """Largest eigenvalue of half^T (H_B + lam I) half for each block, half a square root of the metric."""
        res = []
        for k in range(nblk):
            Y = (blocks[k] if blocks is not None else bfac(perm[k * B:(k + 1) * B])) @ half
            M = Y.T @ Y / B + lam * (half.T @ half)
            res.append(np.linalg.eigvalsh(M)[-1])
        return np.array(res)

    LB = block_max(E * hl ** -0.5)

    def chern(Bmax, logterm):
        """delta with (Bmax) logterm / b = (1+delta) log(1+delta) - delta."""
        t = Bmax * logterm
        lo, hi = 0.0, 1e6
        for _ in range(200):
            m = 0.5 * (lo + hi)
            if (1 + m) * np.log1p(m) - m < t:
                lo = m
            else:
                hi = m
        return hi
    b1 = 1 + chern((ell + 1) / B, np.log(D / 1e-2))
    bn = 1 + chern((ell + 1) / B, np.log(D * np.ceil(n / B) / 1e-2))
    out.append(f"   d_eff {deff:.2f} (mean of the row traces {tr.mean():.2f}, D {D}); tau {tau:.1f} ell {ell:.1f}; L_B Chernoff "
               f"{b1:.2f} (one block) {bn:.2f} (all); measured on {nblk} blocks: median {np.median(LB):.2f} max {LB.max():.2f}; "
               f"lower bound {max(1.0, deff / (B * K1)):.2f}; d_eff/b {deff / B:.2f}")
    qlev = 0.5 / n + 0.5 * tr / tr.sum()
    a = (kap + kap.mean()) * r2
    qm = 0.5 / n + 0.5 * a / a.sum()
    Bq = float((lm / (n * qm)).max())
    s = int(min(n, 8 * D))
    out.append(f"   largest term lambda_max(P_1 C_i)/(n q_i): uniform {ell:.1f}, half leverage {float((lm / (n * qlev)).max()):.1f} "
               f"(2 d_eff {2 * deff:.1f}), the method's law {Bq:.1f}; s = {s}, s/B_q {s / Bq:.1f}, log D {np.log(D):.1f}")
    # sampled V
    ia, ic = np.triu_indices(K, 1)
    half = E * hl ** -0.5
    Hd = np.diag(H)
    s2 = int(min(n, max(1024, 8 * D)))

    def draw(s):
        """One sampled curvature term: s draws from qm, at most two pairs per row in expectation (edge form)."""
        cnt = np.bincount(rng.choice(n, s, p=qm / qm.sum()), minlength=n)
        rows = np.flatnonzero(cnt)
        w = cnt[rows] / (s * n * qm[rows])
        U = P[rows][:, ia] * P[rows][:, ic] * w[:, None]
        if len(ia) > 2:
            th = U.sum(axis=1) / 2.0
            keep = rng.random(U.shape) * th[:, None] < U
            U = np.maximum(U, th[:, None])
        else:
            keep = U > 0
        V = np.zeros((K1, d, K1, d))
        for l in range(len(ia)):
            sel = np.flatnonzero(keep[:, l])
            if len(sel):
                Xs = X[rows[sel]]
                q = Q[ia[l]] - Q[ic[l]]
                V += np.einsum("a,c,jk->ajck", q, q, Xs.T @ (Xs * U[sel, l][:, None]))
        return V.reshape(D, D)

    def floored(V):
        V = V.copy()
        di = np.diag_indices(D)
        V[di] = np.maximum(V[di], 0.5 * Hd)
        return V

    def ema(s, feeds=6):
        """V after `feeds` feeds at W* with beta2 = 1/2 and the bias correction."""
        V = np.zeros((D, D))
        for _ in range(feeds):
            V = 0.5 * V + 0.5 * draw(s)
        return V / (1 - 0.5 ** feeds)

    def ext(V):
        e = np.linalg.eigvalsh(half.T @ (V + lam * np.eye(D)) @ half)
        return e[0], e[-1]
    parts, Vkeep = [], None
    for name, fn in ((f"one feed of 8 D = {s} rows", lambda: draw(s)), (f"6 feeds of 8 D rows, beta2 = 1/2, floor", lambda: floored(ema(s))),
                     (f"6 feeds of max(1024, 8 D) = {s2} rows, floor", lambda: floored(ema(s2)))):
        ex = []
        for rep in range(3 if D > 300 else 5):
            Vkeep = fn()
            ex.append(ext(Vkeep))
        ex = np.array(ex)
        parts.append(f"{name}: [{ex[:, 0].min():.3g}, {ex[:, 1].max():.3g}] (median of the smallest {np.median(ex[:, 0]):.3g})")
    out.append("   V + lam I relative to H + lam I, extreme eigenvalues over the draws: " + "; ".join(parts))
    # exponents
    hv, Ev = np.linalg.eigh(Vkeep)
    hv = np.maximum(hv, 0) + lam
    A = H + lam * np.eye(D)
    rx, rv, rs = [], [], []
    for p in PS:
        mu = hl.min() ** (1 - p)
        hf = E * hl ** (-p / 2)
        rx.append(block_max(hf).max() / mu)
        hs = Ev * hv ** (-p / 2)
        ev = np.linalg.eigvalsh(hs.T @ A @ hs)
        rv.append(block_max(hs).max() / ev[0])
        rs.append((row_stats((E * hl ** -p) @ E.T)[0].max() + lam * hl.min() ** -p) / mu)
    f = lambda v: " ".join(f"{x:.3g}" for x in v)
    out.append(f"   k_max at p = 0, 1/4, 1/2, 3/4, 1: exact metric {f(rx)} | sampled V {f(rv)} | single rows, exact metric {f(rs)}")
    out.append(f"   [{time.time() - t0:.1f} s]")
    return "\n".join(out), (ds, psi, rx, rv, n / B)


# passes + matrix passes to 1e-6 at the fixed exponents 1 and 1/2, everything else equal, lr tuned for each: ten-seed
# medians of the registered procedure, copied from the table of item 18 of paper/adam/notes/v2_design_adam_curv.md
MEASURED = {"codrna": (2.72, 3.238), "phishing": (7.369, 9.126), "protein": (13.23, 48.63), "ijcnn1": (3.282, 3.022),
            "connect4": (4.576, 4.577), "seismic": (5.592, 5.103), "mushrooms": (8.889, 9.74), "shuttle": (12.66, 11.63),
            "w8a": (34.83, 18.66), "sensorless": (207.2, 97.05)}


def ranks(v):
    r = np.empty(len(v))
    r[np.argsort(v)] = np.arange(len(v))
    return r


if __name__ == "__main__":
    from multiprocessing import Pool
    names = sys.argv[1:] or ALL
    with Pool(min(len(names), len(os.sched_getaffinity(0)))) as pool:
        rows = []
        for r, info in pool.imap(one, names):
            print(r, flush=True)
            rows.append(info)
    if len(rows) > 3:
        print("ratio (exponent 1/2)/(exponent 1): measured passes + matrix passes | k_max exact metric | k_max sampled V | psi")
        M = []
        for ds, psi, rx, rv, nb in rows:
            m = MEASURED[ds][1] / MEASURED[ds][0]
            M.append((m, rx[2] / rx[4], rv[2] / rv[4], psi))
            print(f"   {ds:11s} {m:6.3f} | {M[-1][1]:8.3g} | {M[-1][2]:8.3g} | {psi:.3f}")
        M = np.array(M)
        for j, name in ((1, "k_max exact"), (2, "k_max sampled"), (3, "psi")):
            print(f"   rank correlation of the measured ratio with {name}: {np.corrcoef(ranks(M[:, 0]), ranks(M[:, j]))[0, 1]:.2f}")
