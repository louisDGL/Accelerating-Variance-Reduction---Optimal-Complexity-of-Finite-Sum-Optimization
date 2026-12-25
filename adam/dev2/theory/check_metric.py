"""Checks of the section "The metric of the row method" (labels gd-): one line per checked statement, on random instances.
python check_metric.py [seed]      (numpy, scipy; one process, about a minute). The lines marked [R] are the tests of a referee, rewritten here."""
import sys, numpy as np, scipy.linalg as sl
from scipy.special import expit as sig
from scipy.optimize import brentq
rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 14); bad = 0
def line(name, ok, info):
    global bad; bad += not ok; print(("OK   " if ok else "FAIL ") + name.ljust(80) + info, flush=True)
def spd(d, c=2.0, r=None):                                               # random symmetric positive (semi)definite matrix, eigenvalues 10^U(-c, c)/2, rank r
    U = np.linalg.qr(rng.normal(size=(d, d)))[0]; e = 10 ** rng.uniform(-c / 2, c / 2, d); e[(d if r is None else r):] = 0; return (U * e) @ U.T
def fun(A, f): e, V = np.linalg.eigh((A + A.T) / 2); return (V * f(np.maximum(e, 0))) @ V.T
root = lambda A: fun(A, np.sqrt); inv = np.linalg.inv; tr = np.trace
def fid(H, S): h = root(H); return tr(root(h @ S @ h))
def gm(H, S): h = root(H); k = inv(h); return k @ root(h @ S @ h) @ k    # H^-1 # S
pi = lambda P, H, S: tr(P @ H) * tr(inv(P) @ S)
# ---------------------------------------------------------------- gd-count
w = np.inf; sk = np.inf; tb = 0; up = 0
def steps(n, Lam, nu, K):                                                # eta_0 = 1/(4 nu Lam), eta_{k+1} = eta_k + min(eta_k, 1/(4 Lam))/(4n)
    e = [1 / (4 * nu * Lam)]
    for _ in range(K): e.append(e[-1] + min(e[-1], 1 / (4 * Lam)) / (4 * n))
    return np.array(e)
warm = lambda n, nu: int(np.ceil((4 * n + 1) * np.log(nu)))
for _ in range(400):
    n = int(rng.integers(2, 40)); L = 10 ** rng.uniform(-3, 3, n); q = np.sqrt(L); p = .5 * (1 / n + q / q.sum()); Lam = q.mean() ** 2; nu = 10 ** (rng.uniform(0, 3) * rng.integers(0, 2)); K1 = warm(n, nu); K = K1 + int(n * rng.integers(1, 30)); eta = steps(n, Lam, nu, K)
    g = eta[:, None] / (n * p); w = min(w, ((g[:-1] ** 2 + g[:-1] / L) / (g[1:] ** 2 + (1 - p) * g[1:] / L)).min()); sk = min(sk, eta[:K].sum() / ((K - K1) ** 2 / n / (32 * Lam))); up = max(up, eta[:K].sum() / (K * K / n / (32 * Lam) * (1 + 8 * n / K)))
    tb = max(tb, nu * ((g[0] ** 2 + g[0] / L) * L * Lam).max())
line("gd-count (a): the steps satisfy (G'); S_K; weight of the first table", w >= 1 - 1e-12 and sk >= 1 and up <= 1 and tb <= .75 + 1e-12, f"least margin {w:.6f} >= 1; S_K 32 Lam/n between {sk:.2f} T^2 and {up:.2f} T(T+8); nu x table weight <= {tb:.3f} (3/4)")
worst = np.inf
def implicit(a, yy, hh, z, s, g):                                        # r with r = sig(z + s (g - r)) - yy (logistic) by bisection
    lo, hi = -1., 1.
    for _ in range(60):
        m = (lo + hi) / 2
        if m - (sig(z + s * (g - m)) - yy) > 0: hi = m
        else: lo = m
    return (lo + hi) / 2
for _ in range(150):                                                     # one step, mean over the row drawn, logistic rows, ridge in the drift, metric P
    n, d = int(rng.integers(2, 6)), int(rng.integers(1, 5)); X = rng.normal(size=(n, d)) * 2; y = rng.integers(0, 2, n); P = spd(d); lam = 10 ** rng.uniform(-3, 1); Pi = inv(P)
    x2 = np.einsum('ij,jk,ik->i', X, P, X); L = x2 / 4; p = rng.dirichlet(np.ones(n)) * .9 + .1 / n; eta = 10 ** rng.uniform(-2, 2); ga = eta / (n * p); W = rng.normal(size=d) * 2; tab = rng.uniform(-1, 1, n); xr = rng.normal(size=d) * 2; xi = rng.normal(size=(n, d)) * 2
    phi = lambda t: np.logaddexp(0, t) - y * t; dph = lambda t: sig(t) - y; v = np.linalg.solve(np.eye(d) + eta * lam * P, W - eta * P @ X.T @ tab / n)
    new = np.array([implicit(None, y[i], None, X[i] @ v, ga[i] * x2[i], tab[i]) for i in range(n)]); xh = v + (ga * (tab - new))[:, None] * (X @ P); yi = dph(np.sum(X * xi, 1))
    def Lag(x, pts, r): t = np.sum(X * pts, 1); return np.mean(phi(t) + r * (X @ x - t)) + lam / 2 * x @ x
    nq = lambda a: a @ Pi @ a; c = (ga ** 2 + ga / L) * x2; co = (ga ** 2 + (1 - p) * ga / L) * x2
    lhs = 2 * eta * (Lag(v, xi, yi) - Lag(xr, xh, new)) + sum(p[i] * (nq(xh[i] - xr) + (c * (yi - np.where(np.arange(n) == i, new, tab)) ** 2).sum()) for i in range(n)); rhs = nq(W - xr) + (co * (yi - tab) ** 2).sum()
    worst = min(worst, (rhs - lhs) / rhs)
line("gd-count (a): gap inequality of one step, ridge in the drift, metric P", worst >= -1e-9, f"150 logistic states, exact mean: least relative slack {worst:.1e}")
wr = 0; rat = []; w2 = 0
for _ in range(40):                                                      # exact mean of the whole run for least-squares rows
    n, d = int(rng.integers(3, 15)), int(rng.integers(1, 6)); X = rng.normal(size=(n, d)) * 10 ** rng.uniform(-1, 1, d); h = 10 ** rng.uniform(-1, 1, n); y = rng.normal(size=n); lam = 10 ** rng.uniform(-4, 0); P = spd(d, 3); H = (X * h[:, None]).T @ X / n
    Ws = np.linalg.solve(H + lam * np.eye(d), X.T @ (h * y) / n); F = lambda W: np.mean(h * (X @ W - y) ** 2) / 2 + lam / 2 * W @ W; x2 = np.einsum('ij,jk,ik->i', X, P, X); L = h * x2; q = np.sqrt(L); p = .5 * (1 / n + q / q.sum()); Lam = q.mean() ** 2
    W0 = rng.normal(size=d) * 3; W = W0.copy(); fill = rng.integers(0, 2); t0 = h * (X @ W0 - y) if fill else rng.normal(size=n); t = t0.copy(); B = np.zeros(d); S = 0.; e, V = np.linalg.eigh(P); nu = float(n if fill else rng.choice([1, 3])); K1 = warm(n, nu); st = steps(n, Lam, nu, K1 + 40 * n); D = W0 - Ws
    ts = 1.5 * np.mean((h * (X @ Ws - y) - t0) ** 2 / h); sp = (tr(P @ H) * (D @ inv(P) @ D))
    for k in range(K1 + n * 40):
        eta = st[k]; ga = eta / (n * p); v = V @ ((V.T @ (W - eta * P @ X.T @ t / n)) / (1 + eta * lam * e)); new = (h * (X @ v - y) + ga * L * t) / (1 + ga * L)
        W = v + (P @ X.T) @ (eta / n * (t - new)); t = t + p * (new - t); B += eta * v; S += eta; T = (k + 1 - K1) / n
        if T > 0 and T == int(T) and T * T > 48 / nu:
            m = B / S; r = (F(m) - F(Ws)) / (16 / (T * T - 48 / nu) * (Lam * D @ inv(P) @ D / n + ts / nu)); wr = max(wr, r); rat.append(r)
            if fill: w2 = max(w2, (F(m) - F(Ws)) / (40 * sp / (n * T * T - 48)))
line("gd-count (a): value at the mean point against the two bounds", wr <= 1 and w2 <= 1, f"40 least-squares problems, exact mean, 40 passes: value/bound <= {wr:.3f}, median {np.median(rat):.4f}; table filled at W_0: <= {w2:.3f} of 40 pi/(n T^2 - 48)")
# [R] all sequences of draws, piecewise quadratic rows (curvature h inside |z - z*| <= c, tail x h outside), ridge zero or not, any first table
def dph_(z, h, zs, c, tail, g0): s = z - zs; m = np.clip(s, -c, c); return h * (m + tail * (s - m)) + g0
def phi_(z, h, zs, c, tail, g0): s = np.abs(z - zs); m = np.minimum(s, c); return h * (m * m / 2 + (s - m) * c + tail * (s - m) ** 2 / 2) + g0 * z
def prox_(a, st, h, zs, c, tail, g0): b = a - zs - st * g0; return zs + np.where(np.abs(b) <= c * (1 + st * h), b / (1 + st * h), np.sign(b) * (np.abs(b) - st * h * c * (1 - tail)) / (1 + st * h * tail))
pre = fin = f40 = 0; cnt = 0
for _ in range(110):
    n = int(rng.choice([2, 2, 3])); d = int(rng.integers(1, 4)); Km = 14 if n == 2 else 8; X = rng.normal(size=(n, d)) * 10 ** rng.uniform(-1, 1, n)[:, None]; h = 10 ** rng.uniform(-1, 1, n); P = spd(d); lam = 0. if rng.random() < .5 else 10 ** rng.uniform(-3, .5)
    if lam == 0: N_ = sl.null_space(X.T); g0 = N_ @ rng.normal(size=N_.shape[1]) if N_.shape[1] else np.zeros(n); Ws = rng.normal(size=d)
    else: g0 = rng.normal(size=n) * 10 ** rng.uniform(-1, 1); Ws = -(g0 @ X) / (n * lam)
    zs = X @ Ws; D = rng.normal(size=d) * 10 ** rng.uniform(-1, 1.5); c = np.abs(X @ D) * 10 ** rng.uniform(-2, .3, n) + 1e-9; tail = rng.choice([0., 0., 1., .3], n); a_ = (h, zs, c, tail, g0); F = lambda W: np.mean(phi_(X @ W, *a_)) + lam / 2 * W @ W
    x2 = np.einsum('ij,jk,ik->i', X, P, X); L = h * x2; q = np.sqrt(L); p = .5 * (1 / n + q / q.sum()); Lam = q.mean() ** 2; fill = rng.random() < .5; r0 = dph_(X @ (Ws + D), *a_) if fill else g0 + rng.normal(size=n) * np.sqrt(h); nu = float(rng.choice([1, 1, n])); K1 = warm(n, nu); Km = 18 if n == 2 and nu > 1 else Km; st = steps(n, Lam, nu, Km)
    St = (Ws + D)[None]; Tb = r0[None]; pr = np.ones(1); B = np.zeros(d); S = 0.; ga0 = st[0] / (n * p); dP = D @ inv(P) @ D; ts = 1.5 * np.mean((g0 - r0) ** 2 / h); piP = tr(P @ (X * h[:, None]).T @ X / n) * dP
    for k in range(Km):
        v = (St - st[k] * (Tb @ X / n) @ P) @ inv(np.eye(d) + st[k] * lam * P).T; B += st[k] * (pr @ v); S += st[k]; m = B / S; gap = F(m) - F(Ws); T = (k + 1 - K1) / n; cnt += 1
        pre = max(pre, gap * 2 * S / (dP + np.sum((ga0 ** 2 * L + ga0) / h * (dph_(X @ m, *a_) - r0) ** 2)))
        if T > 0 and T * T > 48.01 / nu: fin = max(fin, gap / (16 / (T * T - 48 / nu) * (Lam * dP / n + ts / nu))); f40 = max(f40, gap / (40 * piP / (n * T * T - 48))) if fill and nu == n else f40
        nS, nT, nP = [], [], []
        for i in range(n):
            ga = st[k] / (n * p[i]); r = dph_(prox_(v @ X[i] + ga * x2[i] * Tb[:, i], ga * x2[i], *(u[i] for u in a_)), *(u[i] for u in a_)); nS.append(v + ga * (Tb[:, i] - r)[:, None] * (X[i] @ P)); t = Tb.copy(); t[:, i] = r; nT.append(t); nP.append(pr * p[i])
        St, Tb, pr = np.concatenate(nS), np.concatenate(nT), np.concatenate(nP)
line("gd-count (a) [R]: all sequences of draws, rows not quadratic, any ridge", pre <= 1 and fin <= 1 and f40 <= 1, f"{cnt} cases, exact mean: gap <= {pre:.2f} of the bound before the constants, {fin:.3f} of the final one, {f40:.3f} of 40 pi/(n T^2 - 48)")
lo = np.inf; lt = np.inf; cu = 0; la = np.inf; hi = 0; cnt = 0
for _ in range(120):                                                     # the rows of (b): every metric, every order, any own steps
    d = int(rng.integers(1, 6)); n = d + int(rng.integers(1, 30)); H, P = spd(d), spd(d); D = rng.normal(size=d) * 10 ** rng.uniform(-1, 1, d); k_ = root(H); t, U = np.linalg.eigh(k_ @ P @ k_); Bm = k_ @ U; tp = t.sum()
    nj = np.ceil((n - d) * t / tp - 1e-12).astype(int); nj = np.maximum(nj, 1); nj[0] += n - nj.sum(); gr = np.repeat(np.arange(d), nj); X = Bm[:, gr].T; h = n / nj[gr]; cu = max(cu, np.abs((X * h[:, None]).T @ X / n - H).max() / np.abs(H).max())
    x2 = np.einsum('ij,jk,ik->i', X, P, X); Lam = np.mean(np.sqrt(h * x2)) ** 2; la = min(la, Lam / ((1 - d / n) * tp)); nu = float(rng.choice([1, n])); trunc = rng.integers(0, 2); K = int(n * rng.integers(1, 40)); st = steps(n, Lam, nu, K); SK = st[:K].sum()
    if not trunc:
        while SK * t.min() < 1 and K < 4000: K *= 2; st = steps(n, Lam, nu, K); SK = st[:K].sum()
        if SK * t.min() < 1: continue
    J = t * SK >= 1; th = 1 / (2 * SK); Ws = rng.normal(size=d); zs = X @ Ws; yd = np.abs(X @ D); co = np.where(J[gr], th / t[gr], 0) * yd; dphi = lambda z: h * np.clip(z - zs, -co, co)
    val = lambda W: np.mean(np.where(np.abs(X @ W - zs) <= co, h * (X @ W - zs) ** 2 / 2, h * co * np.abs(X @ W - zs) - h * co ** 2 / 2)); W = Ws + D; tab = dphi(X @ W); jb = tab @ X / n; bd = np.sum(((Bm.T @ D) ** 2 / t)[J]) / (8 * SK); fs = []; Mv = np.zeros(d); cnt += 1
    for k in range(K):
        v = W - st[k] * P @ jb; i = int(rng.integers(n)); s_ = 10 ** rng.uniform(-2, 2) * st[k] * x2[i]; a_ = X[i] @ v - zs[i] + s_ * tab[i]; q0 = a_ / (1 + s_ * h[i]); q0 = q0 if abs(q0) <= co[i] else a_ - np.sign(a_) * s_ * h[i] * co[i]
        r = h[i] * np.clip(q0, -co[i], co[i]); W = v + s_ / x2[i] * (tab[i] - r) * (P @ X[i]); jb = jb + (r - tab[i]) * X[i] / n; tab[i] = r; Mv += st[k] * v; fs.append(val(W))
    fs.append(val(Mv / SK))
    if bd > 0: lo = min(lo, min(fs) / bd)
    if J.all() and bd > 0:
        T = K / n; lt = min(lt, min(fs) / (4 * (1 - d / n) / (1 + 8 / T) * tp * (D @ inv(P) @ D) / (n * T * T))); hi = max(hi, val(Mv / SK) / ((D @ inv(P) @ D) / (2 * SK)))
line("gd-count (b): rows for which no iterate and no average does better", lo >= 1 - 1e-7 and lt >= 1 - 1e-7 and cu < 1e-9 and la >= 1 - 1e-9 and hi <= 1 + 1e-9, f"{cnt} random (H, P, D), random order and own steps: value/(|D|^2/(8 S_K)) >= {lo:.3f}, value/(pi form) >= {lt:.3f}; curvature matrix {cu:.0e}; Lam/((1-d/n)tr PH) >= {la:.2f}; mean point/(|D|^2/(2 S_K)) up to {hi:.2f}")
# ---------------------------------------------------------------- gd-best
lo = np.inf; at = 0; ric = 0; un = 0
for _ in range(300):
    d = int(rng.integers(2, 7)); H, S = spd(d), spd(d); f = fid(H, S); Po = gm(H, S); at = max(at, abs(pi(Po, H, S) / f ** 2 - 1)); ric = max(ric, np.abs(Po @ H @ Po - S).max() / np.abs(S).max())
    for _ in range(20): lo = min(lo, pi(spd(d, 3), H, S) / f ** 2)
    E = rng.normal(size=(3, d)); un = max(un, abs(np.linalg.svd(E @ root(H), compute_uv=False).sum() / fid(H, E.T @ E) - 1))
line("gd-best (a),(b): lower bound; geometric mean attains it; P H P = S", lo >= 1 - 1e-9 and at < 1e-8 and ric < 1e-7 and un < 1e-6, f"6000 random P: pi/F^2 >= {lo:.4f}; at H^-1#S {at:.0e}; Riccati {ric:.0e}; nuclear norm {un:.0e}")
at = 0; pos = np.inf; ric = 0; lim = []
for _ in range(200):                                                     # singular pairs with rank H = rank S = rank HS: the explicit P of the proof
    d = int(rng.integers(2, 7)); r = int(rng.integers(1, d)); B = rng.normal(size=(d, r)); Cc = rng.normal(size=(d, r)); H, S = B @ B.T, Cc @ Cc.T; M = B.T @ Cc
    if np.linalg.cond(M) > 1e3: continue
    Q = M.T @ inv(root(M @ M.T)); E = Cc @ Q; N = B.T @ E; P = E @ inv(N) @ E.T + np.eye(d) - B @ inv(B.T @ B) @ B.T; ric = max(ric, np.abs(P @ H @ P - S).max() / np.abs(S).max()); e = np.linalg.eigvalsh((P + P.T) / 2); pos = min(pos, e[0]); at = max(at, abs(pi(P, H, S) / np.linalg.svd(Cc.T @ B, compute_uv=False).sum() ** 2 - 1))
line("gd-best (b): singular matrices of equal rank, rank HS the same: attained", ric < 1e-6 and pos > 0 and at < 1e-6, f"Riccati {ric:.0e}, least eigenvalue of P {pos:.1e} > 0, value {at:.0e}")
for _ in range(100):                                                     # one known error: infimum D'HD, approached, not attained
    d = int(rng.integers(2, 7)); H = spd(d); D = rng.normal(size=d); S = np.outer(D, D); v = [pi(gm(H, S + x * np.eye(d)), H, S) / (D @ H @ D) for x in (1e-1, 1e-3, 1e-5)]; dg = np.sum(np.abs(D) * np.sqrt(np.diag(H))) ** 2; lim.append((v[2], v[0] > v[1] > v[2] > 1, D @ H @ D <= dg * (1 + 1e-12) <= tr(H) * D @ D * (1 + 1e-9)))
line("gd-best (d): one error D: infimum D'HD, approached from above; order", all(a[1] and a[2] for a in lim), f"value/D'HD at delta = 1e-5: at most {max(a[0] for a in lim):.3f}, always > 1; D'HD <= diagonal <= tr H |D|^2")
lo = np.inf; at = 0
for _ in range(300):
    d = int(rng.integers(2, 7)); H, S = spd(d), spd(d); V = np.linalg.qr(rng.normal(size=(d, d)))[0]; l, s = np.diag(V.T @ H @ V), np.diag(V.T @ S @ V); b = np.sum(np.sqrt(l * s)) ** 2; at = max(at, abs(pi((V * np.sqrt(s / l)) @ V.T, H, S) / b - 1))
    for _ in range(20): lo = min(lo, pi((V * 10 ** rng.uniform(-2, 2, d)) @ V.T, H, S) / b)
line("gd-best (c): given eigenvectors: (sum sqrt(l s))^2 at p = sqrt(s/l)", lo >= 1 - 1e-9 and at < 1e-8, f"6000 random p: >= {lo:.4f}; attained {at:.0e}")
# ---------------------------------------------------------------- gd-optimal: springs in series, block by block
sm = ds = eq = mc = ch = qb = 0; fl = np.inf
for it in range(8):
    nj = rng.integers(2, 7, 3); n = int(nj.sum()); a = 10 ** rng.uniform(-1, 1); aj = a * nj / n; l = 10 ** rng.uniform(-2, 2, 3); s_ = aj ** 2 / l; M = n / nj * l; m = int(rng.choice([5, 6, 12, 48])); Mm = (m - 1) // 2; eps = .108 * a ** 2 / (n * (m + 1) ** 2); pj = np.sqrt(s_ / l)
    law = np.ones(n) / n if it % 2 else rng.dirichlet(np.ones(n)) * .9 + .1 / n; of = np.repeat(np.arange(3), nj); law = np.concatenate([np.sort(law[of == j]) for j in range(3)])      # within a block the links go through the rows in the order of the probabilities
    for j in range(3): q = law[of == j][np.arange(Mm) % nj[j]]; qb = max(qb, q.mean() * nj[j] / law[of == j].sum()); ch = max(ch, np.mean(rng.geometric(q, size=(4000, Mm)).sum(1) <= Mm / (4 * q.mean())))
    eq = max(eq, np.abs(M * pj / a - 1).max(), abs((s_ / pj).sum() / a - 1)); rowsj = []; Bm = np.zeros((m, m)); xis = np.sqrt(3) / 2 * np.sqrt(s_) * M / (m + 1) ** 1.5
    for r in range(m - 1): Bm[r, m - 2 - r], Bm[r, m - 1 - r] = -1, 1
    Bm[m - 1, 0] = 1
    for j in range(3):
        xs = 2 * xis[j] / M[j] * np.arange(1, m + 1); ds = max(ds, xs @ xs / s_[j])
        for i in range(nj[j]): Bi = Bm[np.arange(m) % nj[j] == i]; A = M[j] / 2 * Bi.T @ Bi; sm = max(sm, np.linalg.eigvalsh(A)[-1] / M[j]); rowsj.append((j, A, xis[j] * (i == 0) * np.eye(m)[-1]))
    fval = lambda W: sum(W[j] @ A @ W[j] / 2 - b @ W[j] for j, A, b in rowsj) / n; fs = fval(np.array([2 * xis[j] / M[j] * np.arange(1, m + 1) for j in range(3)])); N = n * Mm // 8; val = []
    for sd in range(12):                                                 # the relaxed row method in the metric sqrt(s/l), table filled at 0, then N = n M/8 visits; best point of the run (a stronger test than the last average)
        W = np.zeros((3, m)); G = [-b for j, A, b in rowsj]; gb = np.zeros((3, m)); best = fval(W); u = .25; Av = np.zeros((3, m)); Sv = 0
        for (j, A, b), g in zip(rowsj, G): gb[j] += g / n
        for k in range(N):
            et = u / (2 * a); v = W - et * pj[:, None] * gb; i = int(rng.choice(n, p=law)); ga = et / (n * law[i]); j, A, b = rowsj[i]; z = v[j] + 2 * ga * pj[j] * G[i]; w_ = np.linalg.solve(np.eye(m) + 2 * ga * pj[j] * A, z + 2 * ga * pj[j] * b); gn = A @ w_ - b; W = v.copy(); W[j] = v[j] + ga * pj[j] * (G[i] - gn); gb[j] += (gn - G[i]) / n; G[i] = gn; Av += et * v; Sv += et; u += min(u / 2, .125) / n
            best = min(best, fval(W), fval(Av / Sv))
        val.append(best - fs)
    fl = min(fl, np.mean(val) / eps); mc = max(mc, N / n)
ys = np.logspace(np.log10(6), 4, 20001); mm = np.floor(ys) - 1; cst = np.min(np.floor((mm - 1) / 2) / 8 / (3.1 * ys) * 150); cs2 = np.min(.108 * (3.1 * ys) ** 2 / (mm + 1) ** 2)
line("gd-optimal: springs in blocks: constants, geometric times, value", sm <= 1 + 1e-9 and ds <= 1 and eq < 1e-9 and fl >= 1 and ch <= .42 and qb <= 1 + 1e-9 and cst >= 1 and cs2 >= 1, f"smoothness/M_j <= {sm:.3f}, distance^2/s_j <= {ds:.3f}, constant a to {eq:.0e}; P(sum of geometric times <= M/(4q)) <= {ch:.2f} (.42), mean q n_j/P_j <= {qb:.2f}; relaxed row method, any law, best point of at most {mc:.1f} passes: mean value/eps >= {fl:.1f}; constants 150: {cst:.2f}, 3.1: {cs2:.2f} (>= 1)")
# ---------------------------------------------------------------- gd-loss
hi = 0; sec = 0
for _ in range(2000):
    d = int(rng.integers(2, 6)); H, S = spd(d), spd(d); Po = gm(H, S); P = spd(d, 3); t = sl.eigvalsh(P, Po); r = np.sqrt(pi(P, H, S)) / fid(H, S); hi = max(hi, r / np.cosh(np.log(t[-1] / t[0]) / 2))
    G = rng.normal(size=(d, d)); G = .02 * (G + G.T); k = root(Po); P = k @ sl.expm(G) @ k; e, U = np.linalg.eigh(G); m = np.diag(U.T @ k @ H @ k @ U); m = m / m.sum(); sec = max(sec, abs(np.log(pi(P, H, S) / fid(H, S) ** 2) - (m @ e ** 2 - (m @ e) ** 2)) / np.abs(e).max() ** 4)
ex = max(abs(np.sqrt(pi(np.diag([1, t]), np.eye(2), np.eye(2))) / 2 / np.cosh(np.log(t) / 2) - 1) for t in (2., 10., 1e4))
line("gd-loss (a): sqrt(pi)/F <= cosh(ln(tau)/2), sharp; second order", hi <= 1 + 1e-9 and ex < 1e-9 and sec < 1, f"2000 random P: ratio to the bound <= {hi:.4f}; two equal weights: equality to {ex:.0e}; ln(pi/F^2) - Var ln t = O(4): {sec:.2f}")
hi = 0
for _ in range(3000):
    d = int(rng.integers(2, 30)); l = 10 ** rng.uniform(0, 4, d); q = rng.uniform(-1, 1); a1 = rng.uniform(-.2, 1.2); s = l ** -q; r = np.sqrt((l ** (1 - a1)).sum() * (l ** a1 * s).sum()) / np.sqrt(l * s).sum(); hi = max(hi, r / np.cosh(.5 * abs(a1 - (1 + q) / 2) * np.log(l.max() / l.min())))
kap = 1e4; wo = []
for a1 in (0, .25, .4, .5, .6, .75, 1):
    b = 0
    for q in (-1., 1.):
        for x in np.logspace(-6, 6, 241): N = np.array([1, x]); l = np.array([1, kap]); s = l ** -q; b = max(b, np.sqrt((N * l ** (1 - a1)).sum() * (N * l ** a1 * s).sum()) / (N * np.sqrt(l * s)).sum())
    wo.append(b)
line("gd-loss (b),(c): powers of H; one half has the least worst loss", hi <= 1 + 1e-9 and int(np.argmin(wo)) == 3 and abs(wo[3] / np.cosh(.25 * np.log(kap)) - 1) < 1e-3, f"ratio to the bound <= {hi:.4f}; worst loss for a = 0, .25, .4, .5, .6, .75, 1 at condition 1e4: " + " ".join(f"{x:.2f}" for x in wo))
kap = 1e3; ok = True; inf_ = []
for q1, q2 in ((-1., 1.), (0., 2.), (-.5, .5), (0., 1.)):                 # the safest power is the centre of the interval of q
    al = np.arange(0, 1.501, .125); wo = [max(np.sqrt((N * l ** (1 - x)).sum() * (N * l ** (x - q)).sum()) / (N * l ** ((1 - q) / 2)).sum() for q in np.linspace(q1, q2, 9) for y in np.logspace(-5, 5, 201) for l, N in ((np.array([1, kap]), np.array([1, y])),)) for x in al]
    j = int(np.argmin(wo)); ok &= abs(al[j] - (2 + q1 + q2) / 4) < 1e-9 and abs(wo[j] / np.cosh((q2 - q1) / 8 * np.log(kap)) - 1) < 1e-3; inf_.append(f"[{q1:g},{q2:g}]: {al[j]:g} ({wo[j]:.2f})")
line("gd-loss (c) [R]: S ~ H^-q, q in an interval: the centre is the safest power", ok, "condition 1e3, best of the powers 0, 1/8, ..., 3/2 (its worst loss) " + ", ".join(inf_))
# ---------------------------------------------------------------- gd-spread
e1 = e2 = e3 = 0
for _ in range(200):
    n, d = int(rng.integers(3, 12)), int(rng.integers(2, 8)); X = rng.normal(size=(n, d)) * 10 ** rng.uniform(-1, 1, d); H = X.T @ X / n; s, sg = 10 ** rng.uniform(-1, 1, 2); lam = sg ** 2 / (n * s ** 2); A = inv(H + lam * np.eye(d)); B = np.hstack([s * A @ H, sg * A @ X.T / n]); S = B @ B.T
    P = fun(H, lambda x: (x + lam) ** -.5); e1 = max(e1, np.abs(P @ H @ P * s ** 2 - S).max() / np.abs(S).max()); e2 = max(e2, abs(np.sqrt(pi(P, H, S)) / (s * tr(H @ P)) - 1))
    H, U = spd(d), spd(d); P = U @ inv(root(U @ H @ U)) @ U; e3 = max(e3, abs(np.sqrt(pi(P, H, U @ U)) / fid(H, U @ U) - 1), np.abs(P @ H @ P - U @ U).max() / np.abs(U @ U).max())
line("gd-spread (a): spread U^2: the best metric is U (U H U)^-1/2 U", e3 < 1e-7, f"200 random (H, U): P H P = U^2 and value F to {e3:.0e}")
line("gd-spread (b): ridge sigma^2/(n s^2): best metric exactly (H+lam)^-1/2", e1 < 1e-7 and e2 < 1e-7, f"P H P = S/s^2 to {e1:.0e} (H singular when d > n), value s tr H(H+lam)^-1/2 to {e2:.0e}")
e4 = 0
for _ in range(100):                                                     # [R] the noises must be centred: with a mean equal to sigma the metric is no longer the best
    n, d = int(rng.integers(4, 9)), int(rng.integers(2, 4)); X = rng.normal(size=(n, d)); H = X.T @ X / n; s, sg = 10 ** rng.uniform(-.5, .5, 2); lam = sg ** 2 / (n * s ** 2); A = inv(H + lam * np.eye(d)); xb = X.mean(0); S = A @ (s ** 2 * H @ H + sg ** 2 / n * H + sg ** 2 * np.outer(xb, xb)) @ A; e4 = max(e4, np.sqrt(pi(fun(H, lambda x: (x + lam) ** -.5), H, S)) / fid(H, S) - 1)
one = []; wst = []
for d, kp in ((10, 1e4), (100, 1e4), (300, 1e6)):                        # [R] one solution D ~ N(0, I): loss of H^-1/2 against the infimum D'HD, and against the best metric with the eigenvectors of H
    l = np.logspace(0, np.log10(kp), d); D2 = rng.normal(size=(2000, d)) ** 2; v = np.sqrt(np.sqrt(l).sum() * (D2 @ np.sqrt(l))); one.append((np.median(v / np.sqrt(D2 @ l)), np.median(v / (np.sqrt(D2) @ np.sqrt(l)))))
for l in (1 / np.arange(1, 101.), 1 / np.arange(1, 101.) ** 2, np.logspace(0, -4, 100)): wst.append([np.sqrt((l ** (1 - x)).sum() * (l ** x).max() / l.sum()) for x in (.5, 1)])      # [R] worst error of the unit ball, against P = I
wst = np.array(wst); line("gd-spread, limits [R]: noise with a mean; one solution; worst error of a ball", min(o[0] for o in one) > 1 and wst.min() > 1, f"noise of mean sigma: (H+lam)^-1/2 loses up to {100 * e4:.0f} %; one solution, d = 10, 100, 300: H^-1/2 costs {one[0][0]:.1f}, {one[1][0]:.1f}, {one[2][0]:.1f} x the infimum, {one[0][1]:.2f}, {one[1][1]:.2f}, {one[2][1]:.2f} x the best with the same eigenvectors (medians); worst error: power -1/2 costs {wst[:, 0].min():.1f}-{wst[:, 0].max():.1f} x no metric, -1 {wst[:, 1].min():.1f}-{wst[:, 1].max():.1f}")
wm = 0; eq = 0; wd = np.inf; cl = 0; ot = 0
for _ in range(1500):                                                    # the metric proposed for the final rules, H^-1 # U^2, when the solution is uneven in the units U
    d = int(rng.integers(1, 7)); H = spd(d, 6); U = spd(d, 2); U2 = U @ U; k = inv(U); E = np.linalg.qr(rng.normal(size=(d, d)))[0]; S = U @ (E * 10 ** (rng.uniform(0, 1.5) * rng.uniform(-1, 1, d))) @ E.T @ U; P = U @ inv(root(U @ H @ U)) @ U
    e = np.linalg.eigvalsh(k @ S @ k); b = fid(H, S) * np.cosh(np.log(e[-1] / e[0]) / 4); wm = max(wm, np.sqrt(pi(P, H, S)) / b); eq = max(eq, abs(P @ H @ P - U2).max() / abs(U2).max(), abs(P - gm(H, U2)).max() / abs(P).max()); ot = max(ot, np.sqrt(pi(U2, H, S)) / b, np.sqrt(pi(inv(H), H, S)) / b)
    for _ in range(3): Q = spd(d, 3); wd = min(wd, tr(Q @ H) * np.linalg.eigvalsh(U @ inv(Q) @ U)[-1] / tr(U2 @ H))
for sg in (4., 1e2, 1e4): H = np.diag([1., 1 / sg]); S = np.diag([1., sg]); cl = max(cl, abs(np.sqrt(pi(gm(H, np.eye(2)), H, S)) / fid(H, S) / np.cosh(np.log(sg) / 4) - 1))
line("gd-spread (c): H^-1 # U^2 loses at most cosh(ln(sigma)/4), whatever H", wm <= 1 + 1e-9 and cl < 1e-9 and wd >= 1 - 1e-9, f"1500 random (H, U, S): ratio to the bound <= {wm:.4f}, attained for d = 2 to {cl:.0e}; U^2 or H^-1 in its place: up to {ot:.1f}; worst error in the ellipsoid: U^2 best, >= {wd:.4f}")
# ---------------------------------------------------------------- gd-ridge
la = lc = np.inf; fo = 0; lmin = lambda A: np.linalg.eigvalsh((A + A.T) / 2)[0]
for _ in range(60):
    d = int(rng.integers(2, 6)); H = spd(d); lam = 10 ** rng.uniform(-2, 1); U = np.linalg.eigh(H)[1]; l = np.linalg.eigvalsh(H); s = 10 ** rng.uniform(-1, 1, d); S = (U * s) @ U.T; c = 10 ** rng.uniform(-2, 2)
    J = lambda P: tr(P @ H) * (tr(inv(P) @ S) + c / lmin(P)); g = lambda r: (lambda p: (l @ p) * ((s / p).sum() + c / p.min()))(np.maximum(1, r * np.sqrt(s / l))); q = np.sqrt(s / l); h = lambda x: (lambda p: 2 * x + np.log((s / p).sum() + c) - np.log(l @ p))(np.maximum(1, np.exp(x) * q)); r = np.exp(brentq(h, -30, 30, xtol=1e-13)); b = g(r); p = np.maximum(1, r * np.sqrt(s / l))
    fo = max(fo, 1 - min(g(x) for x in np.logspace(-4, 4, 400)) / b)     # no other rho is better
    for _ in range(100):
        P = spd(d, 3); k = root(P); la = min(la, tr(P @ H) / lmin(P) / tr(H)); lc = min(lc, J(P) / b); G = rng.normal(size=(d, d)); G = 10 ** rng.uniform(-3, 0) * (G + G.T); k = root((U * p) @ U.T); lc = min(lc, J(k @ sl.expm(G) @ k) / b)
line("gd-ridge (a): tr(PH)/lmin(P) >= tr H, the value of P = I", la >= 1 - 1e-9, f"6000 random P: ratio >= {la:.3f}")
line("gd-ridge (b): the trade-off: a floor under the geometric mean", lc >= 1 - 1e-9 and fo < 1e-9, f"12000 random P, also not commuting: J/J(floor) >= {lc:.6f}; rho^2 = tr(PH)/(tr P^-1 S + c/m); other rho gain {fo:.0e}")
w = 0; lr = np.inf
for _ in range(300):                                                     # [R] rows of unequal L_i, best visits and steps of gs-visits (e): exponent per pass 2n/sum(1 + sqrt(1 + L_i/(n mu))), mu = lam lmin(P)
    d = int(rng.integers(2, 5)); n = 12; X = rng.normal(size=(n, d)) * 10 ** rng.uniform(-1, 1, d); h = 10 ** rng.uniform(-1, 1, n); lam = 10 ** rng.uniform(-3, 0); P = spd(d, 3); Lr = lambda P: h * np.einsum('ij,jk,ik->i', X, P, X) / lmin(P); e = lambda P: 2 * n / np.sum(1 + np.sqrt(1 + Lr(P) / (n * lam))); w = max(w, e(P) / e(np.eye(d))); lr = min(lr, (Lr(P) / Lr(np.eye(d))).min())
line("gd-ridge (a) [R]: rows of any L_i: no metric is better than P = I", w <= 1 + 1e-9 and lr >= 1 - 1e-9, f"300 problems: exponent(P)/exponent(I) <= {w:.3f}, L_i(P)/(lmin(P) L_i(I)) >= {lr:.3f}")
res = []
for it in range(30):                                                     # [R] heavy rows: the count available for the mean value has max L_i in place of the mean: the geometric mean is then not the best metric
    n, d = 60, 4; X = rng.standard_t(2.5, size=(n, d)) * 10 ** rng.uniform(-.5, .5, d); J = lambda P: np.einsum('ij,jk,ik->i', X, P, X).max() * tr(inv(P)); Pb = fun(X.T @ X / n, lambda x: x ** -.5); j0 = b = J(Pb)
    for _ in range(1500):
        G = rng.normal(size=(d, d)) * 10 ** rng.uniform(-2.5, -.3); e_, V = np.linalg.eigh(G + G.T); k = root(Pb); Q = k @ ((V * np.exp(e_)) @ V.T) @ k; j = J(Q)
        if j < b: b, Pb = j, Q
    res.append(np.sqrt(j0 / b))
line("max L_i in place of the mean, heavy rows [R]: H^-1#S is not the minimizer", min(res) >= 1, f"30 problems: sqrt(max L_i tr P^-1 S) of H^-1#S over the best found: median {np.median(res):.2f}, at most {max(res):.2f}")
# ---------------------------------------------------------------- gd-inverse
hi = 0; fac = []; gr = np.inf
for tr_ in range(12):
    n, d = 40, int(rng.integers(2, 60)); X = rng.normal(size=(n, d)) * 10 ** rng.uniform(-2, 2, d) * 10 ** rng.uniform(-1, 1, n)[:, None]; h = 10 ** rng.uniform(-1, 1, n); lam = 10 ** rng.uniform(-6, 0); H = (X * h[:, None]).T @ X / n; P = inv(H + lam * np.eye(d)); k = root(P)
    Qr = np.linalg.qr(np.vstack([X * np.sqrt(h / n)[:, None], np.sqrt(lam) * np.eye(d)]))[0]; Gr = Qr[n:].T @ Qr[n:]    # by orthogonal factors: through the inverse, condition numbers up to 1e12 give errors of 1e-4
    for i in range(n): hi = max(hi, np.linalg.eigvalsh(n * np.outer(Qr[i], Qr[i]) + Gr)[-1] / n)
    # one cycle of the relaxed method (beta = 2, L = n, u_0 = 1/4), ridge in the rows, in error coordinates e = P^-1/2 (W - W*): row i has the matrix A_i = k (h x x' + lam) k
    R = k @ (X * np.sqrt(h)[:, None]).T; Lm = lam * P; Z = rng.normal(size=d); f0 = Z @ Z / 2; val = []
    for sd in range(4):
        e = Z.copy(); g = np.array([R[:, i] * (R[:, i] @ e) + Lm @ e for i in range(n)]); gb = g.mean(0); u = .25; Bv = np.zeros(d); Sv = 0.
        for kk in range(32 * n):
            et = u / (2 * n); v = e - et * gb; i = rng.integers(n); z = v + 2 * et * g[i]; M = np.eye(d) + 2 * et * Lm; q = np.linalg.solve(M, np.column_stack([z, R[:, i]])) if kk % n == 0 or d < 12 else sl.solve(M, np.column_stack([z, R[:, i]]), assume_a='pos'); w_ = q[:, 0] - q[:, 1] * (2 * et * (R[:, i] @ q[:, 0]) / (1 + 2 * et * (R[:, i] @ q[:, 1])))
            gn = R[:, i] * (R[:, i] @ w_) + Lm @ w_; e = v + et * (g[i] - gn); gb = gb + (gn - g[i]) / n; g[i] = gn; Bv += et * v; Sv += et; u += min(u / 2, .125) / n
        m = Bv / Sv; val.append(m @ m / 2 / f0)
    fac.append(np.mean(val))
fg = []; sm = 0; en = []; Tl = []
for tr_ in range(10):                                                    # the same cycle in any metric: random P and powers -a, L = the largest smoothness met, mu = lmin(P^1/2 (H+lam) P^1/2), T = the length of the statement
    n, d = int(rng.integers(5, 14)), int(rng.integers(2, 6)); X = rng.normal(size=(n, d)) * 10 ** rng.uniform(-.7, .7, d); h = 10 ** rng.uniform(-.5, .5, n); lam = 10 ** rng.uniform(-2, 0); Hb = (X * h[:, None]).T @ X / n + lam * np.eye(d)
    a = [None, 0, .5, .75, 1][tr_ % 5]; P = spd(d, 1.5) if a is None else fun(Hb, lambda e: e ** -a); k = root(P); A = np.array([k @ (h[i] * np.outer(X[i], X[i]) + lam * np.eye(d)) @ k for i in range(n)]); M = k @ Hb @ k; em = np.linalg.eigvalsh(M); L = max(np.linalg.eigvalsh(B)[-1] for B in A)
    sm = max(sm, L / (n * em[-1])); T = int(np.ceil(max(32, np.sqrt(90 + 288 * L / (n * em[0]))))); Tl.append(T); Z = rng.normal(size=d) @ inv(k) if tr_ % 2 else np.linalg.eigh(M)[1][:, 0]; f0 = Z @ M @ Z; val = []      # start: random, or along the slowest direction
    for sd in range(4):
        e = Z.copy(); g = A @ e; gb = g.mean(0); u = .25; Bv = np.zeros(d); Sv = 0.
        for i in rng.integers(n, size=T * n):
            et = u / (2 * L); v = e - et * gb; w_ = np.linalg.solve(np.eye(d) + 2 * et * A[i], v + 2 * et * g[i]); gn = A[i] @ w_; e = v + et * (g[i] - gn); gb = gb + (gn - g[i]) / n; g[i] = gn; Bv += et * v; Sv += et; u += min(u / 2, .125) / n
        m = Bv / Sv; val.append(m @ M @ m / f0)
    fg.append(np.mean(val)); en.append(et * np.sqrt(n * em[0] * L))
line("gd-inverse: any metric: a cycle of the length asked at least halves", max(fg) <= .5 and sm <= 1 + 1e-9, f"10 problems, P random or a power: {min(Tl)} to {max(Tl)} passes, mean factor <= {max(fg):.1e}; L <= {sm:.2f} n lmax; last drift step x sqrt(n mu L) from {min(en):.2f} to {max(en):.2f}")
gi = np.inf
for _ in range(400):                                                     # [R] for given rows the inverse has the least L/(n mu)
    n, d = int(rng.integers(2, 14)), int(rng.integers(1, 6)); X = rng.normal(size=(n, d)) * 10 ** rng.uniform(-1, 1, d); h = 10 ** rng.uniform(-1, 1, n); lam = 10 ** rng.uniform(-2, 0); Hb = (X * h[:, None]).T @ X / n + lam * np.eye(d)
    rt = lambda P: (lambda k: max(np.linalg.eigvalsh(k @ (h[i] * np.outer(X[i], X[i]) + lam * np.eye(d)) @ k)[-1] for i in range(n)) / np.linalg.eigvalsh(k @ Hb @ k)[0])(root(P)); gi = min(gi, rt(spd(d)) / rt(inv(Hb)))
line("gd-inverse (a) [R]: for any given rows the inverse has the least L/(n mu)", gi >= 1 - 1e-7, f"400 problems, random P: ratio >= {gi:.3f}")
# the lower bound (b): staircase g with slopes 0 and 1 at every scale, m s <= g(s) <= 2 m s/(1 + m)
def g_(s, m): a = np.abs(s); e = 2. ** np.floor(np.log2(np.maximum(a, 1e-300))); return np.sign(s) * (m * e + np.minimum(a - e, m * e))
def psi_(s, m): a = np.abs(s); e = 2. ** np.floor(np.log2(np.maximum(a, 1e-300))); x = np.minimum(a - e, m * e); return e * e * (2 * m - m * m / 2) / 3 + m * e * (a - e) + x * x / 2 + m * e * (a - e - x)
def pg_(z, c, m):                                                        # s + c g(s) = z
    if z == 0: return 0.
    y = abs(z); e = 2. ** np.floor(np.log2(y / (1 + c * m))); e = e / 2 if e * (1 + c * m) > y else 2 * e if 2 * e * (1 + c * m) <= y else e; s = (y + c * e * (1 - m)) / (1 + c); return np.sign(z) * (s if s <= e * (1 + m) else y - 2 * c * m * e)
ls = sh = bd = lq = np.inf; Lr = rs = cu = at = 0; Tl = []; cnt = 0
for it in range(80):                                                     # chains of 2 to 8 cycles, lengths at most T_b, any order, any own steps, each start any average (here: of the method, or the lowest point met)
    d = int(rng.integers(1, 6)); n = d + int(rng.integers(1, 30)); H = spd(d); P = inv(H) if it % 3 == 0 else spd(d); k_ = root(H); t, U = np.linalg.eigh(k_ @ P @ k_); Bm = k_ @ U; tp = t.sum(); bd = min(bd, tp / (d * t[0])); at = max(at, abs(tp / (d * t[0]) - 1)) if it % 3 == 0 else at
    nj = np.maximum(np.ceil((n - d) * t / tp - 1e-12).astype(int), 1); nj[0] += n - nj.sum(); gr = np.repeat(np.arange(d), nj); X = Bm[:, gr].T; h = n / nj[gr]; cu = max(cu, np.abs((X * h[:, None]).T @ X / n - H).max() / np.abs(H).max()); one_ = gr == 0; m = 10 ** rng.uniform(-3, 0)
    x2 = np.einsum('ij,jk,ik->i', X, P, X); L = (h * x2).max(); Lr = max(Lr, L * (1 - d / n) / tp); lq = min(lq, L / tp); mu = m * t[0]; D = np.linalg.solve(k_, U[:, 0]); Ws = np.zeros(d); F = lambda W: np.mean(h * np.where(one_, psi_(X @ W, m), (X @ W) ** 2 / 2))
    for _ in range(20): E = rng.normal(size=d) * 10 ** rng.uniform(-3, 3) * rng.integers(0, 2) + D * 10 ** rng.uniform(-3, 1); sh = min(sh, 2 * F(E) / (E @ H @ E) / m); v_ = 10 ** rng.uniform(-3, 3); rs = max(rs, g_(v_, m) / v_ * (1 + m) / (2 * m), m * v_ / g_(v_, m))
    Tb = np.sqrt(4 + 8 * (1 + m) * L / (n * mu)) - 2
    if n * Tb < 1 or n * Tb > 1200: continue
    Z = D.copy(); F0 = F(Z); tot = 0; Tl.append(Tb); cnt += 1
    for cy in range(int(rng.integers(2, 9))):
        K = int(n * Tb) if cy % 2 == 0 else int(rng.integers(1, int(n * Tb) + 1)); eta = (1 / 4 + np.arange(K) / (8 * n)) / (2 * L); W = Z.copy(); dp = lambda z: h * np.where(one_, g_(z, m), z); tab = dp(X @ W); jb = tab @ X / n; Mv = 0; low = W; fl_ = np.inf; tot += K / n
        for k in range(K):
            v = W - eta[k] * P @ jb; i = int(rng.integers(n)); own = 10 ** rng.uniform(-2, 2) * eta[k]; c = own * x2[i]; q = X[i] @ v + c * tab[i]; z = pg_(q, c * h[i], m) if one_[i] else q / (1 + c * h[i]); r = h[i] * (float(g_(z, m)) if one_[i] else z); W = v + own * (tab[i] - r) * (P @ X[i]); jb = jb + (r - tab[i]) * X[i] / n; tab[i] = r; Mv = Mv + eta[k] * v
            if k % 5 == 0 or k == K - 1: f_ = F(v); low, fl_ = (v, f_) if f_ < fl_ else (low, fl_)
        Z = low if cy % 3 == 1 else Mv / eta.sum(); ls = min(ls, min(fl_, F(Z)) / F0 / ((1 + m) / 2 * 4 ** (-tot / Tb)))
line("gd-inverse (b): cycles of at most T_b passes: T_b/2 passes per halving for ever", ls >= 1 - 1e-7 and sh >= 1 - 1e-9 and rs <= 1 + 1e-9 and at < 1e-8 and cu < 1e-8 and Lr <= 1 + 1e-9 and lq >= 1 - 1e-9 and bd >= 1 - 1e-9,
     f"{cnt} chains of 2 to 8 cycles, T_b {min(Tl):.1f} to {max(Tl):.0f}: gap/((1+m)/2 4^(-N/T_b) gap_0) >= {ls:.3f}; share/m >= {sh:.3f} for all W; tr(PH) <= L <= tr(PH)/(1-d/n): {lq:.2f}, {Lr:.2f}; tr(PH)/(d lmin) >= {bd:.3f}, equality for H^-1 to {at:.0e}")
lon = []
for m in (.1, .03, .01):                                                 # longer cycles, the method itself (beta = 2, average with the weights eta): not proved
    n, nj, L = 12, 3, 4.; x = L / (n * m); Tb = np.sqrt(4 + 8 * (1 + m) * x) - 2
    for A in (1, 2, 4, 6, 8, 12, 24):
        T = max(1, round(A * Tb)); u = 1.; tot = 0
        while psi_(u, m) / psi_(1., m) > 1e-9 and tot < 4000:
            th = np.full(nj, float(g_(u, m))); w = u; uu = .25; B = S = 0
            for i in rng.integers(n, size=T * n):
                et = uu / (2 * L); w = w - et * th.mean(); B += et * w; S += et; uu += min(uu / 2, .125) / n
                if i < nj: s_ = pg_(w + 2 * et * L * th[i], 2 * et * L, m); r = float(g_(s_, m)); w += et * L * (th[i] - r); th[i] = r
            u = B / S; tot += T
        lon.append((tot / np.log2(psi_(1., m) / psi_(u, m)) / np.sqrt(x), A, m))
line("gd-inverse, cycles of any length on the rows of (b) (numerical only)", min(lon)[0] > 1, f"T from T_b to 24 T_b, m = .1, .03, .01, down to 1e-9 of the gap: passes per halving / sqrt(L/(n mu)) between {min(lon)[0]:.1f} (T = {min(lon)[1]} T_b) and {max(lon)[0]:.1f}")
nq = 0; T_ = []
for it in range(12):                                                     # [R] (a) on these rows, which are not quadratic: cycles of the length asked
    d = int(rng.integers(1, 4)); n = d + int(rng.integers(2, 8)); H = spd(d, 1); P = inv(H) if it % 2 else spd(d, 1); m = 10 ** rng.uniform(-1.7, 0); k_ = root(H); t, U = np.linalg.eigh(k_ @ P @ k_); Bm = k_ @ U; nj = np.maximum(np.ceil((n - d) * t / t.sum() - 1e-12).astype(int), 1); nj[0] += n - nj.sum(); gr = np.repeat(np.arange(d), nj); X = Bm[:, gr].T; h = n / nj[gr]; one_ = gr == 0
    x2 = np.einsum('ij,jk,ik->i', X, P, X); L = (h * x2).max(); T = int(np.ceil(max(32, np.sqrt(90 + 288 * L / (n * m * t[0])))))
    if T * n > 1500: continue
    Z = np.linalg.solve(k_, U[:, 0]) * rng.uniform(.5, 2) + (it % 4 == 0) * rng.normal(size=d); F = lambda W: np.mean(h * np.where(one_, psi_(X @ W, m), (X @ W) ** 2 / 2)); T_.append(T); val = []
    for sd in range(4):
        W = Z.copy(); tab = h * np.where(one_, g_(X @ W, m), X @ W); jb = tab @ X / n; u = .25; Bv = 0; S = 0
        for i in rng.integers(n, size=T * n): et = u / (2 * L); v = W - et * P @ jb; c = 2 * et * x2[i]; q = X[i] @ v + c * tab[i]; r = h[i] * (float(g_(pg_(q, c * h[i], m), m)) if one_[i] else q / (1 + c * h[i])); W = v + et * (tab[i] - r) * (P @ X[i]); jb = jb + (r - tab[i]) * X[i] / n; tab[i] = r; Bv = Bv + et * v; S += et; u += min(u / 2, .125) / n
        val.append(F(Bv / S) / F(Z))
    nq = max(nq, np.mean(val))
line("gd-inverse (a) [R]: rows that are not quadratic, m < 1", nq <= .5 and len(T_) > 4, f"{len(T_)} problems of {min(T_)} to {max(T_)} passes: mean factor <= {nq:.3f} (1/2 claimed)")
line("gd-inverse: in the metric (H+lam)^-1 every row is n-smooth", hi <= 1 + 1e-7, f"largest smoothness/n {hi:.4f} on 12 problems (d from 2 to 60, scales over 4 decades)")
line("gd-inverse: one cycle of 32 passes at least halves the value (m = 1)", max(fac) <= .5, f"mean factor per cycle between {min(fac):.1e} and {max(fac):.1e} (1/2 claimed)")
print("ALL OK" if not bad else f"{bad} FAILED")
