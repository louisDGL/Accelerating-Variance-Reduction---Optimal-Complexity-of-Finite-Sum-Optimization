"""Note T9, part A: speed of the visit-weighted table estimator on quadratics when the second moment is exact.  Written from the statements of the note.
Coordinates in which the second moment is the identity: rows M_i >= 0 with mean I, r = |(1/n^2) sum M_i^2|, step per pass c, N blocks of b rows.
  id     splitting of the estimator (Lemma 1), closed form of the response R = d phi / d sigma, constants C, Lambda_1, c_0, variance formula (Lemma 3) by enumeration
  small  factor of E|x|^2 per pass near c_0 and beyond, rows Gaussian: simulation, closed 3 x 3 recursion, law sqrt(C Lambda_1 r)
  large  long steps: simulation against nr/(nr+b-1) (-1 - (2/k) log(1 - k/2)), k = (c/N)(nr+b-1)/b, and the largest stable step
  second the second optimum (c of order r^(-2/5)) and the largest stable c r, from the closed recursion
  heavy  rows of unequal weight: r_1 = tr R / D, r_* = spectral radius of S -> (1/n^2) sum M_i S M_i, r_o = the same without a row's effect on itself, largest leverage
  one    a direction in which one row carries the share w of the curvature: exact second moment over the position of the row, and direct simulation
  expo   exponent p < 1: curvatures h in the metric spread over a factor 10 or 100; long steps against tr(V P)
  mean   the same estimator when one mean curvature is stored for all rows (drift at the present point)
Usage: python3 t9_rate.py --part id,small,large,second,heavy,one,expo,mean [--seeds 8] [--workers W]"""
import argparse, itertools, math, os, time
import numpy as np
from multiprocessing import Pool
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar
from scipy.special import dawsn

np.seterr(all="ignore")
def q(c): x = np.sqrt(np.asarray(c, float) / 2); return 1 - 2 * x * dawsn(x)
def F2(x): return 2 * ((2 * x * x - 1) * dawsn(x) - x)                                  # second derivative of Dawson's integral
def phi_c(c, z, s=1.0): return 1 - c * s * quad(lambda u: math.exp(c * (u * u - s * s) / 2), z, s, epsabs=1e-13)[0]
def R_c(c, z, s): return -c * s + c * (c * s * s - 1) * quad(lambda u: math.exp(c * (u * u - s * s) / 2), z, s, epsabs=1e-13)[0]
def C_of(c): return quad(lambda z: phi_c(c, z) ** 2, 0, 1, epsabs=1e-10)[0]
def L1_of(c): x0 = math.sqrt(c / 2); return x0 * quad(lambda x: F2(x) ** 2, 0, x0, epsabs=1e-13)[0] - (1 - q(c)) ** 2
def rho_large(k, nr=np.inf, b=1): return (1.0 if nr == np.inf else nr / (nr + b - 1)) * (-1 - 2 / k * math.log(1 - k / 2)) if k < 2 else math.inf


def disc(c, N, kind="visit"):
    """phi_k (k = 0..N) and R_kj = N x response at k to xi_j, of the discrete recursion."""
    phi = np.ones(N + 1); R = np.zeros((N + 1, N)); sp = 0.0; sR = np.zeros(N)
    for k in range(N):
        z = 1 - k / N; w = z if kind == "visit" else 1.0; mem = 1.0 if kind == "visit" else 0.0
        gR = mem * sR / N + w * R[k]; gR[:k] += 1.0; gR[k] += z * N
        phi[k + 1] = phi[k] - c / N * (mem * sp / N + w * phi[k]); R[k + 1] = R[k] - c / N * gR
        sp += phi[k]; sR = sR + R[k]
    return phi, R


def closed(c, r, N=160, kind="visit"):
    """spectral radius of the closed recursion (E, M, X) -> (E, M, X): curvature of a row independent of the points where it is read."""
    phi, R = disc(c, N, kind)
    if not np.isfinite(R).all() or np.abs(R).max() > 1e8: return math.inf
    T = np.zeros((3, 3))
    for col in range(3):
        E, M, X = np.eye(3)[col]; P = np.zeros((N + 1, N + 1)); v = np.zeros(N); P[0, 0] = E
        for k in range(N + 1):
            if k:
                a = R[k, :k] / N; RL = R[:k + 1, :k] / N; ph = phi[:k]
                cov = (RL * (a * v[:k])).sum(1) * N - RL @ (P[:k, :k] @ a) + X * ((RL @ ph) * a.sum() + (a @ ph) * RL.sum(1)) - M * a.sum() * RL.sum(1)
                P[k, :k + 1] = phi[k] * phi[:k + 1] * E + r * cov; P[:k + 1, k] = P[k, :k + 1]
            if k < N: v[k] = P[k, k] + M - 2 * phi[k] * X
        T[:, col] = P[N, N], np.diag(P)[:N].mean(), P[N, :N].mean()
    return np.abs(np.linalg.eigvals(T)).max()


def rows(kind, n, D, rng):
    g = rng.standard_normal((n, D))
    if kind.startswith("logn"): g *= np.exp(float(kind[4:]) * rng.standard_normal(n) / 2)[:, None]
    X = np.linalg.qr(g)[0] * math.sqrt(n)                                                   # mean of x x^T = I exactly
    if kind.startswith("spread"): X = X * np.sqrt(np.geomspace(1.0, 1.0 / float(kind[6:]), D))
    return X


def r_star(X, it=300):
    n, D = X.shape; S = np.eye(D); lam = 0.0
    for _ in range(it):
        S2 = (X * (np.einsum("ij,ij->i", X @ S, X) / n ** 2)[:, None]).T @ X; new = np.linalg.norm(S2) / np.linalg.norm(S); S = S2 / np.linalg.norm(S2)
        if abs(new - lam) < 1e-9 * new: break
        lam = new
    return new


def r_off(X, it=500):
    """spectral radius of the matrix ((x_i . x_l)^2 / n^2) with its diagonal set to zero: a row does not feed its own noise."""
    n = len(X); h = (X ** 2).sum(1) / n; s = h.copy(); lam = 0.0
    for _ in range(it):
        S = (X * (s / n ** 2)[:, None]).T @ X; t = np.einsum("ij,ij->i", X @ S, X) - h ** 2 * s; new = np.linalg.norm(t) / np.linalg.norm(s); s = t / np.linalg.norm(t)
        if abs(new - lam) < 1e-9 * new: break
        lam = new
    return new


def onerow(w, c, N=120):
    """one row carries the share w of a direction, many small rows the rest (their noise is neglected): spectral radius of the mean of A(tau) x A(tau), A the map (x, y) -> (x', y')
    of a pass in which the heavy row is met at block tau, y the point of its last visit."""
    T = np.zeros((4, 4))
    for tau in range(N):
        A = np.zeros((2, 2))
        for col in range(2):
            x, y = (1.0, 0.0) if col == 0 else (0.0, 1.0); sp = 0.0
            for k in range(N):
                z = 1 - k / N; g = (1 - w) * (sp / N + z * x) + w * y; sp += x
                if k == tau: g += w * z * N * (x - y); y = x
                x = x - c / N * g
            A[:, col] = x, y
        T += np.kron(A, A) / N
    return np.abs(np.linalg.eigvals(T)).max()


def onesim(a):
    """direct simulation of the same case: n rows on a line, b = 1, row 0 has M = w n, the others (1 - w) n / (n - 1); mean over P orders of x^2 after each pass."""
    w, c, n, P, passes, seed = a; rng = np.random.default_rng([seed, n, 11]); M = np.full(n, (1 - w) * n / (n - 1)); M[0] = w * n; x = np.ones(P); T = np.tile(M, (P, 1)); J = T.mean(1); e = [1.0]; ar = np.arange(P)
    for _ in range(passes):
        perm = np.argsort(rng.random((P, n)), 1)
        for t in range(n):
            i = perm[:, t]; d = M[i] * x - T[ar, i]; g = J + (1 - t / n) * d; T[ar, i] += d; J = J + d / n; x = x - c / n * g
        e.append(np.mean(x * x))
    return e


def sim(a):
    """mean over orthonormal starts of |x|^2 after each pass; the table starts as if read at the start point."""
    kind, est, n, D, b, cs, passes, seed, m = a; seed, order = seed if isinstance(seed, tuple) else (seed, None); rng = np.random.default_rng([seed, n, D, b, 7]); X = rows(kind, n, D, rng); N = n // b
    if order is not None: rng = np.random.default_rng([order, n, D, b, 8])                 # same rows, another sequence of orders
    x0 = np.linalg.qr(rng.standard_normal((D, m)))[0] if m < D else np.eye(D); m = x0.shape[1]; perms = [rng.permutation(n) for _ in range(passes)]; out = []
    for c in cs:
        x = x0.copy(); T = X @ x; J = X.T @ T / n; e = [np.sum(x * x) / m]; hist = np.repeat(x0[None], N, 0); pos = np.zeros(n, int); ybar = x0.copy()
        for k in range(passes):
            h2 = np.zeros_like(hist)
            for t in range(N):
                idx = perms[k][t * b:(t + 1) * b]; Xi = X[idx]; d = Xi @ x - T[idx]; gd = Xi.T @ d; z = 1 - t / N
                if est == "visit": g = J + z / b * gd
                else:
                    dy = b * x - hist[pos[idx]].sum(0); h2[t] = x; g = (J - ybar) + x + z / b * (gd - dy); ybar += dy / n
                T[idx] += d; J += gd / n; x = x - (c / N) * g
            if est != "visit": hist = h2; pos[perms[k]] = np.arange(n) // b
            e.append(np.sum(x * x) / m)
            if not np.isfinite(e[-1]) or e[-1] > 1e60: e += [math.inf] * (passes - k - 1); break
        out.append(e)
    h = (X ** 2).sum(1) / n; R = (X * (h / n)[:, None]).T @ X                               # R = (1/n^2) sum M_i^2, M_i = x_i x_i^T
    return np.array(out), np.array([np.trace(R) / D, r_star(X) if D <= 128 else math.nan, np.linalg.norm(R, 2), h.max(), (X ** 2).mean(0).sum()])


def factor(E, k0, k1): return (np.log(E[:, k1]) - np.log(E[:, k0])) / (k1 - k0)
def line(name, v, w=6): print(f"   {name:34s}" + " ".join(f"{x:{w}.2f}" for x in v), flush=True)


def part_id():
    rng = np.random.default_rng(0); n, b, D, c = 24, 3, 4, 1.9; N = n // b; G = rng.standard_normal((n, 6, D)); M = np.einsum("nka,nkb->nab", G, G)
    Lc = np.linalg.cholesky(np.linalg.inv(M.mean(0))); M = Lc.T @ M @ Lc; y = rng.standard_normal((n, D)); x = rng.standard_normal(D); perm = rng.permutation(n)
    My = np.einsum("nab,nb->na", M, y); S = My.mean(0); z = [x]; J = S.copy(); tab = My.copy(); xi = []; bad = 0.0
    for k in range(N):
        B = perm[k * b:(k + 1) * b]; d = M[B] @ z[-1] - tab[B]; g = J + (1 - k / N) * d.mean(0); xi.append(d.mean(0) - (z[-1] - S))
        g2 = sum((z[j] + xi[j] for j in range(k)), np.zeros(D)) / N + (1 - k / N) * (z[k] + xi[k]); bad = max(bad, np.abs(g - g2).max())
        J += d.sum(0) / n; tab[B] += d; z.append(z[-1] - c / N * g)
    phi, R = disc(c, N); zz = [phi[k] * x + sum((R[k, j] * xi[j] for j in range(k)), np.zeros(D)) / N for k in range(N + 1)]
    print(f"id  Lemma 1: largest difference between the two forms of the estimator {bad:.1e}, of the path {max(np.abs(a - b_).max() for a, b_ in zip(z, zz)):.1e}")
    for c in (0.7, 1.708, 6.0, 25.0):
        e = []
        for N in (200, 400):
            phi, R = disc(c, N); mid = lambda j: 1 - (j + 0.5) / N
            e.append(max(abs(R[k, j] - R_c(c, 1 - k / N, 1 - j / N)) for k in (N // 3, N // 2, N) for j in range(0, k, max(1, N // 20))))
        fd = max(abs((phi_c(c, z, s + 1e-5) - phi_c(c, z, s - 1e-5)) / 2e-5 - R_c(c, z, s)) for z, s in ((0, .3), (0, .9), (.2, .7), (.5, .8)))
        dq = max(abs((q(c * (s + 1e-6) ** 2) - q(c * (s - 1e-6) ** 2)) / 2e-6 - R_c(c, 0, s)) for s in (.1, .4, .8, .99))
        K_R = 2 * c * math.exp(2 * c); print(f"    c {c:6.3f}: |R_kj - R| at N = 200, 400: {e[0]:.1e} {e[1]:.1e};  |R - d phi/d sigma| {fd:.1e};  |R(0,s) - d q(c s^2)/ds| {dq:.1e};  max |R_kj|/zeta_j = {max(np.abs(R[:, j]).max() / (1 - j / N) for j in range(N)):.2f} (K_R = {K_R:.3g})")
    c0 = brentq(q, 1, 2.5, xtol=1e-14); C, L = C_of(c0), L1_of(c0); print(f"    c_0 {c0:.6f}  C {C:.6f}  Lambda_1 {L:.6f}  sqrt(C Lambda_1) {math.sqrt(C*L):.6f}  inverse {1/math.sqrt(C*L):.4f}  mean of phi {quad(lambda z: phi_c(c0, z), 0, 1)[0]:.6f}")
    print("    c, q^2, C, Lambda_1, sqrt(C Lambda_1): " + " | ".join(f"{c} {q(c)**2:.4f} {C_of(c):.4f} {L1_of(c):.4f} {math.sqrt(C_of(c)*L1_of(c)):.4f}" for c in (1.0, 1.4, 2.0, 2.5, 4.512, 8.0)))
    I2 = quad(lambda x: F2(x) ** 2, 0, 80, limit=800, epsabs=1e-13)[0]; print(f"    int F''^2 = {I2:.8f}, 3 pi^1.5/(8 sqrt 2) = {3*math.pi**1.5/(8*math.sqrt(2)):.8f};  Lambda_1(c)/sqrt(c) at c = 100, 1000: {L1_of(100.)/10:.4f} {L1_of(1000.)/math.sqrt(1000):.4f} (limit {I2/math.sqrt(2):.4f})")
    for (n, N) in ((6, 6), (6, 3), (6, 2)):                                                 # Lemma 3 by enumeration of all orders
        a = rng.standard_normal((n, N, 2)); a -= a.mean(0); b = n // N; tot = np.zeros(2); s2 = 0.0; cnt = 0
        for p in itertools.permutations(range(n)):
            f = sum(a[i, p[i] // b] for i in range(n)) / n; tot += f; s2 += f @ f; cnt += 1
        print(f"    Lemma 3, n {n} N {N}: mean {np.abs(tot/cnt).max():.1e}, second moment {s2/cnt:.10f}, formula {n/(n-1)/n**2*((a-a.mean(1,keepdims=True))**2).sum(2).mean(1).sum():.10f}")
    worst = 0.0                                                                             # Lemma 5 by enumeration of all subsets
    for _ in range(200):
        n = rng.integers(4, 9); m = rng.integers(1, n); B = rng.standard_normal((n, 3, 3)) * np.exp(1.5 * rng.standard_normal(n))[:, None, None]; B = B + B.transpose(0, 2, 1); B -= B.mean(0); v = rng.standard_normal((n, 3)) * np.exp(1.5 * rng.standard_normal(n))[:, None]; v -= v.mean(0)
        s = np.mean([np.sum((B[list(S)].sum(0) @ v[list(S)].sum(0)) ** 2) for S in itertools.combinations(range(n), m)]); worst = max(worst, s / (np.linalg.norm(np.einsum("nab,nbc->ac", B, B), 2) * (v ** 2).sum()))
    print(f"    Lemma 5: largest ratio to |sum B_i^2| sum |b_i|^2 over 200 random cases {worst:.3f} (constant proved: 34)")
    ks = brentq(lambda k: rho_large(k) - 1, .5, 1.999); print(f"    long steps: -1 - (2/k) log(1 - k/2) = 1 at k = {ks:.5f};  values at k = .1 .2 .5 1: " + " ".join(f"{rho_large(k):.4f} ({math.log(rho_large(k)):.2f})" for k in (.1, .2, .5, 1.)))
    print("    largest stable k for nr/b = inf 10 3 1 .3 .1: " + " ".join(f"{brentq(lambda k: rho_large(k) * f/(1+f) - 1, .5, 2-1e-12):.3f}" for f in (1e9, 10, 3, 1, .3, .1)))
    # share w of the curvature read through the table, the rest at the present point: first zero of q_w
    qw = lambda c, w: 1 - c / w * quad(lambda s: math.exp(c * (s * s - 1) / (2 * w)), 1 - w, 1, epsabs=1e-13)[0]
    print("    share w of the curvature carried by the table, first zero of q_w (and max |q_w| beyond it): " + " | ".join(f"w {w}: {brentq(lambda c: qw(c, w), .5, 1.708/w**3+3):.3f} ({max(abs(qw(c, w)) for c in np.geomspace(brentq(lambda c: qw(c, w), .5, 1.708/w**3+3), 400, 200)):.3f})" for w in (1.0, .9, .75, .6, .5)))


def group(res): return np.mean([a[0] for a in res], 0), np.mean([a[1] for a in res], 0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--part", default="id"); ap.add_argument("--seeds", type=int, default=8); ap.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0))); A = ap.parse_args(); t0 = time.time(); S = A.seeds
    parts = A.part.split(","); W = 0.193437
    if "id" in parts: part_id()
    if set(parts) - {"id"}:
        with Pool(A.workers) as pool:
            def go(kind, est, n, D, b, cs, passes, seeds, m): return group(pool.map(sim, [(kind, est, n, D, b, cs, passes, s, m) for s in (range(seeds) if isinstance(seeds, int) else seeds)], chunksize=1))
            if "small" in parts:
                cs = [0.5, 1.0, 1.4, 1.708, 2.0, 2.5, 4.0, 8.0, 16.0, 24.0, 32.0, 48.0]
                for D, m, sd in ((8, 8, 2 * S), (16, 16, 2 * S), (64, 16, 2 * S), (256, 8, S), (1024, 8, S // 2)):
                    E, rr = go("gauss", "visit", 8192, D, 16, cs, 9, sd, m); r = rr[0] - 1 / 8192
                    print(f"small  Gaussian rows, n 8192, b 16, D {D}: r = {rr[0]:.5f} = 1/{1/rr[0]:.0f}, (D+2)/(n+2) = {(D+2)/8194:.5f}; {sd} seeds, passes 2 to 8; natural log of the factor of the gap per pass  [{time.time()-t0:.0f}s]")
                    line("c", cs); line("simulation", factor(E, 2, 8)); line("closed recursion (160 blocks)", [math.log(closed(c, r)) for c in cs]); print(f"   law at c_0: log(0.19344 sqrt(r)) = {math.log(W*math.sqrt(rr[0])):.2f}")
            if "large" in parts:
                for n, D, b, sd in ((16384, 64, 16, S), (16384, 16, 16, S), (4096, 64, 1, S)):
                    N = n // b; nr = (D + 2) * n / (n + 2); ks = [.1, .2, .5, .8, 1.1, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9]; cs = [k * N * b / (nr + b - 1) for k in ks]
                    E, rr = go("gauss", "visit", n, D, b, cs, 7, sd, 16); fa = factor(E, 2, 6); th = brentq(lambda k: rho_large(k, nr, b) - 1, .5, 2 - 1e-12)
                    print(f"large  n {n} D {D} b {b} N {N}: nr = {nr:.1f}, r = {rr[0]:.5f}; {sd} seeds, passes 2 to 6  [{time.time()-t0:.0f}s]"); line("k = lr (nr+b-1)/b", ks); line("step per pass c", cs); line("simulation (log factor)", fa); line("formula", [math.log(rho_large(k, nr, b)) for k in ks])
                    i = int(np.argmax(fa > 0)); print(f"   largest stable k: simulation {np.interp(0, fa[i-1:i+1], ks[i-1:i+1]) if i else math.nan:.3f}, formula {th:.3f}")
            if "second" in parts:
                f = lambda a: a / 8 + math.sqrt(a * a / 64 + 3 * math.pi ** 1.5 / 32 / math.sqrt(a)); o = minimize_scalar(f, bounds=(.3, 4), method="bounded"); g = lambda a: a / 8 * (1 + math.sqrt(1 + 8 / a ** 4)); o2 = minimize_scalar(g, bounds=(.3, 4), method="bounded")
                print(f"second optimum at c = {o.x:.4f} r^(-2/5): factor {o.fun:.4f} r^(3/5); equal to 0.19344 sqrt(r) at r = {(W/o.fun)**10:.1e};  one mean curvature stored: c = {o2.x:.4f} r^(-1/4), factor {o2.fun:.4f} r^(3/4)")
                for r in (1e-2, 1e-3, 1e-4):
                    c1, c2, c3 = [1.5, 1.6, 1.65, 1.7, 1.75, 1.8], list(np.geomspace(5, 120, 14)), [3.5, 4.0, 4.5, 5.0]; v = np.log(pool.starmap(closed, [(c, r, 300) for c in c1 + c2 + c3], chunksize=1)); a, b_, d_ = v[:6], v[6:20], v[20:]
                    print(f"   closed recursion (300 blocks), r {r:g}: near c_0 {a.min():.2f} (law {math.log(W*math.sqrt(r)):.2f}); second minimum {b_.min():.2f} at c {c2[int(b_.argmin())]:.1f} (law {math.log(o.fun*r**.6):.2f} at {o.x*r**-.4:.1f}); worst in between {d_.max():.2f}  [{time.time()-t0:.0f}s]", flush=True)
                for r in (1 / 8, 1 / 16, 1 / 32, 1 / 64):
                    NB = 400; ks = np.arange(.6, 1.95, .1); v = np.log(pool.starmap(closed, [(k / r, r, NB) for k in ks], chunksize=1)); i = int(np.argmax(v > 0)); kc = np.interp(0, v[i-1:i+1], ks[i-1:i+1]); bt = brentq(lambda k: rho_large(k) * NB * r / (NB * r + 1) - 1, .5, 2 - 1e-12) * NB * r / (NB * r + 1)
                    print(f"   largest stable c r, closed recursion with {NB} blocks, r = 1/{1/r:.0f}: {kc:.3f} (long-step formula with the same number of blocks {bt:.3f})", flush=True)
            if "one" in parts:
                ws = [1.0, .9, .7, .5, .4, .3, .2, .15, .1, .05]; cs = [.5, 1., 1.2, 1.4, 1.708, 2., 2.5, 3., 4., 6., 10., 20., 40.]; v = np.log(np.array(pool.starmap(onerow, [(w, c) for w in ws for c in cs]))).reshape(len(ws), -1)
                print(f"one    one row carries the share w of a direction: log of the factor of E x^2 per pass (120 blocks)  [{time.time()-t0:.0f}s]"); line("c", cs)
                for w, l in zip(ws, v): line(f"w {w:.2f}  (0.19344 w: {math.log(W*w):.2f})", l)
                print(f"   w = 1, c = 1 with 120, 240 blocks: {onerow(1.0, 1.0, 120):.4f} {onerow(1.0, 1.0, 240):.4f}; note T7, Proposition 21: 1/3 + sqrt(7/15) = {1/3+math.sqrt(7/15):.4f}")
                cc = [(.5, 1.0), (.5, 1.708), (.3, 1.708), (.3, 4.0), (.15, 1.4), (.15, 1.708), (.15, 4.0)]; res = pool.map(onesim, [(w, c, 400, 1000, 6, s) for w, c in cc for s in range(S)], chunksize=1)
                for j, (w, c) in enumerate(cc): e = np.mean(res[j * S:(j + 1) * S], 0); print(f"   simulation with 400 rows, {1000*S} orders, w {w} c {c}: {(math.log(e[6])-math.log(e[2]))/4:.2f} (passes 2 to 6), second moment {math.log(onerow(w, c)):.2f}")
            if "heavy" in parts:
                for kind, n, D, b in (("logn0.5", 8192, 32, 8), ("logn1", 8192, 32, 8), ("logn1", 32768, 32, 16), ("logn1.5", 32768, 32, 16), ("logn2", 8192, 32, 8)):
                    Xs = [rows(kind, n, D, np.random.default_rng([s, n, D, b, 7])) for s in range(S)]; ro = np.mean([r_off(X) for X in Xs]); hs = [(X ** 2).sum(1) / n for X in Xs]; ks = [.1, .2, .5, 1., 1.3, 1.5, 1.7, 1.9]; cs = [k / ro for k in ks] + [1.708]
                    E, rr = go(kind, "visit", n, D, b, cs, 9, S, 32); fa = factor(E, 4, 8); f2 = factor(E, 0, 4); nr = ro * n; kk = [k * (nr + b - 1) / nr for k in ks]; i = int(np.argmax(fa[:8] > 0)); st = np.interp(0, fa[i-1:i+1], ks[i-1:i+1]) if i else math.nan; th = brentq(lambda k: rho_large(k, nr, b) - 1, .5, 2 - 1e-12) * nr / (nr + b - 1)
                    print(f"heavy  {kind}: n {n} D {D} b {b}; r_1 {rr[0]:.4f} (n_eff {D/rr[0]:.0f}) r_* {rr[1]:.4f} r_o {ro:.4f} r {rr[2]:.4f}, largest leverage {rr[3]:.3f}, largest h(1-h) {np.mean([(h*(1-h)).max() for h in hs]):.3f}; {S} seeds  [{time.time()-t0:.0f}s]")
                    line("c r_o", ks); line("c", cs[:8]); line("simulation, passes 4 to 8", fa[:8]); line("simulation, passes 0 to 4", f2[:8]); line("long-step formula with r_o", [math.log(rho_large(k, nr, b)) if k < 2 else math.inf for k in kk])
                    print(f"   largest stable c r_o: simulation {st:.2f}, formula {th:.2f};  at c_0: passes 4 to 8 {fa[8]:.2f}, passes 0 to 4 {f2[8]:.2f}; law with r_1 {math.log(W*math.sqrt(rr[0])):.2f}, with r_* {math.log(W*math.sqrt(rr[1])):.2f}; one row with the largest leverage {math.log(onerow(rr[3], 1.708)):.2f}", flush=True)
                for kind, n, D, b in (("logn1", 8192, 32, 8), ("logn1.5", 32768, 32, 16)):               # at c_0, one data set at a time, 4 S sequences of orders
                    L = []
                    for sd in range(4):
                        E, rr = go(kind, "visit", n, D, b, [1.708], 8, [(sd, o) for o in range(4 * S)], 32); L.append((factor(E, 2, 8)[0], math.log(W * math.sqrt(rr[1])), rr[3], math.log(onerow(rr[3], 1.708))))
                    print(f"   {kind}, n {n}, c_0, four data sets, {4*S} sequences of orders each, passes 2 to 8: simulation / law with r_* / one row with the largest leverage: " + " | ".join(f"{a:.2f} / {b_:.2f} / {o:.2f} ({l:.3f})" for a, b_, l, o in L) + f"  [{time.time()-t0:.0f}s]", flush=True)
            if "expo" in parts:
                for sp in (10, 100):
                    n, D, b = 16384, 64, 16; N = n // b; h = np.geomspace(1, 1 / sp, D); tr = h.sum(); ks = [.2, .5, 1., 1.2, 1.4, 1.6, 1.8]; cs = [k * n / tr for k in ks]
                    def th(k):                                                           # stationary covariance with the block term: p(h) = g (tP + tM) / b / (2 - g (1 + 1/b) h)
                        gm = k * b / tr; z = (np.arange(4000) + .5) / 4000; a = np.array([(gm * s / b * h / (2 - gm * s * (1 + 1 / b) * h)).sum() for s in z]); return np.mean(a / (1 - a)) if a.max() < 1 else math.inf
                    E, rr = go(f"spread{sp}", "visit", n, D, b, cs + [1.708, 1.708 * math.sqrt(sp), 1.708 * sp], 8, S, 16); fa = factor(E, 3, 7)
                    print(f"expo   curvatures in the metric from 1 to 1/{sp}, n {n} D {D} b {b}: tr(V P) = {tr:.1f}  [{time.time()-t0:.0f}s]"); line("k = c tr(V P)/n", ks); line("simulation", fa[:len(ks)]); line("formula", [math.log(th(k)) for k in ks])
                    print(f"   short steps c = 1.708 x (1, sqrt, full spread): simulation " + " ".join(f"{v:.2f}" for v in fa[len(ks):]) + "; largest 2 log|q(c h)| over h: " + " ".join(f"{2*math.log(np.abs(q(c*h)).max()):.2f}" for c in (1.708, 1.708 * math.sqrt(sp), 1.708 * sp)))
            if "mean" in parts:
                for D, m, sd in ((16, 16, S), (64, 16, S), (256, 8, S)):
                    n, b = 8192, 16; r = (D + 2) / (n + 2) - 1 / n; cs = [1.0, 1.708, 2.5, 3.5, 5.0, 7.0, 10.0, 16.0, 32.0]; E, rr = go("gauss", "mean", n, D, b, cs, 9, sd, m)
                    print(f"mean   one mean curvature stored for all rows: n {n} b {b} D {D}, r {rr[0]:.5f}  [{time.time()-t0:.0f}s]"); line("c", cs); line("simulation, passes 2 to 8", factor(E, 2, 8)); line("closed recursion", [math.log(closed(c, r, 160, 'mean')) for c in cs])
                    print(f"   law .479 r^(3/4) at c = 1.28 r^(-1/4) = {1.28*r**-.25:.2f}: {math.log(.479*r**.75):.2f}")
    print(f"[{time.time()-t0:.0f}s]")
