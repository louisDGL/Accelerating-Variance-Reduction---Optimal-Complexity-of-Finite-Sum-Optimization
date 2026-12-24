"""Independent checks of part A of note T9 (paper/adam/notes/t9_rate_and_validity.tex), written from the statements only.

Parts (--part): id    algebra, exact enumeration of small cases, constants
                one   Theorem 'one pass': exact worst case over the start and the table, for growing n
                two   Theorem 'constant': rows with R = r I exactly, at the zero of phi_N
                rec   recursion per pass, long steps, valleys
                mean  table that also stores one mean curvature (long steps and best step)
                heavy unequal rows: two groups of directions; one heavy row
                expo  spread curvatures: lower bound by the mean, and the rule n >= 3.3 tr(A)/h_min
Model: x <- x - (c/N) g_k, rows M_i = a_i a_i', (1/n) sum M_i = A (= I unless said), table of the last visits, fresh permutations."""
import argparse, itertools, math, os
from multiprocessing import Pool
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import dawsn


def q(c): x = math.sqrt(c / 2); return 1 - 2 * x * dawsn(x)
def rho1(k): return -1 - 2 / k * math.log1p(-k / 2) if k < 2 else math.inf                  # law of the note, relaxation c*zeta
def rho2(k, lr=0.0): a = math.sqrt(k / (2 - lr)); return -1 + math.atanh(a) / a if a < 1 else math.inf      # relaxation c (mean curvature known), step lr per update


def path(c, N, kind="plain"):
    """phi_k (k = 0..N) and R_kj (0 if j >= k) from the definition: g_k = (1/N) sum_{j<k} (z_j + xi_j) + zeta_k (z_k + xi_k)
    (plain) or g_k = z_k + (1/N) sum_{j<k} xi_j + zeta_k xi_k (mean)."""
    ze = 1 - np.arange(N) / N
    phi = np.zeros(N + 1); R = np.zeros((N + 1, N)); phi[0] = 1; Y = 0.0; YR = np.zeros(N)
    for k in range(N):
        e = np.zeros(N); e[k] = N                                                          # N times a unit xi_k
        if kind == "plain":
            phi[k + 1] = phi[k] - c / N * (Y + ze[k] * phi[k]); Y += phi[k] / N
            R[k + 1] = R[k] - c / N * (YR + ze[k] * (R[k] + e)); YR = YR + (R[k] + e) / N
        else:
            phi[k + 1] = phi[k] - c / N * phi[k]
            R[k + 1] = R[k] - c / N * (R[k] + YR + ze[k] * e); YR = YR + e / N
    return phi, R


def consts(c, N, kind="plain"):
    phi, R = path(c, N, kind); return phi[N], np.mean(phi[:N] ** 2), np.var(R[N]), np.mean(phi[:N])


def zero(N): return brentq(lambda c: path(c, N)[0][N], 0.5, 1.75) if N < 4 else brentq(lambda c: path(c, N)[0][N], 1.0, 1.75)


def recursion(c, r, N, kind="plain"):
    """3 x 3 matrix of (E, M, X) per pass, equation (rec) with N blocks."""
    phi, R = path(c, N, kind); T = np.zeros((3, 3))
    for col, (E, M, X) in enumerate(np.eye(3)):
        P = np.zeros((N + 1, N + 1)); G = np.zeros((N, N)); v = np.zeros(N)
        for k in range(N + 1):
            row = phi[k] * phi[:k + 1] * E
            if k:
                row = row + r / N * (R[:k + 1, :k] @ (R[k, :k] * v[:k])) - r / N ** 2 * (R[:k + 1, :k] @ (G[:k, :k] @ R[k, :k]))
            P[k, :k + 1] = row; P[:k + 1, k] = row
            if k < N:
                v[k] = P[k, k] - 2 * phi[k] * X + M
                G[k, :k + 1] = P[k, :k + 1] - (phi[k] + phi[:k + 1]) * X + M; G[:k + 1, k] = G[k, :k + 1]
        T[:, col] = P[N, N], np.mean(np.diag(P)[:N]), np.mean(P[N, :N])
    return max(abs(np.linalg.eigvals(T)))


def gaussian(n, D, rng, h=None):
    G = rng.standard_normal((n, D)); w, V = np.linalg.eigh(G.T @ G / n); A = G @ (V / np.sqrt(w)) @ V.T
    return A if h is None else A * np.sqrt(h)
def frame(n, D):                                                                             # |a_i|^2 = D for every row, (1/n) sum a a' = I
    t = 2 * np.pi * np.arange(n)[:, None] / n * np.arange(1, D // 2 + 1)[None]
    return math.sqrt(2) * np.concatenate([np.cos(t), np.sin(t)], 1)


def simulate(a):
    """Mean over S orders of |x_k|^2 (in the metric A^{-1/2}..: plain Euclidean norm of x), k = 0..K."""
    A, b, c, K, S, seed, kind = a
    n, D = A.shape; N = n // b; rng = np.random.default_rng(seed); z = rng.standard_normal((S, D)); idx = np.arange(S)[:, None]
    t = z @ A.T; T = t @ A / n; out = [np.sum(z * z, 1)]
    if kind == "mean": y = np.repeat(z[:, None, :], n, 1); yb = z.copy()
    for _ in range(K):
        pm = np.argsort(rng.random((S, n)), 1)
        for k in range(N):
            B = pm[:, k * b:(k + 1) * b]; AB = A[B]; s = np.einsum("sbd,sd->sb", AB, z); d = s - t[idx, B]
            v = np.einsum("sbd,sb->sd", AB, d) / b; ze = 1 - k / N
            if kind == "plain": g = T + ze * v
            else:
                dy = z - y[idx, B].mean(1); g = z + (T - yb) + ze * (v - dy); yb = yb + dy / N; y[idx, B] = z[:, None, :]
            T = T + v / N; t[idx, B] = s; z = z - c / N * g
        out.append(np.sum(z * z, 1))
    return np.array(out)


def rate(pool, A, b, c, K, k0, S=8, jobs=8, kind="plain"):
    E = np.concatenate(pool.map(simulate, [(A, b, c, K, S, 1000 + s, kind) for s in range(jobs)]), 1)
    with np.errstate(all="ignore"):
        m = np.log(E.mean(1)); h = [np.log(E[:, i::4].mean(1)) for i in range(4)]
        return (m[K] - m[k0]) / (K - k0), np.std([(x[K] - x[k0]) / (K - k0) for x in h]) / 2


# ---------------------------------------------------------------------------------------------------------------------------- parts
def one_pass(M, order, b, c, x, y):
    """Definition (g) of the note, literally."""
    n = len(M); N = n // b; z = [x]; tau = np.empty(n, int)
    for k in range(N): tau[order[k * b:(k + 1) * b]] = k
    for k in range(N):
        g = sum((M[i] @ (z[tau[i]] if tau[i] < k else y[i]) for i in range(n)), np.zeros(len(x))) / n
        g = g + (1 - k / N) / b * sum(M[i] @ (z[k] - y[i]) for i in order[k * b:(k + 1) * b])
        z.append(z[k] - c / N * g)
    return np.array(z), tau


def orders(n, b):
    seen = set()
    for p in itertools.permutations(range(n)):
        key = tuple(tuple(sorted(p[k * b:(k + 1) * b])) for k in range(n // b))
        if key not in seen: seen.add(key); yield [i for bl in key for i in bl]


def rand_rows(n, D, rng, spread=0.0, rank=1):
    M = np.array([(lambda G: G @ G.T)(rng.standard_normal((D, rank))) * math.exp(spread * rng.standard_normal()) for _ in range(n)])
    w, V = np.linalg.eigh(M.mean(0)); W = V / np.sqrt(w) @ V.T; return W @ M @ W


def part_id(pool):
    rng = np.random.default_rng(1); worst = 0; wb = 0
    for n, b, D, c in [(12, 2, 3, 1.7), (12, 3, 2, 9.0), (10, 1, 4, 0.6), (8, 8, 2, 1.0), (12, 4, 5, 30.0)]:
        M = rand_rows(n, D, rng, 1.0, 2); x = rng.standard_normal(D); y = rng.standard_normal((n, D)); N = n // b; phi, R = path(c, N)
        z, tau = one_pass(M, rng.permutation(n), b, c, x, y); S = np.mean([M[i] @ y[i] for i in range(n)], 0)
        xi = np.array([np.mean([M[i] @ (z[j] - y[i]) for i in np.where(tau == j)[0]], 0) - (z[j] - S) for j in range(N)])
        worst = max(worst, np.abs(z - phi[:, None] * x - R @ xi / N).max() / np.abs(z).max())
        ze = 1 - np.arange(N) / N; wb = max(wb, np.abs(phi).max() / math.exp(2 * c), (np.abs(R) / ze).max() / (2 * c * math.exp(2 * c)))
    print(f"split: largest relative error {worst:.1e}; largest |phi|, |R| over its bound {wb:.3f}")
    for c in (0.5, 1.70807, 6.0, 40.0):
        for N in (200, 400, 800):
            phi, R = path(c, N); ze = 1 - np.arange(N + 1) / N
            f = lambda a, s: quad(lambda u: math.exp(c * (u * u - s * s) / 2), a, s, epsabs=1e-12)[0]
            ks = range(0, N + 1, N // 10); e1 = max(abs(phi[k] - 1 + c * f(ze[k], 1)) for k in ks)
            e2 = max(abs(R[k, j] + c * ze[j] - c * (c * ze[j] ** 2 - 1) * f(ze[k], ze[j])) for k in ks for j in range(0, k, N // 20))
            print(f"closed forms c={c:<8} N={N}: N*err phi {N*e1:8.3f}  N*err R {N*e2:8.3f}")
    s = np.linspace(1e-3, 1, 400); m = 0
    for c in np.geomspace(0.01, 1000, 60):
        m = max(m, max(abs(-c * u + c * (c * u * u - 1) * math.sqrt(2 / c) * dawsn(u * math.sqrt(c / 2))) / (2 * c * u) for u in s))
    print(f"sup |R(0,sigma)|/(2 c sigma) = {m:.6f}")
    for n, b in [(6, 1), (6, 2), (6, 3), (7, 1)]:                                            # Hoeffding
        N = n // b; a = rng.standard_normal((n, N, 2)); e = []
        for center in (True, False):
            u = a - a.mean(0) * center; F = np.array([np.mean([u[i, k // b] for k, i in enumerate(p)], 0) for p in itertools.permutations(range(n))])
            e.append(((F - F.mean(0) * (not center)) ** 2).sum(1).mean())
        u = a - a.mean(0); th = n / (n - 1) / n ** 2 * sum(((u[i] - u[i].mean(0)) ** 2).sum(1).mean() for i in range(n))
        print(f"Hoeffding n={n} b={b}: {e[0]:.12f} {th:.12f}; general {e[1]:.4f} <= {n/(n-1)/n**2*(a**2).sum()/N:.4f}")
    w = 0
    for t in range(3000):                                                                    # quadratic statistics
        n = int(rng.integers(2, 9)); m = int(rng.integers(1, n)); D = int(rng.integers(1, 4)); hv = np.exp(rng.choice([0, 2]) * rng.standard_normal(n))
        B = rng.standard_normal((n, D, D)) * hv[:, None, None]; B = B + B.transpose(0, 2, 1); B -= B.mean(0)
        v = B[:, 0] + 0.1 * rng.standard_normal((n, D)) if t % 2 else rng.standard_normal((n, D)); v = v - v.mean(0)
        e = np.mean([np.sum((B[list(V)].sum(0) @ v[list(V)].sum(0)) ** 2) for V in itertools.combinations(range(n), m)])
        w = max(w, e / (np.linalg.norm((B @ B).sum(0), 2) * (v ** 2).sum()))
    print(f"quadratic statistics: largest ratio in 3000 cases {w:.3f} (constant of the note 34)")
    c0 = brentq(q, 1, 2); C = quad(lambda z: (1 - c0 * quad(lambda u: math.exp(c0 * (u * u - 1) / 2), z, 1)[0]) ** 2, 0, 1)[0]
    d = lambda s: -c0 * s + c0 * (c0 * s * s - 1) * math.sqrt(2 / c0) * dawsn(s * math.sqrt(c0 / 2)); L = quad(lambda s: d(s) ** 2, 0, 1)[0] - 1
    print(f"c0 {c0:.5f}  C {C:.5f}  Lambda1 {L:.5f}  sqrt(C L) {math.sqrt(C*L):.5f}  1/.. {1/math.sqrt(C*L):.4f}  K_R {2*c0*math.exp(2*c0):.1f}")
    for N in (1, 2, 3, 5, 10, 30, 100, 400): c = zero(N); print(f"zero of phi_N, N={N}: {c:.4f}  C_N, Lambda_N, mean phi {np.round(consts(c, N)[1:], 4)}")
    print("dips: max |q| beyond 0.982:", max(abs(q(c)) for c in np.linspace(0.982, 400, 40000)), " I:", 3 * math.pi ** 1.5 / 8 / math.sqrt(2), quad(lambda x: (2 * ((2 * x * x - 1) * dawsn(x) - x)) ** 2, 0, 60, limit=500)[0])
    qw = lambda w, c: 1 - c / w * quad(lambda s: math.exp(-c * (1 - s * s) / 2 / w), 1 - w, 1)[0]
    for w in (1, .9, .75, .6, .5):
        z0 = brentq(lambda c: qw(w, c), 1, 3); print(f"share {w}: zero {z0:.4f}, largest |q_w| beyond {max(abs(qw(w, c)) for c in np.linspace(z0, 40, 800)):.4f}")
    for lab, f in (("zeta (note, plain table)", rho1), ("zeta^2 (mean curvature)", rho2)): print("largest stable kappa,", lab, round(brentq(lambda k: f(k) - 1, .1, 1.99), 4))
    for s in (math.inf, 10, 3, 1, .3, .1): print(f"  block formula nr/b={s}: kappa' < {brentq(lambda k: (1 if s == math.inf else s/(s+1)) * rho1(k) - 1, .1, 2 - 1e-14):.3f}")


def forms(a):
    """Quadratic forms in u = (x, s_i = a_i'y_i) of E|h_k|^2 (max over k), E|f_k|^2, E Theta', by sampled or all orders."""
    A, b, c, ords = a; n, D = A.shape; N = n // b; phi, R = path(c, N); m = D + n; x0 = np.zeros((D, m)); x0[:, :D] = np.eye(D); s0 = np.zeros((n, m)); s0[:, D:] = np.eye(n)
    Hh = np.zeros((N + 1, m, m)); Hf = np.zeros((N + 1, m, m)); Ht = np.zeros((m, m)); S = A.T @ s0 / n; EF = np.zeros((N + 1, D, m)); lev = (A ** 2).sum(1)
    for o in ords:
        z = x0.copy(); T = S.copy(); f = np.zeros((N + 1, D, m)); Z = [z]; tr = np.zeros((n, m))
        for k in range(N):
            B = o[k * b:(k + 1) * b]; s = A[B] @ z; tr[B] = s; v = A[B].T @ (s - s0[B]) / b
            vj = A[B].T @ (phi[k] * (A[B] @ x0) - s0[B]) / b - phi[k] * x0 + S; f += R[:, k][:, None, None] * vj / N
            z = z - c / N * (T + (1 - k / N) * v); T = T + v / N; Z.append(z)
        EF += f / len(ords)
        for k in range(N + 1):
            h = Z[k] - phi[k] * x0 - f[k]; Hh[k] += h.T @ h / len(ords); Hf[k] += f[k].T @ f[k] / len(ords)
        Ht += (tr * lev[:, None]).T @ tr / n ** 2 / len(ords)
    return Hh, Hf, Ht, EF


def part_one(pool):
    """Worst case over (x, table) of E|f|^2/G, E|h|^2/(r G) and of the bound of the table, for the constants of the theorem."""
    rng = np.random.default_rng(2); jobs = []; names = []
    for c in (1.70807, 6.0):
        for n, b, D, sp in [(6, 1, 1, 0), (6, 1, 3, 0), (6, 2, 2, 1.5), (16, 1, 2, 0), (16, 4, 4, 0), (32, 1, 2, 0), (32, 1, 8, 1.5), (64, 1, 2, 0), (64, 8, 4, 1.5), (128, 1, 2, 0), (128, 1, 2, 2.0)]:
            A = rng.standard_normal((n, D)) * np.exp(sp * rng.standard_normal(n))[:, None]; w, V = np.linalg.eigh(A.T @ A / n); A = A @ (V / np.sqrt(w)) @ V.T
            ords = [np.array(o) for o in orders(n, b)] if n == 6 else [rng.permutation(n) for _ in range(600)]
            jobs.append((A, b, c, ords)); names.append((c, n, b, D, sp))
    for (c, n, b, D, sp), (A, b, c, ords), (Hh, Hf, Ht, EF) in zip(names, jobs, pool.imap(forms, jobs, chunksize=1)):
        lev = (A ** 2).sum(1); Rm = (A * lev[:, None]).T @ A / n ** 2; r = np.linalg.norm(Rm, 2); m = D + n; G = np.zeros((m, m)); G[:D, :D] = Rm; G[D:, D:] = np.diag(lev) / n ** 2
        L = np.linalg.inv(np.linalg.cholesky(G)); top = lambda H: np.linalg.eigvalsh(L @ H @ L.T)[-1]
        kr = 2 * c * math.exp(2 * c); K1 = 4 * kr ** 2 * math.exp(4 * c); X = np.zeros((m, m)); X[:D, :D] = Rm; CN = consts(c, n // b)[1]
        print(f"c={c:<7} n={n:<3} b={b} D={D} spread={sp}: r={r:.3f} sup E|f|^2/G {max(top(h) for h in Hf):7.2f} (K1 {K1:.1e})  sup E|h|^2/(rG) {max(top(h) for h in Hh)/r:9.2f}"
              f"  sup (E Theta' - 2 C_N <x,Rx>)/(r(1+log N)G) {top(Ht - 2*CN*X)/r/(1+math.log(n//b)):7.2f}" + (f"  max |E f| {np.abs(EF).max():.0e}" if n == 6 else ""), flush=True)


def part_two(pool):
    print("rows with R = r I exactly, step at the zero of phi_N; law sqrt(C_N Lambda_N r), and with the centring term: sqrt(Lambda_N (C_N r - meanphi^2/n))")
    for n, D, b in [(1024, 2, 1), (1024, 2, 4), (4096, 2, 4), (4096, 8, 4), (4096, 32, 4), (16384, 32, 16), (65536, 32, 32), (16384, 128, 16), (65536, 128, 32)]:
        N = n // b; c = zero(min(N, 1024)); _, C, L, mp = consts(c, min(N, 1024)); r = D / n; g, se = rate(pool, frame(n, D), b, c, 8, 2)
        print(f"n={n:<6} D={D:<4} b={b:<3} r=1/{n//D:<5}: simulated {g:7.3f} +- {se:.3f}   law {0.5*math.log(C*L*r):7.3f}   centred {0.5*math.log(L*(C*r-mp**2/n)):7.3f}", flush=True)
    A = np.ones((64, 1)); g = simulate((A, 1, zero(64), 3, 4, 0, "plain")).mean(1); print("D=1, all rows equal (r = 1/n, n r = 1): E|x|^2 per pass", g)


def rjob(a): return math.log(recursion(*a))


def part_rec(pool):
    n, b = 8192, 16; rng = np.random.default_rng(3)
    for D, cs in [(64, (1, 1.71, 2.5, 4, 8, 16, 48)), (254, (1, 1.71, 2.5, 4, 5, 6.4, 8, 24))]:
        A = gaussian(n, D, rng); r = (D + 2) / (n + 2)
        th = pool.map(rjob, [(c, r, 160) for c in cs]); si = [rate(pool, A, b, c, 8, 2, S=2)[0] for c in cs]
        print(f"r=1/{1/r:.0f}: c {cs}\n  simulated {np.round(si, 2)}\n  recursion {np.round(th, 2)}", flush=True)
    for r in (1 / 8, 1 / 16, 1 / 32, 1 / 64):
        f = lambda k, N=400: rjob((k / r, r, N)); ks = np.linspace(1.3, 1.75, 16); v = np.array(pool.map(rjob, [(k / r, r, 400) for k in ks])); i = np.argmax(v > 0)
        k = ks[i - 1] - v[i - 1] * (ks[i] - ks[i - 1]) / (v[i] - v[i - 1]); s = 400 * r
        print(f"largest stable c r, recursion with 400 blocks, r=1/{1/r:.0f}: {k:.3f}; block formula {brentq(lambda k: s/(s+1)*rho1(k)-1, .1, 2-1e-12)*s/(s+1):.3f}", flush=True)
    for r in (1e-2, 1e-3, 1e-4):
        cs = np.concatenate([[1.65, 1.68, 1.70, 1.71, 1.72, 1.74], np.geomspace(3, 100, 34)]); v = np.array(pool.map(rjob, [(c, r, 300) for c in cs], chunksize=2)); i = 6 + np.argmax(v[6:20]); j = i + np.argmin(v[i:])
        print(f"r={r:.0e}: first valley {v[:6].min():.2f}, bump {v[i]:.2f} at {cs[i]:.1f}, second {v[j]:.2f} at {cs[j]:.1f}; laws {math.log(.19344*r**.5):.2f}, {math.log(.856*r**.6):.2f} at {1.1415*r**-.4:.1f}", flush=True)
    A = gaussian(16384, 64, rng)
    for k in (0.2, 0.5, 1.1, 1.5): print(f"long steps, n=16384 D=64 b=16 kappa'={k}: simulated {rate(pool, A, 16, k*16384/(66+15), 6, 2, S=2)[0]:.2f}, block formula {math.log(66/81*rho1(k)):.2f}", flush=True)


def part_mean(pool):
    rng = np.random.default_rng(4); print("one mean curvature stored; rN = r - 1/n.  Long steps: exponent of zeta 1 (note, 'the same limit') or 2")
    n, D = 8192, 64; A = gaussian(n, D, rng); rN = 66 / 8194 - 1 / n
    for n, D, b, ks in [(8192, 64, 8, (0.3, 0.6, 1.0, 1.4, 1.6, 1.7, 1.9)), (8192, 16, 1, (0.5, 1.0, 1.5, 1.7, 1.9))]:
      A = gaussian(n, D, rng); rN = (D + 2) / (n + 2) - 1 / n
      for k in ks:
        lr = k / rN * b / n; g, se = rate(pool, A, b, k / rN, 6, 2, S=2 if b > 1 else 1, kind="mean")
        print(f"  D={D} b={b} kappa={k} lr={lr:.3f}: simulated {g:6.2f} +- {se:.2f}   zeta {math.log(rho1(k)):6.2f}   zeta^2 {math.log(rho2(k)):6.2f}   zeta^2 with the block term {math.log(rho2(k, lr)):6.2f}", flush=True)
    for k in ():
        g, se = rate(pool, A, 8, k / rN, 6, 2, S=2, kind="mean"); print(f"  kappa={k}: simulated {g:6.2f} +- {se:.2f}   zeta {math.log(rho1(k)):6.2f}   zeta^2 {math.log(rho2(k)):6.2f}   recursion(300) {rjob((k/rN, rN, 300, 'mean')):6.2f}", flush=True)
    for r in (1 / 456, 1 / 124, 1 / 32, 1e-3, 1e-4):
        cs = np.geomspace(2, 40, 48); v = np.array(pool.map(rjob, [(c, r, 240, "mean") for c in cs], chunksize=2)); j = np.argmin(v)
        print(f"  rN={r:.2e}: recursion least {v[j]:.2f} at c={cs[j]:.1f}; law of the note {math.log(.479*r**.75):.2f} at {(8/3/r)**.25:.1f}; with gain c r/6: {math.log(6**.25/4*r**.75):.2f} at {(6/r)**.25:.1f}", flush=True)


def heavy_maps(w, c, N):
    """One row with the share w, the rest infinitely divided: the 2 x 2 matrices (x, y) -> (x', y') for each place h of the row."""
    x = np.zeros((N, 2)); x[:, 0] = 1; y = np.zeros((N, 2)); y[:, 1] = 1; z = x.copy(); Y = np.zeros((N, 2)); new = np.zeros((N, 2)); H = np.arange(N)
    for k in range(N):
        u = z - w * (z - y) + (H == k)[:, None] * N * w * (z - y); new[k] = z[k]; z = z - c / N * (Y + (1 - k / N) * u); Y = Y + u / N
    return np.stack([z, new], 1)


def hjob(a):
    m = heavy_maps(*a); return max(abs(np.linalg.eigvals(np.einsum("hij,hkl->ikjl", m, m).reshape(4, 4) / len(m)))), max(abs(np.linalg.eigvals(m.mean(0))))


def part_heavy(pool):
    rng = np.random.default_rng(5); print("two groups of directions: a few rows alone in 4 directions")
    for n, Da, na, Db in [(8192, 4, 40, 28), (32768, 4, 40, 124), (32768, 4, 400, 28), (65536, 4, 400, 124)]:
        A = np.zeros((n, Da + Db)); A[:na, :Da] = gaussian(na, Da, rng) * math.sqrt(n / na); A[na:, Da:] = gaussian(n - na, Db, rng) * math.sqrt(n / (n - na))
        h = (A ** 2).sum(1) / n; r1 = (h ** 2).sum() / h.sum(); Aa = A[:na]; Q = (Aa @ Aa.T / n) ** 2; rs = np.linalg.eigvalsh(Q)[-1]; np.fill_diagonal(Q, 0); ro = np.linalg.eigvalsh(Q)[-1]
        print(f" n={n}: largest leverage {h.max():.3f}, r1 = D/n_eff = {r1:.4f}, r_o = {ro:.4f}, r_* = {rs:.4f}")
        for k in (0.1, 0.2, 0.5, 1.0): print(f"   c r1 = {k}: simulated {rate(pool, A, 8, k/r1, 8, 3, S=2)[0]:6.2f}   formula with r1 {math.log(rho1(k)):6.2f}   with r_o (c r_o = {k*ro/r1:.2f}) {math.log(rho1(k*ro/r1)) if k*ro/r1 < 2 else math.inf:6.2f}", flush=True)
        print(f"   c0: simulated {rate(pool, A, 8, 1.70807, 8, 2, S=4)[0]:.2f}; 0.1934 sqrt(r_*) {math.log(.19344*rs**.5):.2f}, 0.1934 sqrt(r1) {math.log(.19344*r1**.5):.2f}", flush=True)
    N = 240; cs = np.geomspace(1, 40, 60)
    for w in (.1, .03, .01, .003): print(f" one row, share {w}, at the zero of phi_N: factor / (0.19344 w) = {hjob((w, zero(N), N))[0]/(.19344*w):.3f}")
    print(" one row, c up to 1500 (N = 1500): " + "; ".join(f"w={w}: {max(math.log(a) for a, _ in pool.map(hjob, [(w, c, 1500) for c in (40, 80, 160, 400)])):.2f}" for w in (.45, .4, .3)), flush=True)
    for w in (1, .9, .7, .5, .45, .4, .3, .2, .1):
        v = np.array([math.log(a) for a, _ in pool.map(hjob, [(w, c, N) for c in cs])]); up = np.where(v > 0)[0]
        print(f" one row, share {w}: first unstable c {cs[up[0]] if len(up) else None}; largest log factor for c in [1.71, 40] {v[cs >= 1.7].max():.2f} at c={cs[cs>=1.7][v[cs>=1.7].argmax()]:.1f}; at c0 {math.log(hjob((w, 1.70807, N))[0]):.2f} (0.193 w: {math.log(.193*w):.2f})", flush=True)
    worst = []
    for w in (.1, .2, .3, .5, .7, 1.0):
        for c in (.1, .25, .5, .75, 1.0, 1.3, 2.2, 3, 4.5, 7, 12): a, m = hjob((w, c, N)); f = path(c, N)[0][N]; worst.append((math.log(a) - 2 * math.log(abs(f)), w, c, a, f * f, m * m))
    worst = [x for x in worst if abs(x[4]) > 1e-4]; worst.sort(); print(" lower bound 'factor >= phi_N(c)^2' with one heavy row; smallest log(factor / phi_N^2):"); [print(f"   {d:10.2e}  w={w} c={c}: factor {a:.4f}, phi_N^2 {f:.4f}, (mean map)^2 {m:.4f}") for d, w, c, a, f, m in worst[:6]]


def part_expo(pool):
    rng = np.random.default_rng(6); print("rule n >= 3.3 tr(A)/h_min, c = 0.3 n/tr(A): the note announces about 0.08 (-2.5)")
    for name, h, mult in [("equal", np.ones(32), 1), ("equal", np.ones(32), 4), ("equal", np.ones(32), 16), ("factor 10", np.geomspace(1, 10, 32), 1), ("factor 10", np.geomspace(1, 10, 32), 4), ("factor 10", np.geomspace(1, 10, 32), 16), ("factor 100", np.geomspace(1, 100, 32), 1), ("factor 100", np.geomspace(1, 100, 32), 8)]:
        n = int(math.ceil(mult * h.sum() / h.min() / .3 / 4)) * 4; A = gaussian(n, 32, rng, h); lo, hi = 1 / h.min(), .3 * n / h.sum()
        g = [(c, rate(pool, A, 4 if n > 2000 else 1, c, 8, 3, S=4 if n < 4000 else 2)[0]) for c in sorted({lo, math.sqrt(lo * hi), hi})]
        print(f"  {name}, n = {mult} x threshold = {n}: " + ", ".join(f"c={c:.3g} (c tr/n={c*h.sum()/n:.2f}) {v:.2f}" for c, v in g), flush=True)


    for sp, ks in ((10, (.5, 1, 1.2, 1.4)), (100, (.5, 1, 1.2))):
        h = np.geomspace(1, 1 / sp, 64); A = gaussian(16384, 64, rng, h); print(f"  long steps, spread {sp}, tr {h.sum():.1f}: " + ", ".join(f"kappa={k}: {rate(pool, A, 16, k*16384/h.sum(), 7, 3, S=2)[0]:.2f}" for k in ks), flush=True)
    print("second moment wrong by 20 %, or by half in one direction: c = 1.7 against kappa' = 0.2")
    for n, D, b in ((8192, 254, 16), (16384, 18, 16)):
        for name, h in (("20 %", np.linspace(.8, 1.2, D)), ("one direction at 0.5", np.r_[.5, np.ones(D - 1)])):
            A = gaussian(n, D, rng, h); print(f"  r=1/{(n+2)/(D+2):.0f}, {name}: c=1.7 {rate(pool, A, b, 1.7, 9, 4, S=2)[0]:.2f}; kappa'=0.2 {rate(pool, A, b, .2*n/(b+D+1), 9, 4, S=2)[0]:.2f}", flush=True)
    low = []                                                                                 # exact second moment of all orders, one unknown
    for t in range(150):
        n = 5; a = np.exp(rng.choice([.3, 1, 2]) * rng.standard_normal(n)); a /= np.sqrt(np.mean(a ** 2)); c = float(rng.choice([.3, .6, 1, 2, 3, 5])); N = n; L = []
        for o in itertools.permutations(range(n)):
            x0 = np.eye(n + 1)[0]; t0 = np.eye(n + 1)[1:]; tt = t0.copy(); z = x0.copy()
            for k, i in enumerate(o): s = a[i] * z; g = a @ tt / n + (1 - k / n) * a[i] * (s - tt[i]); z = z - c / N * g; tt[i] = s
            L.append(np.vstack([z, tt]))
        L = np.array(L); m2 = np.einsum("hij,hkl->ikjl", L, L).reshape((n + 1) ** 2, -1) / len(L); low.append((max(abs(np.linalg.eigvals(m2))) / path(c, N)[0][N] ** 2, c, np.sort(a ** 2)[-1] / n, path(c, N)[0][N]))
    low.sort(); print("  factor / phi_N^2, n = 5, b = 1, one unknown, all 120 orders, 150 random cases, smallest:"); [print(f"    {x:.4f} at c={c}, largest leverage {l:.2f}, phi_N {f:.3f}") for x, c, l, f in low[:4]]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--part", nargs="+", default=["id", "one", "two", "rec", "mean", "heavy", "expo"]); a = ap.parse_args()
    with Pool(min(8, len(os.sched_getaffinity(0)))) as pool:
        for p in a.part: print(f"== {p}", flush=True); globals()["part_" + p](pool)
