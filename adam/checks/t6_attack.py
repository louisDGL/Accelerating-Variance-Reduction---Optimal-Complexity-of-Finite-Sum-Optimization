#!/usr/bin/env python3
"""T6 attack (numerical adversary): independent checks of note paper/adam/notes/t6_matrix_family.tex.

Own code: nothing is imported from adam/checks/t6_matrix.py (its stored records are only read for comparison).

Sections (run from the repository root; each prints the numbers it produces):
  c1x1   : the scalar constant C(beta1, beta2) (1 x 1 case, Gaussian lags) by a Laplace-transform quadrature,
           against the T2 values quoted by the note and the note's own 1 x 1 chain (Theorem two (d)); the claimed
           expansion a1 + a2 = (c/2)(1 + c + 3 s2 - 6 d2/c) + O((1-beta2)^3) (last line of Theorem lim), with a fit
           of the exponent of the error; the general formula (eq:second) evaluated at m = n = 1.
  system : brute-force Gram matrix of the two symmetrized invariant 4-tensors (the linear system of Theorem two
           (a)); paper I's constants at beta1 = beta2 = 0 against formula (eq:a12) (Theorem two (c)); Lemma bound
           on random adversarial matrices.
  gauss  : own Monte Carlo of (j, a1, a2) of Table tab:gauss for six configurations.
  sim    : zeros of the simulated stationary mean field for two DISCRETE (lattice, finitely supported) noise laws:
             'disc'  z = d Q + (E - <E,Q> Q), d two-point centred skewed (values 3, -1/3, P(3) = 0.1, kappa = 8/3),
                     E Rademacher entries: covariance I, E[z |z|^2] = kappa Q, E[z z^T z] = kappa Q Q^T Q;
             'rank1' z = x y^T, x, y with i.i.d. entries of the same two-point law: covariance I,
                     E[z |z|^2] = E[z z^T z] = kappa^2 * ones;
           batch sizes 1 (Theorem lim, formula fixedb: "any b, any noise law") and 8, 32 (first-order law).
  lag    : Proposition lag (a), (b) and the factor beta1 (momentum before the whitening), 'disc' law, b = 1.

Provenance of adam/results/t6_attack.json (2026-12-22, through the cluster helper, 28 cores):
  python3 adam/tools/cluster.py run -c 28 -t 18 -- python3 -u adam/checks/t6_attack.py \
      --sec recheck,sim,lag,gauss,c1x1,system --simwhich b1,b8 --workers 28 --out adam/results/t6_attack.json
  (the section "layout" was run separately, 16 cores: --sec layout --workers 16; result j 0.537438(32),
  a1 -0.011391(21), a2 0.069716(23); the note's script rerun with --seed 55555 gave j 0.537457(28), a2 0.069698(27)).
Usage: OPENBLAS_NUM_THREADS=1 nice -n 19 python3 adam/checks/t6_attack.py --sec c1x1,system,gauss,sim,lag
       (--quick divides the Monte Carlo sizes by 4; --out FILE writes the JSON records).
Standardized units: gamma = sqrt(b) G / sigma (sigma = 1); the first-order law reads
gamma* = (a1 A + a2 B)/sqrt(b) with A = E[z |z|^2], B = E[z z^T z] of the per-sample law.
"""
import argparse, json, math, os, sys, time
import numpy as np

PI_HI = 0.1
A_HI = math.sqrt((1 - PI_HI) / PI_HI)        # 3
A_LO = math.sqrt(PI_HI / (1 - PI_HI))        # 1/3
KAPPA = PI_HI * A_HI ** 3 - (1 - PI_HI) * A_LO ** 3   # 8/3
REC = {}
POOL = None


def POOL_MAP(f, tasks):
    return POOL.map(f, tasks) if POOL is not None else [f(t) for t in tasks]


def cmix(b1, b2):
    return (1 - b1) * (1 - b2) / (1 - b1 * b2)


def expo(rule):
    return (0.25, 0.25) if rule == "S" else (0.5, 0.0)


def spow(S, p):
    lam, V = np.linalg.eigh(S)
    return (V * (lam ** p)[..., None, :]) @ np.swapaxes(V, -1, -2), lam.min()


def Qmat(m, n, seed=4242):
    rng = np.random.default_rng(seed + 10 * m + n)
    U, _ = np.linalg.qr(rng.standard_normal((m, m)))
    V, _ = np.linalg.qr(rng.standard_normal((n, n)))
    s = np.array({2: [0.85, 0.53], 3: [0.75, 0.55, 0.37]}[m]); s = s / np.linalg.norm(s)
    S = np.zeros((m, n)); S[np.arange(m), np.arange(m)] = s
    return U @ S @ V.T


# --------------------------------------------------------------------------------------------------------------
# c1x1
# --------------------------------------------------------------------------------------------------------------
def C_scalar(b1, b2):
    """a1 + a2 = -t_A/(6 j) for m = n = 1, Gaussian lags, by 1/sqrt(v) = pi^-1/2 int lam^-1/2 exp(-lam v)."""
    from scipy import integrate
    if b2 == 0:
        return 1.0 / 6 if b1 == 0 else float('nan')
    K = int(math.ceil(math.log(1e-18) / math.log(max(b1, b2, 1e-9)))) + 10
    k = np.arange(K)
    u = (1 - b2) * b2 ** k
    w = (1 - b1) * b1 ** k if b1 > 0 else (k == 0).astype(float)

    def P(lam):
        return math.exp(-0.5 * np.log1p(2 * lam * u).sum())

    def fj(s):
        lam = math.exp(s)
        return math.sqrt(lam) * P(lam) * float((w / (1 + 2 * lam * u)).sum())

    def ft(s):
        lam = math.exp(s)
        return math.sqrt(lam) * P(lam) * float((w * (-6 * lam * u) / (1 + 2 * lam * u) ** 2).sum())
    lo, hi = -60.0, 80.0
    pts = list(np.linspace(lo, hi, 29))
    J = sum(integrate.quad(fj, pts[i], pts[i + 1], limit=200, epsabs=0, epsrel=1e-11)[0] for i in range(len(pts) - 1))
    T = sum(integrate.quad(ft, pts[i], pts[i + 1], limit=200, epsabs=0, epsrel=1e-11)[0] for i in range(len(pts) - 1))
    return -T / (6 * J)


def second_order_note(rule, m, n, b1, b2):
    """Formula (eq:second) of the note, transcribed by hand: returns (j, a1, a2)."""
    p, q = expo(rule)
    c = cmix(b1, b2); s2 = (1 - b2) / (1 + b2); d2 = (1 - b1) * (1 - b2) ** 2 / (1 - b1 * b2 ** 2)
    jn = 1 - c * (p * (m + 1) / n + q * (n + 1) / m) + s2 * (p * (p + 1) * (m + 1) / (2 * n) + q * (q + 1) * (n + 1) / (2 * m) + 2 * p * q / (m * n))
    a2n = (c * (p / n + q / m) - d2 * (p * (p + 1) * (m + 2) / n ** 2 + q * (q + 1) * (n + 2) / m ** 2 + p * q * (m + n + 4) / (m * n))
           + c * s2 * (p * (p + 1) * (p + 2) * (2 * m + 3) / (6 * n ** 2) + q * (q + 1) * (q + 2) * (2 * n + 3) / (6 * m ** 2))
           + c * s2 * p * q * ((p + 1) * (m * n + n + 4) * m + (q + 1) * (m * n + m + 4) * n) / (2 * m ** 2 * n ** 2))
    a1n = (-d2 * (p * (p + 1) / n ** 2 + q * (q + 1) / m ** 2 + 2 * p * q / (m * n))
           + c * s2 * (p * (p + 1) * (p + 2) / (6 * n ** 2) + q * (q + 1) * (q + 2) / (6 * m ** 2)))
    j = jn / (n ** p * m ** q)
    return j, a1n / jn, a2n / jn


def sec_c1x1():
    print("== c1x1: scalar constant C(beta1, beta2) by quadrature (own code) ==")
    T2_C = {(0.0, 0.5): 0.109622, (0.0, 0.9): 0.0380745, (0.9, 0.9): 0.0220660, (0.9, 0.99): 0.00444979,
            (0.0, 0.99): 0.00483335}           # values quoted in the note's script and Table tab:cons (from note T2)
    recs = json.load(open(os.path.join("adam", "results", "t6_matrix.json")))["records"]
    out = {}
    for (b1, b2), cl in T2_C.items():
        Cq = C_scalar(b1, b2)
        ch = [r for k, r in recs.items() if r.get("kind") == "gauss" and r.get("m") == 1 and abs(r["beta1"] - b1) < 1e-12 and abs(r["beta2"] - b2) < 1e-12]
        chs = "  note chain %.6f(%.0e)" % (ch[0]["a1"], ch[0]["a1_se"]) if ch else ""
        print("  (%.2f, %.3f): quadrature %.7f   T2 value %.7f   rel.diff %+.1e%s" % (b1, b2, Cq, cl, Cq / cl - 1, chs))
        out["%g|%g" % (b1, b2)] = dict(quad=Cq, t2=cl, chain=(ch[0]["a1"] if ch else None))
    print("  beta2 -> 1 expansion (c/2)(1 + c + 3 s2 - 6 d2/c) and formula (eq:second) at m = n = 1:")
    errs = {}
    for b1 in (0.0, 0.9):
        for b2 in (0.9, 0.95, 0.98, 0.99, 0.995, 0.998):
            c = cmix(b1, b2); s2 = (1 - b2) / (1 + b2); d2 = (1 - b1) * (1 - b2) ** 2 / (1 - b1 * b2 ** 2)
            ex = 0.5 * c * (1 + c + 3 * s2 - 6 * d2 / c)
            Cq = C_scalar(b1, b2)
            jS, a1S, a2S = second_order_note("S", 1, 1, b1, b2)
            jO, a1O, a2O = second_order_note("O", 1, 1, b1, b2)
            errs.setdefault(b1, []).append((1 - b2, Cq - ex))
            print("  (%.1f, %.3f) quad %.8f  exp %.8f  err %+.2e  rel %+.2e | eq:second S %.8f O %.8f | leading c/2 rel %+.2e"
                  % (b1, b2, Cq, ex, Cq - ex, Cq / ex - 1, a1S + a2S, a1O + a2O, (0.5 * c) / Cq - 1))
            out["exp|%g|%g" % (b1, b2)] = dict(quad=Cq, expansion=ex, eqsecond_S=a1S + a2S, eqsecond_O=a1O + a2O)
    for b1, e in errs.items():
        x = np.log([t[0] for t in e[2:]]); y = np.log(np.abs([t[1] for t in e[2:]]))
        sl = np.polyfit(x, y, 1)[0]
        print("  beta1 = %.1f: fitted exponent of |quad - expansion| in (1 - beta2) over 1-beta2 in [0.002, 0.02]: %.2f (claimed 3)" % (b1, sl))
        out["exponent|%g" % b1] = sl
    REC["c1x1"] = out


# --------------------------------------------------------------------------------------------------------------
# system
# --------------------------------------------------------------------------------------------------------------
def sym3(T):
    return (T + T.transpose(0, 2, 3, 1) + T.transpose(0, 3, 1, 2) + T.transpose(0, 1, 3, 2) + T.transpose(0, 2, 1, 3)
            + T.transpose(0, 3, 2, 1)) / 6


def gram(m, n):
    N = m * n
    I = np.eye(N)
    A = np.einsum('oa,bc->oabc', I, I)                     # A[K]_o = sum_b K_{o b b}
    dm, dn = np.eye(m), np.eye(n)
    # B[K]_{ij} = sum_{k,l} K_{(ik),(lk),(lj)}
    # o=(i,j), a=(I,K), b=(L,P), c=(Qr,J): delta(i,I) delta(K,P) delta(L,Qr) delta(j,J)
    B = np.einsum('iI,KP,LR,jJ->ijIKLPRJ', dm, dn, dm, dn).reshape(N, N, N, N)
    sA, sB = sym3(A), sym3(B)
    G = np.array([[np.sum(sA * sA), np.sum(sA * sB)], [np.sum(sB * sA), np.sum(sB * sB)]])
    return G


def consts(vJ, tA, tB, m, n, G=None):
    N = m * n
    j = vJ / N
    if m == 1 or n == 1:
        return j, -(3 * tA / (N * (N + 2))) / (6 * j), float('nan')
    if G is None:
        G = gram(m, n)
    al, be = np.linalg.solve(G, np.array([tA, tB]))
    return j, -al / (6 * j), -be / (6 * j)


def sec_system():
    print("== system: Gram matrix of the symmetrized invariant tensors (brute force) ==")
    out = {}
    for (m, n) in [(2, 2), (2, 3), (3, 5)]:
        N = m * n; s = m + n + 1
        G = gram(m, n)
        Gn = (N / 3) * np.array([[N + 2, s], [s, 0.5 * (N + s + 2)]])
        print("  %dx%d: brute force %s   note %s   max rel diff %.1e" % (m, n, np.round(G, 6).tolist(), np.round(Gn, 6).tolist(),
                                                                       np.abs(G / Gn - 1).max()))
        out["%dx%d" % (m, n)] = dict(brute=G.tolist(), note=Gn.tolist())
    print("  paper I constants (twomoment.tex: a1 = 3[(K-1)(d-1) - 2(K+d+1) q]/Delta, a2 = 6[(Kd+2) q + (K-1)(d-1)]/Delta,"
          " g* = (a1 A + a2 B)/(6 sigma^2)) vs eq:a12 with j = m1/N, tA = -m1, tB = -(1+q) m1:")
    for (m, n, q) in [(2, 2, (3 * math.sqrt(2) - 2) / 7), (2, 3, 0.3933907614883295), (3, 5, 0.47)]:
        N = m * n; D = (m - 1) * (n - 1) * (m + 2) * (n + 2)
        a1I = 3 * ((m - 1) * (n - 1) - 2 * (m + n + 1) * q) / D; a2I = 6 * ((m * n + 2) * q + (m - 1) * (n - 1)) / D
        m1 = 1.0
        j, a1, a2 = consts(m1, -m1, -(1 + q) * m1, m, n, gram(m, n))
        print("  %dx%d q=%.5f: eq:a12 (%.6f, %.6f)  paper I / 6 (%.6f, %.6f)" % (m, n, q, a1, a2, a1I / 6, a2I / 6))
    # Lemma bound: ||L^-1/4 g R^-1/4||_op <= u^-1/2 whenever u g g^T <= L, u g^T g <= R
    rng = np.random.default_rng(5)
    worst = {}
    for (p, q) in [(0.25, 0.25), (0.5, 0.0), (0.35, 0.15)]:
        mx = 0
        for trial in range(20000):
            m, n = rng.integers(1, 5), rng.integers(1, 6)
            g = rng.standard_normal((m, n)) * np.exp(rng.standard_normal((m, n)) * 2)
            u = 10 ** rng.uniform(-4, 0)
            W1 = rng.standard_normal((m, m + 1)); W2 = rng.standard_normal((n, n + 1))
            L = u * g @ g.T + 10 ** rng.uniform(-8, 2) * (W1 @ W1.T) + 1e-12 * np.eye(m)
            R = u * g.T @ g + 10 ** rng.uniform(-8, 2) * (W2 @ W2.T) + 1e-12 * np.eye(n)
            D = spow(L[None], -p)[0][0] @ g @ spow(R[None], -q)[0][0]
            mx = max(mx, np.linalg.norm(D, 2) * math.sqrt(u))
        worst["%g,%g" % (p, q)] = mx
        print("  Lemma bound, (p,q)=(%.2f,%.2f): max over 20000 random cases of sqrt(u)||P[g]||_op = %.6f (claim <= 1)" % (p, q, mx))
    out["lemma_worst"] = worst
    REC["system"] = out


# --------------------------------------------------------------------------------------------------------------
# gauss: own Monte Carlo of the Gaussian constants
# --------------------------------------------------------------------------------------------------------------
def gauss_mc(m, n, rule, b1, b2, C, T, seed, ngroups=20):
    rng = np.random.default_rng(seed)
    p, q = expo(rule)
    N = m * n; s = m + n + 1
    kap = n ** -p * m ** -q
    L = np.broadcast_to(n * np.eye(m), (C, m, m)).copy()
    R = np.broadcast_to(m * np.eye(n), (C, n, n)).copy()
    burn = 0 if b2 == 0 and b1 == 0 else int(max(5 / (1 - b2) if b2 > 0 else 0, 12 / (1 - b1) if b1 > 0 else 0, 50))
    mem = b1 > 0
    if mem:
        SJ = np.zeros((C, m, n, m, n)); SA = np.zeros_like(SJ); SB = np.zeros_like(SJ)
    acc = np.zeros((C, 3)); cnt = 0
    for t in range(burn + T):
        X = rng.standard_normal((C, m, n)); XT = np.swapaxes(X, 1, 2)
        fro = np.einsum('cij,cij->c', X, X)
        YA = X * (fro - N - 2)[:, None, None]
        YB = X @ XT @ X - s * X
        if b2 > 0:
            L = b2 * L + (1 - b2) * (X @ XT)
            if q > 0:
                R = b2 * R + (1 - b2) * (XT @ X)
        if mem:
            SJ = b1 * SJ + (1 - b1) * np.einsum('cab,cij->cabij', X, X)
            SA = b1 * SA + (1 - b1) * np.einsum('cab,cij->cabij', X, YA)
            SB = b1 * SB + (1 - b1) * np.einsum('cab,cij->cabij', X, YB)
        if t < burn:
            continue
        if b2 == 0:
            U_, _, Vt = np.linalg.svd(X, full_matrices=False); PX = U_ @ Vt
        else:
            Lp = spow(L, -p)[0]
            Rq = spow(R, -q)[0] if q > 0 else None
        if not mem:
            if b2 > 0:
                PX = Lp @ X
                if q > 0:
                    PX = PX @ Rq
            vJ = np.einsum('cij,cij->c', PX, X) - kap * (fro - N)
            vA = np.einsum('cij,cij->c', PX - kap * X, YA)
            vB = np.einsum('cij,cij->c', PX - kap * X, YB)
        else:
            # sum_k w_k <L^-p X_k R^-q, Y_k> = sum (L^-p)_{ia} (R^-q)_{bj} S_{ab,ij}
            if q > 0:
                f = lambda S: np.einsum('cia,cbj,cabij->c', Lp, Rq, S, optimize=True)
            else:
                f = lambda S: np.einsum('cia,cabib->c', Lp, S)
            tr = lambda S: np.einsum('cabab->c', S)
            vJ = f(SJ) - kap * (tr(SJ) - N)
            vA = f(SA) - kap * tr(SA)
            vB = f(SB) - kap * tr(SB)
        acc[:, 0] += vJ; acc[:, 1] += vA; acc[:, 2] += vB; cnt += 1
    acc /= cnt
    grp = acc.reshape(ngroups, C // ngroups, 3).mean(1)
    G = gram(m, n)
    mean = grp.mean(0)
    est = np.array(consts(*mean, m, n, G))
    # jackknife over groups
    jk = np.array([consts(*((mean * ngroups - g) / (ngroups - 1)), m, n, G) for g in grp])
    se = np.sqrt((ngroups - 1) / ngroups * ((jk - jk.mean(0)) ** 2).sum(0))
    return est, se, C * T


def gauss_task(args):
    k, ref, scale = args
    m, n, rule, b1, b2 = k
    C = 20000 if m * n <= 6 else 8000
    T = int(scale * (600 if b1 == 0 else 300))
    t0 = time.time()
    est, se, ns = gauss_mc(m, n, rule, b1, b2, C, T, seed=31337 + 7 * m + n + int(100 * b2) + int(10 * b1))
    return k, ref, est.tolist(), se.tolist(), ns, time.time() - t0


def sec_gauss(scale):
    print("== gauss: own Monte Carlo of (j, a1, a2), Table tab:gauss ==")
    table = {  # note's values (j, a1, a2) with standard errors
        (2, 2, 'S', 0.0, 0.0): ((0.572933, 34e-6), (-0.068879, 46e-6), (0.182635, 55e-6)),
        (2, 2, 'S', 0.0, 0.9): ((0.675891, 30e-6), (-0.001223, 11e-6), (0.022122, 12e-6)),
        (2, 3, 'O', 0.0, 0.9): ((0.560822, 23e-6), (-0.0005521, 5.3e-6), (0.0153256, 6.2e-6)),
        (2, 3, 'S', 0.0, 0.5): ((0.537433, 30e-6), (-0.011375, 18e-6), (0.069699, 22e-6)),
        (3, 5, 'S', 0.0, 0.9): ((0.486348, 12e-6), (-0.0003597, 2.2e-6), (0.0119188, 3.1e-6)),
        (3, 5, 'O', 0.0, 0.5): ((0.406713, 11e-6), (-0.0035699, 5.2e-6), (0.0398186, 8.1e-6)),
        (2, 2, 'S', 0.9, 0.9): ((0.698226, 17e-6), (-0.0004378, 4.2e-6), (0.0121492, 4.3e-6)),
    }
    out = {}
    tasks = [(k, ref, scale) for k, ref in table.items()]
    for k, ref, est, se, ns, dt in POOL_MAP(gauss_task, tasks):
        m, n, rule, b1, b2 = k
        zs = [(est[i] - ref[i][0]) / math.hypot(se[i], ref[i][1]) for i in range(3)]
        print("  %dx%d %s (%.1f,%.2f): j %.6f(%.0f) [note %.6f]  a1 %.6f(%.0f) [note %.6f]  a2 %.6f(%.0f) [note %.6f]  z = %+.1f %+.1f %+.1f  (%d samples, %.0f s)"
              % (m, n, rule, b1, b2, est[0], se[0] * 1e6, ref[0][0], est[1], se[1] * 1e6, ref[1][0], est[2], se[2] * 1e6, ref[2][0],
                 zs[0], zs[1], zs[2], ns, dt))
        out["%dx%d|%s|%g|%g" % k] = dict(est=list(est), se=list(se), note=[r[0] for r in ref], z=zs, samples=ns)
    REC["gauss"] = out


# --------------------------------------------------------------------------------------------------------------
# sim: zeros of the stationary mean field for discrete noise
# --------------------------------------------------------------------------------------------------------------
def draw(rng, law, C, m, n, b, Q):
    if law == "disc":
        K = rng.binomial(b, PI_HI, C)
        d = (A_HI * K - A_LO * (b - K)) / math.sqrt(b)
        E = (2.0 * rng.binomial(b, 0.5, (C, m, n)) - b) / math.sqrt(b)
        pr = np.einsum('cij,ij->c', E, Q)
        return E + (d - pr)[:, None, None] * Q
    if law == "rank1":
        Z = np.zeros((C, m, n))
        for _ in range(b):
            x = np.where(rng.random((C, m)) < PI_HI, A_HI, -A_LO)
            y = np.where(rng.random((C, n)) < PI_HI, A_HI, -A_LO)
            Z += x[:, :, None] * y[:, None, :]
        return Z / math.sqrt(b)
    raise ValueError(law)


def third(law, m, n, b, Q):
    """(A, B) = (E[xi |xi|^2], E[xi xi^T xi]) in standardized units."""
    if law == "disc":
        return KAPPA * Q / math.sqrt(b), KAPPA * Q @ Q.T @ Q / math.sqrt(b)
    o = np.ones((m, n)) * KAPPA ** 2 / math.sqrt(b)
    return o, o


def field(m, n, rule, b1, b2, b, gam, law, seed, C, T, mode="same", ngroups=16, Q=None, cv2=True):
    rng = np.random.default_rng(seed)
    p, q = expo(rule)
    kap = n ** -p * m ** -q
    kL = -p * n ** (-p - 1) * m ** (-q); kR = -q * n ** (-p) * m ** (-q - 1)
    A3, B3 = third(law, m, n, b, Q)
    c = cmix(b1, b2)
    coup = {"same": c, "before": b1 * c, "after": 0.0}[mode]
    mean2 = coup * (kL * ((m + 1) * gam + B3) + kR * ((n + 1) * gam + B3))
    Lbar = n * np.eye(m) + gam @ gam.T; Rbar = m * np.eye(n) + gam.T @ gam
    M = np.broadcast_to(gam, (C, m, n)).copy()
    L = np.broadcast_to(Lbar, (C, m, m)).copy(); R = np.broadcast_to(Rbar, (C, n, n)).copy()
    Dm = np.broadcast_to(kap * gam, (C, m, n)).copy() if mode == "after" else None
    CV2a = np.zeros((C, m, n))
    burn = int(max(4 / (1 - b2), 12 / (1 - b1) if b1 > 0 else 0, 50))
    acc = np.zeros((C, m, n)); cnt = 0; lmin = np.inf
    for t in range(burn + T):
        g = gam + draw(rng, law, C, m, n, b, Q)
        gT = np.swapaxes(g, 1, 2)
        M = b1 * M + (1 - b1) * g
        Lp, Rp = L, R
        L = b2 * L + (1 - b2) * (g @ gT)
        if q > 0:
            R = b2 * R + (1 - b2) * (gT @ g)
        if mode == "same":
            Lu, Ru, H = L, R, M
        else:
            Lu, Ru = Lp, Rp
            H = M if mode == "before" else g
        Lq, lm = spow(Lu, -p)
        lmin = min(lmin, lm)
        D = Lq @ H
        if q > 0:
            D = D @ spow(Ru, -q)[0]
        cv = kL * ((Lu - Lbar) @ H)
        if q > 0:
            cv = cv + kR * (H @ (Ru - Rbar))
        if mode == "after":
            Dm = b1 * Dm + (1 - b1) * D
            CV2a = b1 * CV2a + (1 - b1) * cv
            D, cv = Dm, CV2a
        if t < burn:
            continue
        val = D - kap * (M - gam)
        if cv2:
            val = val - (cv - mean2)
        acc += val; cnt += 1
    acc /= cnt
    return acc.reshape(ngroups, C // ngroups, m, n).mean(1), lmin


def fitAB(z, law, m, n, b, Q):
    """standardized zero -> coefficients on (A, B) of the per-sample law: gamma* = (a1 A + a2 B)/sqrt(b)."""
    A3, B3 = third(law, m, n, b, Q)
    if law == "rank1":
        return float((z * B3).sum() / (B3 * B3).sum()), float('nan')
    X = np.stack([A3.ravel(), B3.ravel()], 1)
    co = np.linalg.lstsq(X, z.ravel(), rcond=None)[0]
    return float(co[0]), float(co[1])


def find_zero(m, n, rule, b1, b2, b, law, C, T, seed, mode="same", g1=None, cv2=True):
    Q = Qmat(m, n)
    F0, l0 = field(m, n, rule, b1, b2, b, np.zeros((m, n)), law, seed, C, T, mode, Q=Q, cv2=cv2)
    f0 = F0.mean(0)
    if g1 is None or np.linalg.norm(g1) == 0:
        g1 = -f0 / (n ** -expo(rule)[0] * m ** -expo(rule)[1])
    F1, l1 = field(m, n, rule, b1, b2, b, g1, law, seed, C, T, mode, Q=Q, cv2=cv2)
    f1 = F1.mean(0)
    jh = float(((f1 - f0) * g1).sum() / (g1 * g1).sum())
    z1 = g1 - f1 / jh
    F2, l2 = field(m, n, rule, b1, b2, b, z1, law, seed, C, T, mode, Q=Q, cv2=cv2)
    f2 = F2.mean(0)
    z2 = z1 - f2 / jh
    zg = z1[None] - F2 / jh
    fits = np.array([fitAB(z, law, m, n, b, Q) for z in zg])
    a = fitAB(z2, law, m, n, b, Q)
    se = fits.std(0, ddof=1) / math.sqrt(len(zg))
    # residual of the field at z1 relative to its group noise, and part of z2 outside span(A, B)
    A3, B3 = third(law, m, n, b, Q)
    X = np.stack([A3.ravel(), B3.ravel()], 1)
    res = z2.ravel() - X @ np.linalg.lstsq(X, z2.ravel(), rcond=None)[0]
    rese = np.linalg.norm((zg - zg.mean(0)).reshape(len(zg), -1), axis=1).mean() / math.sqrt(len(zg))
    return dict(a=a, se=se.tolist(), jhat=jh, step=float(np.linalg.norm(z2 - z1) / np.linalg.norm(z2)),
                offspan=float(np.linalg.norm(res) / np.linalg.norm(z2)), offspan_noise=float(rese / np.linalg.norm(z2)),
                lmin=float(min(l0, l1, l2)), f0=fitAB(f0, law, m, n, b, Q), z=z2.tolist())


NOTE_GAUSS = {  # (a1, a2) of Table tab:gauss, for the comparisons at b = 8, 32
    (2, 3, 'S', 0.0, 0.9): (-0.0008515, 0.0184000), (2, 2, 'S', 0.0, 0.9): (-0.001223, 0.022122),
    (2, 3, 'O', 0.9, 0.99): (-0.00000609, 0.00151600), (2, 3, 'S', 0.0, 0.5): (-0.011375, 0.069699)}


def simb1_task(args):
    (law, m, n, rule, b1, b2), scale = args
    p, q = expo(rule)
    lead = cmix(b1, b2) * (p / n + q / m)
    Q = Qmat(m, n)
    A3, B3 = third(law, m, n, 1, Q)
    T = int(scale * (1500 if b2 < 0.999 else 1200))
    C = 3200 if m * n <= 6 else 1600
    t0 = time.time()
    r = find_zero(m, n, rule, b1, b2, 1, law, C, T, seed=9000 + int(1000 * b2) + 3 * m + n + (rule == "O"), g1=lead * B3)
    r.update(lead=lead, chains=C, steps=T)
    return (law, m, n, rule, b1, b2), r, time.time() - t0


def simb8_task(args):
    key, b, scale = args
    m, n, rule, b1, b2 = key
    a1n, a2n = NOTE_GAUSS[key]
    Q = Qmat(m, n)
    A3, B3 = third("disc", m, n, b, Q)
    T = int(scale * 1500); C = 3200
    t0 = time.time()
    r = find_zero(m, n, rule, b1, b2, b, "disc", C, T, seed=7700 + b + 3 * m + n + int(100 * b2), g1=(a1n * A3 + a2n * B3) / math.sqrt(b))
    r.update(chains=C, steps=T)
    return key, b, r, time.time() - t0


def sec_sim(scale, which):
    out = {}
    if "b1" in which:
        print("== sim (a): batch size 1, discrete laws, against the leading law c (p/n + q/m) E[z z^T z]/sigma^2 (formula fixedb) ==")
        cases = []
        for rule in ("S", "O"):
            for b2 in (0.9, 0.99, 0.999):
                cases.append(("disc", 2, 3, rule, 0.0, b2))
        cases += [("disc", 2, 3, "S", 0.9, 0.99), ("rank1", 2, 3, "S", 0.0, 0.99), ("rank1", 2, 3, "S", 0.0, 0.999),
                  ("rank1", 2, 3, "O", 0.0, 0.99), ("disc", 3, 5, "S", 0.0, 0.99)]
        for (law, m, n, rule, b1, b2), r, dt in POOL_MAP(simb1_task, [(cs, scale) for cs in cases]):
            p, q = expo(rule)
            lead = cmix(b1, b2) * (p / n + q / m)
            C, T = r["chains"], r["steps"]
            j2, a1s, a2s = second_order_note(rule, m, n, b1, b2)
            if law == "rank1":
                msg = "a1+a2 = %.6f(%.0f)  lead %.6f  ratio %.4f +- %.4f  [Gaussian 2nd order a1+a2 %.6f]" % (
                    r["a"][0], r["se"][0] * 1e6, lead, r["a"][0] / lead, r["se"][0] / lead, a1s + a2s)
            else:
                msg = "a1 = %.6f(%.0f) a2 = %.6f(%.0f)  lead a2 %.6f  ratio a2/lead %.4f +- %.4f  a1/lead %+.4f +- %.4f  [Gaussian 2nd order (%.6f, %.6f)]" % (
                    r["a"][0], r["se"][0] * 1e6, r["a"][1], r["se"][1] * 1e6, lead, r["a"][1] / lead, r["se"][1] / lead,
                    r["a"][0] / lead, r["se"][0] / lead, a1s, a2s)
            print("  %s %dx%d %s (%.1f,%.3f) b=1: %s | step %.1e offspan %.3f (noise %.3f) lmin %.1e  [%d chains x %d steps x 3 evals, %.0f s]"
                  % (law, m, n, rule, b1, b2, msg, r["step"], r["offspan"], r["offspan_noise"], r["lmin"], C, T, dt))
            out["b1|%s|%dx%d|%s|%g|%g" % (law, m, n, rule, b1, b2)] = r
    if "b8" in which:
        print("== sim (b): discrete law 'disc', b = 8 and 32, against the first-order law with the note's Gaussian constants ==")
        keys = [(2, 3, 'S', 0.0, 0.9), (2, 2, 'S', 0.0, 0.9), (2, 3, 'S', 0.0, 0.5), (2, 3, 'O', 0.9, 0.99)]
        got = {}
        for key, b, r, dt in POOL_MAP(simb8_task, [(k, b, scale) for k in keys for b in (8, 32)]):
            got[(key, b)] = r
            m, n, rule, b1, b2 = key
            a1n, a2n = NOTE_GAUSS[key]
            print("  %dx%d %s (%.1f,%.2f) b=%d: a1 = %.6f(%.0f) [law %.6f]  a2 = %.6f(%.0f) [law %.6f]  a2/law-1 = %+.4f +- %.4f | offspan %.3f (noise %.3f) [%.0f s]"
                  % (m, n, rule, b1, b2, b, r["a"][0], r["se"][0] * 1e6, a1n, r["a"][1], r["se"][1] * 1e6, a2n,
                     r["a"][1] / a2n - 1, r["se"][1] / a2n, r["offspan"], r["offspan_noise"], dt))
            out["b%d|disc|%dx%d|%s|%g|%g" % ((b,) + key)] = r
        for key in keys:
            a1n, a2n = NOTE_GAUSS[key]
            res = {b: got[(key, b)] for b in (8, 32)}
            ex1 = (4 * res[32]["a"][0] - res[8]["a"][0]) / 3; ex2 = (4 * res[32]["a"][1] - res[8]["a"][1]) / 3
            se1 = math.hypot(4 * res[32]["se"][0], res[8]["se"][0]) / 3; se2 = math.hypot(4 * res[32]["se"][1], res[8]["se"][1]) / 3
            print("     %s extrapolation (4 a(32) - a(8))/3: a1 %.6f +- %.6f (law %.6f, %+.1f se)  a2 %.6f +- %.6f (law %.6f, %+.1f se)"
                  % (key, ex1, se1, a1n, (ex1 - a1n) / se1, ex2, se2, a2n, (ex2 - a2n) / se2))
            out["extrap|%dx%d|%s|%g|%g" % key] = dict(a1=ex1, a1_se=se1, a2=ex2, a2_se=se2)
    REC.setdefault("sim", {}).update(out)


def lag_task(args):
    (rule, b1, b2, mode), scale = args
    T = int(scale * 1500); C = 3200
    t0 = time.time()
    r = find_zero(2, 3, rule, b1, b2, 1, "disc", C, T, seed=5500 + int(100 * b2) + int(10 * b1) + (rule == "O"), mode=mode)
    return (rule, b1, b2, mode), r, time.time() - t0


def sec_lag(scale):
    print("== lag: Proposition lag, discrete law 'disc', b = 1, 2x3 (S) ==")
    out = {}
    m, n = 2, 3
    cases = [("S", 0.0, 0.9, "before"), ("S", 0.9, 0.9, "after"), ("O", 0.9, 0.9, "after"),
             ("S", 0.9, 0.9, "before"), ("S", 0.9, 0.9, "same"), ("S", 0.9, 0.99, "before"), ("S", 0.9, 0.99, "same")]
    for (rule, b1, b2, mode), r, dt in POOL_MAP(lag_task, [(cs, scale) for cs in cases]):
        print("  %s (%.1f,%.2f) %-6s: a1 = %+.6f(%.0f)  a2 = %+.6f(%.0f)  | step %.1e lmin %.1e [%.0f s]"
              % (rule, b1, b2, mode, r["a"][0], r["se"][0] * 1e6, r["a"][1], r["se"][1] * 1e6, r["step"], r["lmin"], dt))
        out["%s|%g|%g|%s" % (rule, b1, b2, mode)] = r
    for b2 in (0.9, 0.99):
        a = out["S|0.9|%g|before" % b2]; s = out["S|0.9|%g|same" % b2]
        rat = a["a"][1] / s["a"][1]
        se = abs(rat) * math.hypot(a["se"][1] / a["a"][1], s["se"][1] / s["a"][1])
        print("  ratio a2(before)/a2(same) at (0.9, %.2f): %.4f +- %.4f (claimed beta1 = 0.9 at leading order; note's simulation 0.895-0.898)" % (b2, rat, se))
        out["ratio|%g" % b2] = (rat, se)
    REC["lag"] = out


def recheck_task(args):
    kind = args[0]
    t0 = time.time()
    if kind == "gauss":
        _, k, T, seed = args
        est, se, ns = gauss_mc(*k, 20000, T, seed=seed)
        return args, dict(est=est.tolist(), se=se.tolist(), samples=ns), time.time() - t0
    if kind == "sim":
        _, key, b, T, seed = args
        m, n, rule, b1, b2 = key
        a1n, a2n = NOTE_GAUSS[key]
        A3, B3 = third("disc", m, n, b, Qmat(m, n))
        r = find_zero(m, n, rule, b1, b2, b, "disc", 3200, T, seed=seed, g1=(a1n * A3 + a2n * B3) / math.sqrt(b))
        return args, r, time.time() - t0
    _, cs, T, seed = args
    rule, b1, b2, mode = cs
    r = find_zero(2, 3, rule, b1, b2, 1, "disc", 3200, T, seed=seed, mode=mode)
    return args, r, time.time() - t0


def sec_recheck():
    """Larger, independent reruns (other seeds) of the cases that came out at 2 to 3 standard errors."""
    print("== recheck: larger reruns with other seeds ==")
    tasks = [("gauss", (2, 3, 'S', 0.0, 0.5), 2400, 424242), ("gauss", (2, 3, 'S', 0.0, 0.5), 2400, 434343)]
    for key in [(2, 3, 'S', 0.0, 0.5), (2, 3, 'O', 0.9, 0.99)]:
        for b in (8, 32, 128):
            tasks.append(("sim", key, b, 4500, 818181 + b))
    tasks += [("lag", ("S", 0.0, 0.9, "before"), 6000, 929292), ("lag", ("S", 0.9, 0.9, "after"), 6000, 939393)]
    out = {}
    for args, r, dt in POOL_MAP(recheck_task, tasks):
        if args[0] == "gauss":
            e, s = r["est"], r["se"]
            print("  gauss %s seed %d: j %.6f(%.0f) a1 %.6f(%.0f) a2 %.6f(%.0f) [note 0.537433(30) -0.011375(18) 0.069699(22)] (%d samples, %.0f s)"
                  % (args[1], args[3], e[0], s[0] * 1e6, e[1], s[1] * 1e6, e[2], s[2] * 1e6, r["samples"], dt))
            out["gauss|%d" % args[3]] = r
        elif args[0] == "sim":
            key, b = args[1], args[2]
            a1n, a2n = NOTE_GAUSS[key]
            print("  sim %s b=%d: a1 = %.6f(%.0f) [law %.6f]  a2 = %.6f(%.0f) [law %.6f]  a2/law-1 = %+.4f +- %.4f (3200 chains x %d steps, %.0f s)"
                  % (key, b, r["a"][0], r["se"][0] * 1e6, a1n, r["a"][1], r["se"][1] * 1e6, a2n, r["a"][1] / a2n - 1, r["se"][1] / a2n, args[3], dt))
            out["sim|%s|b%d" % (key, b)] = r
        else:
            print("  lag %s: a1 = %+.6f(%.0f)  a2 = %+.6f(%.0f) (3200 chains x %d steps, %.0f s)"
                  % (args[1], r["a"][0], r["se"][0] * 1e6, r["a"][1], r["se"][1] * 1e6, args[2], dt))
            out["lag|%s" % (args[1],)] = r
    REC["recheck"] = out


def layout_task(s):
    return gauss_mc(2, 3, 'S', 0.0, 0.5, 1024, 3600, seed=600000 + s, ngroups=16)[0].tolist()


def sec_layout():
    """2x3 (S) (0, 0.5) with the chain layout of the note's script (16 x 1024 chains x 3600 steps)."""
    r = np.array(POOL_MAP(layout_task, list(range(16))))
    print("== layout: own code, 16 x 1024 chains x 3600 steps: j %.6f(%.0f) a1 %.6f(%.0f) a2 %.6f(%.0f) [note 0.537433(30) -0.011375(18) 0.069699(22)]"
          % (r[:, 0].mean(), 1e6 * r[:, 0].std(ddof=1) / 4, r[:, 1].mean(), 1e6 * r[:, 1].std(ddof=1) / 4, r[:, 2].mean(), 1e6 * r[:, 2].std(ddof=1) / 4))
    REC["layout"] = r.tolist()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sec", default="c1x1,system")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--simwhich", default="b1,b8")
    ap.add_argument("--out", default="")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    if a.workers > 1:
        import multiprocessing as mp
        POOL = mp.Pool(a.workers)
    scale = 0.25 if a.quick else 1.0
    t0 = time.time()
    for s in a.sec.split(","):
        {"c1x1": sec_c1x1, "system": sec_system, "gauss": lambda: sec_gauss(scale), "sim": lambda: sec_sim(scale, a.simwhich),
         "lag": lambda: sec_lag(scale), "recheck": sec_recheck, "layout": sec_layout}[s]()
        sys.stdout.flush()
    print("total %.0f s" % (time.time() - t0))
    if a.out:
        json.dump(REC, open(a.out, "w"), indent=1, default=float)
