"""Small sanity checks for the independent reading of paper/adam/report/app_proofs.tex (seconds, one core).
Run: bash adam/tools/calc.sh -t 2 python3 adam/checks/v3_app_proofs.py"""
import itertools
import numpy as np

rng = np.random.default_rng(5)
sm = lambda z: np.exp(z - z.max()) / np.exp(z - z.max()).sum()
Cur = lambda p: np.diag(p) - np.outer(p, p)
om = lambda R: np.exp(R) - 1 - R


def rows():
    """prop:alg-row and the radius of cor:alg-radius: largest ratio (left side / bound); must be <= 1."""
    w = dict(b=0.0, c1=0.0, c2=0.0, rad=0.0, mix=0.0)
    for _ in range(20000):
        K = rng.choice([2, 3, 6])
        z, d = rng.normal(size=K) * rng.choice([0.1, 1, 4]), rng.normal(size=K) * rng.choice([0.1, 1, 3])
        if rng.random() < .5:
            d = (rng.random(K) < .5) * rng.exponential(2.0)
        R = np.ptp(d)
        if R < 1e-6:
            continue
        p, q = sm(z), sm(z + d)
        k = 1 - (p ** 2).sum()
        s = .5 * np.sqrt(min(1, 2 * k))
        nc = lambda e: np.sqrt((e ** 2 / p).sum())
        lin = Cur(p) @ d
        w["b"] = max(w["b"], nc(q - p) / (s * np.expm1(R)))
        w["c1"] = max(w["c1"], np.sqrt(d @ lin) / (s * R))
        w["c2"] = max(w["c2"], nc(q - p - lin) / (s * om(R)))
        r0, th = np.log(1 + 1 / np.sqrt(min(1, 2 * k))), rng.random()          # tau = 1/2; scale the move to the radius
        d = d * r0 / R
        q, lin = sm(z + d), Cur(p) @ d
        w["rad"] = max(w["rad"], nc(q - p) / .5)
        w["mix"] = max(w["mix"], nc(q - p - th * lin) / .5)
    print("prop row, radius (<= 1):", {a: round(float(b), 4) for a, b in w.items()})


def phi(c, N):
    f, S = 1.0, 0.0
    for k in range(N):
        g = S / N + (1 - k / N) * f
        S += f
        f -= c / N * g
    return f


def zeros():
    out = {}
    for N in list(range(1, 61)) + [100, 150, 300, 1000, 3000]:
        a, b = 0.9, 1.0
        while phi(b, N) > 0:
            b += 0.01
        a = b - 0.01 if b > 1 else 0.9
        for _ in range(40):
            m = (a + b) / 2
            a, b = (m, b) if phi(m, N) > 0 else (a, m)
        out[N] = b
    v = np.array(list(out.values()))
    print("zeros of phi_N:", {N: round(out[N], 4) for N in (1, 2, 5, 30, 100, 1000, 3000)}, "increasing:", bool((np.diff(v) > 0).all()), "max", v.max())


def step2():
    """Step 2 of thm:alg-half by enumeration: ratio left / bound, n = 6, N = 3 and N = 2."""
    worst = 0
    for N in (2, 3):
        for _ in range(20):
            a = rng.normal(size=(6, N, 2)) * rng.exponential(size=(6, 1, 1))
            a -= a.mean(0)
            tot = [np.sum(a[np.arange(6), np.argsort(pe) // (6 // N)].sum(0) ** 2) / 36 for pe in itertools.permutations(range(6))]
            worst = max(worst, np.mean(tot) / (6 / 5 / 36 * (a ** 2).sum() / N))
    print("step 2 (<= 1):", round(worst, 4))


def kappas():
    for N in (24, 50, 100, 150):
        O = np.sqrt((N - 1) * N * (2 * N - 1) / 6)
        print("N", N, "1/kappa =", round((2 * (2 * N - 1 + 2 * O) + 1) * min(.5, 5 / N), 2), end="; ")
    a = .25
    print("\nconstants of thm local:", np.exp(a) * np.expm1(2 * a) / a, np.exp(a / 2) * om(2 * a) / 2 / a ** 2)


def pairs():
    """Curvature paid pair by pair: K = 3, each weight exact when written, at three visits."""
    E = np.array([[1, -1, 0], [1, 0, -1], [0, 1, -1.]])
    P = np.array([[.499, .499, .002], [.499, .002, .499], [.002, .499, .499]])
    u = np.array([P[0, 0] * P[0, 1], P[1, 0] * P[1, 2], P[2, 1] * P[2, 2]])
    print("largest eigenvalue of a kept curvature written pair by pair, K = 3:", np.linalg.eigvalsh(E.T @ np.diag(u) @ E)[-1], "(1/2 for one C(z), K/4 =", .75, ")")


def tol(runs=30):
    """thm:alg-tol on quadratic losses, exact metric, beta1 = 1/2, theta_t U_i drawn in [0, 2 C_i] at every update (vartheta = 1), rows read again, step at 0.99 of the bound."""
    worst = -np.inf
    for _ in range(runs):
        n, D, b = 24, 4, 4
        X = rng.normal(size=(n, D)) * rng.exponential(size=(n, 1))
        a = rng.exponential(size=n)
        H = (X.T * a) @ X / n + 1e-3 * np.eye(D)
        Hi, L = np.linalg.inv(H), np.linalg.cholesky(H)
        plan = []
        for _p in range(2):                                                 # two passes, repeated; up to b/2 rows read again
            todo, order = np.ones(n, bool), rng.permutation(n)
            pos, pas = 0, []
            while pos < n:
                ex = rng.choice(n, rng.integers(0, b // 2 + 1), replace=False)
                todo[ex] = False
                blk = order[pos:pos + b - len(ex)]
                pos += len(blk)
                new = blk[todo[blk]]
                todo[new] = False
                pas.append((new, ex, len(new) + todo.sum()))
            plan.append(pas)
        P = max(map(len, plan))
        Om = max(np.sqrt(sum((u / len(nw) - 1) ** 2 for nw, _, u in pas if len(nw))) for pas in plan)
        G = 2 * P - 1 + 2 * Om
        eta = .99 / (2 * G + 1)
        W, m = rng.normal(size=D), np.zeros(D)
        T = W + .1 * rng.normal(size=(n, D))
        e0, t, e1 = np.linalg.norm(L.T @ W), 0, None
        full = int(60 / (eta * (len(plan[0]) + len(plan[1])))) + 1
        for r in range(full):
            for new, ex, u in plan[0] + plan[1]:
                tu = a * rng.choice([0., 1., 2.]) if rng.random() < .5 else a * 2 * rng.random(n)
                de = ((W - T) * X).sum(1)
                tab = a * (T * X).sum(1) + tu * de
                c = np.zeros(n)
                c[ex] = 1
                if len(new):
                    c[new] = u / len(new)
                g = (tab + c * (a - tu) * de) @ X / n + 1e-3 * W
                T[new], T[ex] = W, W
                m = .5 * m + .5 * g
                W = W - eta * Hi @ m
                t += 1
        worst = max(worst, np.log(np.linalg.norm(L.T @ W) / e0) / (t * eta))
    print("thm tol: largest log(e_T / e_0) / (T eta) over runs (negative = converges):", round(worst, 3))


rows(); zeros(); step2(); kappas(); pairs(); tol()
for N in (3, 8, 30):                                                        # prop:alg-nec: spectral radius on both sides of 2 / (3N - 2)
    f = lambda h: max(abs(np.linalg.eigvals([[1 - h * (2 * N - 1), h * (N - 1)], [1, 0]])))
    print("nec", N, f(.999 * 2 / (3 * N - 2)) < 1, f(1.001 * 2 / (3 * N - 2)) > 1, min(.5, 5 / N) > 2 / (3 * N - 2), end="; ")
print()
