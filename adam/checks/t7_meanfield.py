"""T7 of the Adam study (note paper/adam/notes/t7_visit_table.tex): the clean models of the three table estimators.

(A) Error of the estimators along a pass when the iterate moves at a constant speed: D_i = age_i h_i, ages of the real
    sampling process (simulated), against the closed forms of Proposition 3.
(B) The limit of many blocks per pass (Theorem 6): the contraction factor per pass q(c) = 1 - 2 x F(x), x = sqrt(c/2),
    F = Dawson's integral, of the visit-weighted estimator, from the closed form and from the integration of the limit
    equation; the spectral radius of the two-dimensional map of the weight-one estimator under reshuffling; exp(-c) for
    independent batches.
(C) The visit-weighted method itself on random quadratics with n rows, n growing at fixed c: distance to the limit.
(D) Linear convergence with a fresh permutation per pass at steps per pass beyond the critical one of a repeated order
    (Corollary 7 against Proposition 8): identical rows of curvature 1, b = 1, N rows; nats per pass of |W| in root mean
    square and of the typical (median) run, over passes 5 to 25, 40 runs; next to the limit -log|q(c)|.

Usage (from the repository root, on the cluster): python3 adam/checks/t7_meanfield.py      (about 20 s)
"""
import math

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar
from scipy.special import dawsn

rng = np.random.default_rng(11)


def q(c):
    x = math.sqrt(c / 2)
    return 1 - 2 * x * float(dawsn(x))


# ---------------------------------------------------------------- (A)
n, b, D, reps = 4096, 16, 4, 12
N = n // b
hbar = np.array([1.0, 0, 0, 0])
sig2 = 3.0
acc = {k: np.zeros(4) for k in ("visit", "one", "indep")}          # bias^2, variance x b (visited part exact), two parts
curve = {k: np.zeros((N, 2)) for k in ("visit", "one")}
for r in range(reps):
    xi = rng.normal(size=(n, D))
    xi -= xi.mean(0)
    xi *= math.sqrt(sig2 / (xi ** 2).sum(1).mean())
    h = hbar + xi
    last = rng.permutation(n) // b / N - 1.0                       # time of the last visit, in passes; now = j/N
    perm = rng.permutation(n)
    pos = np.empty(n, int)
    pos[perm] = np.arange(n) // b
    for j in range(N):
        t = j / N
        s = np.where(pos < j, pos / N, last)
        d = (t - s)[:, None] * h
        U = pos >= j
        u = U.sum()
        mU = d[U].mean(0)
        vU = ((d[U] - mU) ** 2).sum(1).mean() * (u - b) / (u - 1)
        bias = -d[~U].sum(0) / n
        curve["visit"][j] += [bias @ bias / reps, (u / n) ** 2 * vU / reps]
        bias1 = bias + (1 - u / n) * mU
        curve["one"][j] += [bias1 @ bias1 / reps, vU / reps]
age = np.zeros(n)                                                  # independent batches: stationary ages
A2 = A1 = 0.0
for t in range(12 * N):
    B = rng.choice(n, b, replace=False)
    if t >= 6 * N:
        A1 += age.mean() / (6 * N)
        A2 += (age ** 2).mean() / (6 * N)
    age += 1.0 / N
    age[B] = 1.0 / N
hb2 = float(hbar @ hbar)
print(f"(A) constant-speed model, n = {n}, b = {b}, |hbar|^2 = {hb2}, sigma_h^2 = {sig2}, averages over a pass")
print(f"    visit : bias^2 {curve['visit'][:, 0].mean():.4f} (closed form 1/20 = {hb2 / 20:.4f});  b x variance "
      f"{curve['visit'][:, 1].mean():.4f} (41/180 sigma^2 + 1/36 |hbar|^2 = {41 / 180 * sig2 + hb2 / 36:.4f})")
print(f"    weight one, reshuffled: bias^2 {curve['one'][:, 0].mean():.4f} (31/120 = {31 / 120 * hb2:.4f});  b x variance "
      f"{curve['one'][:, 1].mean():.4f} (7/6 sigma^2 + 1/12 |hbar|^2 = {7 / 6 * sig2 + hb2 / 12:.4f})")
print(f"    independent batches: bias 0; mean age {A1:.3f} (1), mean squared age {A2:.3f} (2), so b x variance = "
      f"2 sigma^2 + |hbar|^2 = {2 * sig2 + hb2:.3f}")
print(f"    ratios of the variance factors of sigma_h^2: weight one / visit {(7 / 6) / (41 / 180):.2f}, independent / visit "
      f"{2 / (41 / 180):.2f}; of the squared bias, weight one / visit {(31 / 120) / (1 / 20):.2f}")


# ---------------------------------------------------------------- (B)
def q_ode(c, m=20000):
    """W' = -c ((1 - s) W + Y), Y' = W on [0, 1], W(0) = 1, Y(0) = 0; classical Runge-Kutta."""
    f = lambda s, w, y: (-c * ((1 - s) * w + y), w)
    w, y, h = 1.0, 0.0, 1.0 / m
    for i in range(m):
        s = i * h
        k1 = f(s, w, y)
        k2 = f(s + h / 2, w + h / 2 * k1[0], y + h / 2 * k1[1])
        k3 = f(s + h / 2, w + h / 2 * k2[0], y + h / 2 * k2[1])
        k4 = f(s + h, w + h * k3[0], y + h * k3[1])
        w += h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        y += h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
    return w


def map_one(c):
    """Weight one under reshuffling: Y'' + c Y' + c Y = c a s, Y(0) = 0, Y'(0) = W; (W, a) -> (Y'(1), Y(1)), a = mean of
    the iterate over the previous pass. Returns the 2 x 2 matrix."""
    disc = complex(c * c - 4 * c) ** 0.5
    s1, s2 = (-c + disc) / 2, (-c - disc) / 2
    M = np.zeros((2, 2))
    for col, (w0, a) in enumerate(((1.0, 0.0), (0.0, 1.0))):
        # Y = a (s - 1) + A e^{s1 s} + B e^{s2 s}: A + B = a, s1 A + s2 B = w0 - a
        A = (w0 - a - s2 * a) / (s1 - s2)
        B = a - A
        M[0, col] = (a + s1 * A * np.exp(s1) + s2 * B * np.exp(s2)).real
        M[1, col] = (A * np.exp(s1) + B * np.exp(s2)).real
    return M


def rho_one(c):
    return float(np.abs(np.linalg.eigvals(map_one(c))).max())


print("(B) factor per pass on a direction of curvature c per pass")
print("     c      visit q(c)   (ode)      |q|     weight one   independent e^-c")
for c in (0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.51, 8.0, 16.0, 64.0):
    o = q_ode(c) if c <= 16 else float("nan")
    print(f"  {c:6.2f}  {q(c):+10.5f}  {o:+10.5f}  {abs(q(c)):8.5f}  {rho_one(c + 1e-9):8.5f}   {math.exp(-c):10.3e}")
c0 = brentq(q, 1.0, 2.5)
mn = minimize_scalar(q, bounds=(2, 8), method="bounded", options={"xatol": 1e-10})
c1 = brentq(lambda c: q(c) + mn.fun, 0.1, c0)
print(f"    zero of q: c0 = {c0:.5f}; minimum of q: {mn.fun:.5f} at c = {mn.x:.4f}; |q| <= {-mn.fun:.5f} for c >= {c1:.5f}: "
      f"at least {-math.log(-mn.fun):.4f} nats per pass; passes for a factor 1e-6 of the gap: "
      f"{math.log(1e6) / (2 * -math.log(-mn.fun)):.2f}")
grid = np.exp(np.linspace(math.log(0.05), math.log(400), 4000))
v = np.array([rho_one(c + 1e-9) for c in grid])
i = int(v.argmin())
print(f"    weight one: smallest spectral radius over c in [0.05, 400]: {v[i]:.5f} at c = {grid[i]:.3f} "
      f"({-math.log(v[i]):.4f} nats per pass); at c = 400: {v[-1]:.5f} (limit 1/e = {math.exp(-1):.5f})")
sup = max(float(np.abs(1 - 2 * x * dawsn(x))) for x in np.linspace(math.sqrt(c1 / 2), 60, 200001))
print(f"    sup of |q| over c in [{c1:.4f}, 7200] on a grid of 200001 points: {sup:.5f}")
for lo in (0.25, 0.5, 1.0, c1):
    print(f"    worst direction when the curvatures per pass fill [{lo:.3f}, inf): visit "
          f"{max(abs(q(lo)), -mn.fun):.4f}, weight one {v[grid >= lo].max():.4f}")


# ---------------------------------------------------------------- (C)
def run(n, b, c, K, seed):
    r = np.random.default_rng(seed)
    D = 3
    A = r.normal(size=(n, D)) * np.array([1.6, 1.0, 0.5])          # H_i = a_i a_i^T, heterogeneous rows
    e = r.normal(size=n)
    H = A.T @ A / n
    ws = np.linalg.solve(H, A.T @ e / n)
    W = ws + np.array([1.0, 1.0, 1.0])
    J, Jbar = np.zeros((n, D)), np.zeros(D)
    N = n // b
    out = [W - ws]
    for k in range(K):
        perm = r.permutation(n)
        for j in range(N):
            B = perm[j * b:(j + 1) * b]
            G = A[B] * (A[B] @ W - e[B])[:, None]
            dl = (G - J[B]).sum(0)
            g = Jbar + (1 - j / N) / b * dl
            Jbar = Jbar + dl / n
            J[B] = G
            W = W - c / N * g
        out.append(W - ws)
    return np.array(out), H


print("(C) the method on a random quadratic (rank-one rows, D = 3, empty table, b = 8, P = I, no ridge), 4 passes, "
      "root mean square over 8 seeds of max_k |W_k - limit_k|")
for c in (1.0, 3.0):
    line = []
    for n in (512, 2048, 8192, 32768):
        err = []
        for s in range(8):
            o, H = run(n, 8, c, 4, s)
            h, E = np.linalg.eigh(H)
            Q = E @ np.diag([q(c * x) for x in h]) @ E.T
            lim = [o[0]]
            for k in range(4):
                lim.append(Q @ lim[-1])
            err.append(np.abs(o - np.array(lim)).max())
        line.append((n, math.sqrt(np.mean(np.square(err)))))
    print(f"    c = {c}: " + ", ".join(f"n={a}: {x:.4f}" for a, x in line)
          + f"; slope of log error in log n {np.polyfit(np.log([a for a, _ in line]), np.log([x for _, x in line]), 1)[0]:.2f}")


# ---------------------------------------------------------------- (D)
def fresh(N, c, runs, passes, same, seed=5):
    """runs independent copies at once; W and the table entries are numbers (curvature 1, optimum 0)."""
    r = np.random.default_rng([seed, N])
    W, J, Jb = np.ones(runs), np.zeros((runs, N)), np.zeros(runs)
    J[:] = 1.0                                                     # table filled at W_0 (the empty one has J = 0 = optimum)
    Jb[:] = 1.0
    a, out = np.arange(runs), [np.abs(W)]
    fixed = np.argsort(r.random((runs, N)), axis=1)
    for k in range(passes):
        perm = fixed if same else np.argsort(r.random((runs, N)), axis=1)
        for j in range(N):
            i = perm[:, j]
            d = W - J[a, i]
            g = Jb + (1 - j / N) * d
            Jb = Jb + d / N
            J[a, i] = W
            W = W - c / N * g
        Jb = J.mean(1)
        out.append(np.abs(W))
    return np.array(out)


print("(D) identical rows, visit weight: nats per pass, root mean square / median run; [limit]; negative: divergence")
for c in (8.0, 32.0, 64.0):
    line = []
    for N in (32, 128, 512, 2048):
        o = fresh(N, c, 40, 25, False) + 1e-300
        s = fresh(N, c, 2, 25, True) + 1e-300
        rms = np.sqrt((o ** 2).mean(1))
        line.append(f"N={N}: {math.log(rms[5] / rms[25]) / 20:.3f} / {math.log(np.median(o[5]) / np.median(o[25])) / 20:.3f}"
                    f" (same order {math.log(np.median(s[5]) / np.median(s[25])) / 20:+.3f})")
    print(f"    c = {c:4.0f} [{-math.log(abs(q(c))):.3f}]  " + "; ".join(line))
