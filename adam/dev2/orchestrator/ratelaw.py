"""Rate per pass of the visit-weighted table estimator on whitened quadratics: how it depends on the step per pass c and
on the number of unknowns per row r = D/n. Simulation against the leading-order law
   log contraction of E|x|^2 per pass ~ log(r Lambda(c)),  Lambda(c) = c^2 int int kappa_t(t')^2 dt' dt
(sketch of the orchestrator, 24 Dec 2026). Usage: python3 ratelaw.py [seeds]"""
import sys
import numpy as np

SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 3


def G_table(c, m=400):
    """G(t, s) = 1 - c (1-s) exp(-c (1-s)^2/2) int_{1-t}^{1-s} exp(c z^2/2) dz on a midpoint grid (t >= s)."""
    z = (np.arange(m) + 0.5) / m                     # times
    y = 1.0 - z                                      # 1 - time, decreasing
    # E(a, b) = int_a^b exp(c (u^2 - b^2)/2) du, computed by cumulative trapezoid in a stable form
    G = np.zeros((m, m))
    for j in range(m):                               # s = z[j], b = y[j]
        b = y[j]
        u = np.linspace(0, b, 801)
        f = np.exp(c * (u * u - b * b) / 2)
        F = np.concatenate([[0], np.cumsum((f[1:] + f[:-1]) / 2 * (u[1] - u[0]))])
        a = np.minimum(y[j:], b)
        G[j:, j] = 1 - c * b * (F[-1] - np.interp(a, u, F))
    return z, G


def Lam(c, m=400):
    z, G = G_table(c, m)
    h = 1.0 / m
    I = np.cumsum(G[:, ::-1], axis=1)[:, ::-1] * h   # I_t(s) = int_s^t G(t, sigma) dsigma
    B = np.tril(I + (1 - z)[None, :] * G)
    A = I[:, :1] - B
    return c * c * (A ** 2).mean(axis=1).mean(), c * c * (A[-1] ** 2).mean()


def sim(n, D, b, c, passes, seed):
    rng = np.random.default_rng([seed, n, D, b])
    X = rng.standard_normal((n, D))
    q, _ = np.linalg.qr(X)
    X = q * np.sqrt(n)                               # X^T X / n = I
    N = n // b
    x = rng.standard_normal(D); x /= np.linalg.norm(x)
    T = np.zeros(n)                                  # table: a_i^T x at the last visit
    J = np.zeros(D)
    end, path = [], []
    # start from a full table at a point of norm one (the first pass is then like the others)
    T[:] = X @ x; J[:] = X.T @ T / n
    for k in range(passes):
        perm = rng.permutation(n)
        s = 0.0
        for t in range(N):
            idx = perm[t * b:(t + 1) * b]
            u = n - t * b
            Xi = X[idx]
            d = Xi @ x - T[idx]
            gd = Xi.T @ d
            g = J + (u / n) / b * gd
            T[idx] += d; J += gd / n
            x = x - (c / N) * g
            s += x @ x
        end.append(x @ x); path.append(s / N)
        if not np.isfinite(end[-1]) or end[-1] > 1e30:
            break
    return np.array(end), np.array(path)


cs = [0.5, 1.0, 1.7, 3.0, 6.0, 12.0, 24.0, 48.0]
L = {c: Lam(c) for c in cs}
qf = {}
for c in cs:
    z, G = G_table(c); u = np.linspace(0, 1, 4001); f = np.exp(c * (u * u - 1) / 2)
    qf[c] = 1 - c * np.trapz(f, u)
print("c        ", " ".join(f"{c:7.1f}" for c in cs))
print("q        ", " ".join(f"{qf[c]:7.3f}" for c in cs))
print("Lambda   ", " ".join(f"{L[c][0]:7.3f}" for c in cs))
print("Lambda_1 ", " ".join(f"{L[c][1]:7.3f}" for c in cs), flush=True)
for n, D, b in [(4096, 8, 8), (4096, 32, 8), (4096, 128, 8), (4096, 512, 8), (4096, 1024, 8), (4096, 32, 32), (4096, 128, 32),
                (4096, 32, 128), (4096, 128, 128)]:
    row, pred = [], []
    for c in cs:
        v = []
        for s in range(SEEDS):
            e, p = sim(n, D, b, c, 10, s)
            k = min(len(p), 9)
            p = np.maximum(p, 1e-290)
            v.append((np.log(p[k - 1]) - np.log(p[2])) / (k - 3) if k > 3 else np.inf)
        row.append(np.mean(v))
        pred.append(np.log(max(qf[c] ** 2, D / n * L[c][0])))
    print(f"n/D {n / D:6.0f} N {n // b:4d} simulated log factor of the gap per pass", " ".join(f"{x:7.2f}" for x in row))
    print(f"                    max(q^2, r Lambda)                         ", " ".join(f"{x:7.2f}" for x in pred), flush=True)
