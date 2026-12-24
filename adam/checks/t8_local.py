#!/usr/bin/env python3
"""Note T8 (paper/adam/notes/t8_curvature_moment.tex), Sections 3 and 4: the curvature second moment on a small ridge
softmax instance (n = 600, d = 6, K = 3, lam = 1/n, features of unequal scales, labels drawn from a softmax model).
  A  exact gradients: asymptotic rate of |W_t - W*| measured from a start near W*, against the spectral radius of the
     heavy-ball matrix of Theorem 4, for p = 1 and 1/2, three b1 and several eta; 2 % below and above the stability limit.
  B  rest point: the full recursion (table, fresh permutations, visit weights, sampled V fed at random times) started
     at W = W*, R = r(W*), m = 0 and an arbitrary V: largest displacement over 5 passes, b = 8. The same start for
     Adam on minibatch gradients: displacement.
  C  constant learning rate from W = 0, empty table, permutations, visit weights, b = 8: relative squared distance
     to W* after 5, 10, 20, 40, 80 passes (median of 8 seeds, largest) with the curvature V (sampled, 8 D rows, every
     half pass) at p = 1/2 and 1, and with the squared gradient of the same estimator (Adam's V, eps = 0) at two eta.
  D  Theorem 3 says the metric does not matter for convergence: P_t drawn at random at every update, independent
     of everything, with eigenvalues between p_- and p_+; and the constant eta_bar of the theorem next to the eta used.
  E  the counterexample of Section 7 to "8 D rows are enough": D orthogonal directions of equal leverage.
Usage: python3 adam/checks/t8_local.py
"""
import numpy as np

N, DIM, K = 600, 6, 3
LAM = 1.0 / N


def basis(K):
    C = np.eye(K) - 1.0 / K
    return np.linalg.qr(C[:, :K - 1])[0]


Q = basis(K)
K1 = K - 1
D = K1 * DIM


def data(seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(N, DIM)) * np.array([3.0, 2.0, 1.0, 1.0, 0.5, 0.2])
    X[:, 1] += X[:, 0]
    Wt = rng.normal(size=(K, DIM))
    P = probs(X, Wt)
    y = np.array([rng.choice(K, p=p) for p in P])
    Y = np.zeros((N, K))
    Y[np.arange(N), y] = 1
    return X, Y


def probs(X, W):
    Z = X @ W.T
    Z = Z - Z.max(axis=1, keepdims=True)
    P = np.exp(Z)
    return P / P.sum(axis=1, keepdims=True)


def curv(X, P, w):
    """sum_i w_i Q^T (diag p - p p^T) Q (x) x x^T, side D."""
    PQ = P @ Q
    H = np.zeros((K1, DIM, K1, DIM))
    for a in range(K1):
        for c in range(K1):
            H[a, :, c, :] = X.T @ (X * ((P @ (Q[:, a] * Q[:, c]) - PQ[:, a] * PQ[:, c]) * w)[:, None])
    return H.reshape(D, D)


def grad(X, Y, W):
    return (probs(X, W) - Y).T @ X / N + LAM * W


def power(V, p):
    h, E = np.linalg.eigh(V)
    return (E * (np.maximum(h, 0) + LAM) ** -p) @ E.T


def apply(P, M):
    return Q @ (P @ (Q.T @ M).ravel()).reshape(K1, DIM)


def solve(X, Y):
    W = np.zeros((K, DIM))
    for _ in range(50):
        G = grad(X, Y, W)
        H = curv(X, probs(X, W), np.full(N, 1.0 / N)) + LAM * np.eye(D)
        W = W - Q @ np.linalg.solve(H, (Q.T @ G).ravel()).reshape(K1, DIM)
    return W


def radius(kaps, b1, eta):
    r = 0.0
    for k in kaps:
        tr = 1 + b1 - (1 - b1) * eta * k
        r = max(r, float(np.abs(np.roots([1, -tr, b1])).max()) if b1 > 0 else abs(1 - eta * k))
    return r


def part_a(X, Y, Ws):
    for b1 in (0.9, 0.5):
        r = (1 - np.sqrt(b1)) / (1 + np.sqrt(b1))
        print(f"constants, b1 = {b1}: r_- = {r:.5f}, 1/r_- = {1 / r:.3f}, stability limit {2 * (1 + b1) / (1 - b1):.1f}, plateau width 1/r_-^2 = {r ** -2:.1f}, "
              f"its square {r ** -4:.4g}, updates for a factor 1e-6 on the gap at rate b1: {np.log(1e6) / np.log(1 / b1):.1f}")
    print("A. exact gradients, V_t = b2 V + (1 - b2) S(W_t), b2 = 0.5: measured rate of |W_t - W*| / predicted")
    unif = np.full(N, 1.0 / N)
    Hs = curv(X, probs(X, Ws), unif)
    h = np.linalg.eigvalsh(Hs) + LAM
    print(f"   eigenvalues of H* + lam I from {h.min():.3e} to {h.max():.3e}, sqrt(kappa) = {np.sqrt(h.max() / h.min()):.1f}")
    rng = np.random.default_rng(1)
    U = Q @ rng.normal(size=(K1, DIM))
    U *= 1e-3 / np.sqrt((U * U).sum())
    for p in (1.0, 0.5):
        kaps = h ** (1 - p)
        for b1 in (0.9, 0.5, 0.0):
            lim = 2 * (1 + b1) / (1 - b1) / kaps.max()
            line = []
            for f in (0.02, 0.1, 0.5, 0.98, 1.02):
                eta = f * lim
                W, m, V = Ws + U * (1e-6 if f > 1 else 1.0), np.zeros((K, DIM)), Hs * 1.3
                e = []
                T = 1500
                for t in range(T):
                    G = grad(X, Y, W)
                    m = b1 * m + (1 - b1) * G
                    V = 0.5 * V + 0.5 * curv(X, probs(X, W), unif)
                    W = W - eta * apply(power(V, p), m)
                    e.append(np.sqrt(((W - Ws) ** 2).sum()))
                    if e[-1] < 1e-13 or e[-1] > 1e-2:
                        break
                e = np.array(e)
                win = min(40, len(e) // 3)                     # envelope: the modes oscillate
                r = (e[-win:].max() / e[-2 * win:-win].max()) ** (1.0 / win) if win >= 5 else (e[-1] / e[0]) ** (1.0 / (len(e) - 1))
                line.append(f"{f}: {r:.4f}/{radius(kaps, b1, eta):.4f}")
            print(f"   p = {p}, b1 = {b1}: eta/limit: " + ", ".join(line))


def full_run(X, Y, Ws, mode, p, eta, passes, seed, b=8, b1=0.9, start="zero", check=(), Pfun=None):
    """The recursion of the method; mode "curv" (sampled V), "sq" (Adam's V from the table estimator, eps = 0),
    "adam" (minibatch gradient, squared gradient, b2 = 0.999, eps = 1e-8), "given" (metric Pfun(rng))."""
    rng = np.random.default_rng(1000 + seed)
    unif = np.full(N, 1.0 / N)
    r2 = (X * X).sum(1)
    if start == "zero":
        W, R = np.zeros((K, DIM)), np.zeros((N, K))
    else:
        W, R = Ws.copy(), probs(X, Ws) - Y
    m, v = np.zeros((K, DIM)), np.zeros((K, DIM))
    V, kf = np.zeros((D, D)), 0
    if start != "zero":
        A = rng.normal(size=(D, D))
        V, kf = A @ A.T, 50
    op = power(V, p)
    nb = N // b
    out, big, t = [], 0.0, 0
    e0 = float((Ws ** 2).sum())
    for ps in range(1, passes + 1):
        perm = rng.permutation(N)
        for j in range(nb):
            if mode == "curv" and (t % (nb // 2) == 0):
                Pn = probs(X, W)
                a = (1 - (Pn * Pn).sum(1)) * r2
                q = 0.5 / N + 0.5 * a / a.sum()
                s = 8 * D
                cnt = np.bincount(rng.choice(N, s, p=q), minlength=N)
                V = 0.5 * V + 0.5 * curv(X, Pn, cnt / (s * N * q))
                kf += 1
                op = power(V / (1 - 0.5 ** kf), p)
            idx = perm[j * b:(j + 1) * b]
            cur = probs(X[idx], W) - Y[idx]
            if mode == "adam":
                g = cur.T @ X[idx] / b + LAM * W
            else:
                u = N - j * b
                g = R.T @ X / N + LAM * W + (cur - R[idx]).T @ X[idx] * (u / N / b)
                R[idx] = cur
            t += 1
            m = b1 * m + (1 - b1) * g
            mh = m / (1 - b1 ** t)
            if mode in ("sq", "adam"):
                b2 = 0.999
                v = b2 * v + (1 - b2) * g * g
                den = np.sqrt(v / (1 - b2 ** t)) + (1e-8 if mode == "adam" else 0.0)
                S = np.where(den > 0, mh / np.where(den > 0, den, 1), 0)
                S = S - S.mean(0)
            elif mode == "given":
                S = apply(Pfun(rng), mh)
            else:
                S = apply(op, mh)
            W = W - eta * S
            big = max(big, float(np.sqrt(((W - Ws) ** 2).sum())))
        if ps in check:
            out.append(float(((W - Ws) ** 2).sum()) / e0)
    return out, big


def one_c(a):
    X, Y = data()
    return full_run(X, Y, solve(X, Y), *a[0], check=CH)[0]


CH = (5, 10, 20, 40, 80)


def main():
    from multiprocessing import Pool
    import os
    X, Y = data()
    Ws = solve(X, Y)
    print(f"instance: n {N}, D {D}, |grad F(W*)| = {np.sqrt((grad(X, Y, Ws) ** 2).sum()):.1e}, |W*| = {np.sqrt((Ws ** 2).sum()):.2f}")
    part_a(X, Y, Ws)
    print("B. started at the fixed point with an arbitrary V: largest |W_t - W*| over 5 passes")
    for mode, p, eta in (("curv", 0.5, 0.1), ("curv", 1.0, 0.1), ("adam", 0.5, 0.01), ("adam", 0.5, 0.001)):
        r = [full_run(X, Y, Ws, mode, p, eta, 5, s, start="fixed")[1] for s in range(3)]
        print(f"   {mode} p = {p} eta = {eta}: " + " ".join(f"{x:.2e}" for x in r))
    print("C. constant learning rate from 0: |W - W*|^2/|W*|^2 after 5, 10, 20, 40, 80 passes: median of 8 seeds [largest]")
    jobs = [("curv", 0.5, 0.2, 80), ("curv", 1.0, 0.05, 80), ("sq", 0.5, 0.01, 80), ("sq", 0.5, 0.001, 80)]
    with Pool(len(os.sched_getaffinity(0))) as pool:
        res = pool.map(one_c, [(j + (s,),) for j in jobs for s in range(8)], chunksize=1)
    for i, j in enumerate(jobs):
        r = np.array(res[8 * i:8 * i + 8])
        print(f"   {j[0]} p = {j[1]} eta = {j[2]}: " + ", ".join(f"{np.median(r[:, c]):.1e} [{r[:, c].max():.1e}]" for c in range(5)))
    # D
    unif = np.full(N, 1.0 / N)
    L = np.linalg.eigvalsh(X.T @ X / N).max() / 2 + LAM
    Li = 0.5 * (X * X).sum(1)
    pm, pp = 0.2, 5.0

    def Pr(rng):
        O = np.linalg.qr(rng.normal(size=(D, D)))[0]
        return (O * np.exp(rng.uniform(np.log(pm), np.log(pp), D))) @ O.T
    hs = np.linalg.eigvalsh(curv(X, probs(X, Ws), unif)) + LAM
    C = LAM + Li.mean() + 2 * Li.max()
    A = 2 * (N // 8) - 1
    bar = (1 - 0.9) * LAM * np.sqrt(pm / (pp / (1 - 0.9))) / (8 * A * C ** 2 * pp / (1 - 0.9))
    r = [full_run(X, Y, Ws, "given", 1.0, 0.1, 80, s, check=CH, Pfun=Pr)[0] for s in range(2)]
    print(f"D. random metric at every update, eigenvalues in [{pm}, {pp}], eta = 0.1: " + " | ".join(" ".join(f"{x:.1e}" for x in q) for q in r))
    print(f"   eta_bar of Theorem 3 for these constants: {bar:.1e} (mu = lam, A = {A}, C = {C:.1f}); smallest eigenvalue of H* + lam I {hs[0]:.2e}, L {L:.2f}")
    # E
    rng = np.random.default_rng(5)
    for DD in (64, 512):
        miss = np.mean([len(np.unique(rng.integers(0, DD, 8 * DD))) < DD for _ in range(4000)])
        print(f"E. D = {DD} orthogonal rows of equal leverage, 8 D uniform draws: share of 4000 trials with a direction never drawn {miss:.3f} "
              f"(1 - exp(-D exp(-8)) = {1 - np.exp(-DD * np.exp(-8)):.3f})")


if __name__ == "__main__":
    main()
