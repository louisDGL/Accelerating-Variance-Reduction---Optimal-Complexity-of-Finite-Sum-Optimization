"""Second reading of Theorem "tolerance" (Section 14.1 of note T9): random and adversarial tests, written from the statement.

  python3 adam/checks/t9_second_reader.py --part bound,run,worst,default,mean [--seed S] [--effort E]

bound  part (a) and the two bounds without S of Proposition "a condition without the data" (one update; sum over a pass): largest ratio
       error / bound, random problems and hill climbing, and the example that shows that (a) is nearly attained;
run    the full softmax iteration at 0.98 of the largest step allowed by each condition, with adversarial theta_t, kept curvatures U_i,
       metrics V_t, orders and rows read again: does the distance go below 1e-10 (start 0.02 / S)?
worst  linearised iteration, one period: smallest step at which some choice of the errors of the kept curvatures makes it unstable,
       against the step that the conditions allow, and the default step of the method on the worst example;
mean   a metric that is right in the mean only (counter-example), and the sampled payments of the method near the solution."""
import argparse
import math
import os
import sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--part", default="bound,run,worst,default,mean")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--effort", type=float, default=1.0)
args = ap.parse_args()
rng = np.random.default_rng(args.seed)


def softmax(Z):
    Z = Z - Z.max(-1, keepdims=True)
    P = np.exp(Z)
    return P / P.sum(-1, keepdims=True)


class Problem:
    """Softmax regression, unknown w in R^((K-1)d): W = Q w, Q an orthonormal basis of the class directions of sum zero."""

    def __init__(self, n, K, d, lam, spread, scale=1.0):
        self.n, self.K, self.d, self.lam, self.D = n, K, d, lam, (K - 1) * d
        X = rng.normal(size=(n, d)) * np.exp(spread * rng.normal(size=(n, 1))) * scale
        self.X = X
        self.Q = np.linalg.svd(np.eye(K) - 1.0 / K)[0][:, :K - 1]
        self.Y = np.eye(K)[rng.integers(0, K, n)]
        self.J = np.einsum("ka,id->ikad", self.Q, X).reshape(n, K, self.D)      # logits of row i = J_i w
        w = np.zeros(self.D)
        for _ in range(200):                                                     # damped Newton
            g, H = self.grad(w), self.hess(w)
            s = np.linalg.solve(H, g)
            f, t = self.loss(w), 1.0
            while self.loss(w - t * s) > f - 0.25 * t * g @ s and t > 1e-8:
                t /= 2
            w = w - t * s
            if np.abs(s).max() < 1e-15:
                break
        for _ in range(6):                                                       # plain Newton steps: the line search stops at sqrt(rounding)
            w = w - np.linalg.solve(self.hess(w), self.grad(w))
        self.w, self.H = w, self.hess(w)
        e, U = np.linalg.eigh(self.H)
        self.half, self.ihalf = (U * np.sqrt(e)) @ U.T, (U / np.sqrt(e)) @ U.T
        self.S = 0.0
        for a in range(K):
            for c in range(a):
                v = (self.J[:, a] - self.J[:, c]) @ self.ihalf
                self.S = max(self.S, float(np.sqrt((v * v).sum(1).max())))

    def P(self, w):
        return softmax(np.einsum("ikd,d->ik", self.J, w))

    def loss(self, w):
        z = np.einsum("ikd,d->ik", self.J, w)
        m = z.max(1)
        return float((m + np.log(np.exp(z - m[:, None]).sum(1)) - (z * self.Y).sum(1)).mean() + 0.5 * self.lam * w @ w)

    def grad(self, w):
        return np.einsum("ikd,ik->d", self.J, self.P(w) - self.Y) / self.n + self.lam * w

    def curv(self, P):
        return np.einsum("ik,kl->ikl", P, np.eye(self.K)) - np.einsum("ik,il->ikl", P, P)

    def gram(self, C):
        return np.einsum("ikd,ikl,ile->de", self.J, C, self.J, optimize=True) / self.n + self.lam * np.eye(self.D)

    def hess(self, w):
        return self.gram(self.curv(self.P(w)))

    def norm(self, w):
        return float(np.linalg.norm(self.half @ w))


def laplacian(K, u):
    """Sum over the pairs of u_ac (e_a - e_c)(e_a - e_c)^T, u of shape (n, pairs)."""
    a, c = np.triu_indices(K, 1)
    E = np.zeros((len(a), K))
    E[np.arange(len(a)), a], E[np.arange(len(a)), c] = 1.0, -1.0
    return np.einsum("ij,jk,jl->ikl", u, E, E)


def pairs(P):
    a, c = np.triu_indices(P.shape[1], 1)
    return P[:, a] * P[:, c]


def gradient(pb, w, T, U, theta, c):
    """The estimate of Section 14.1. T: points of the table (n, D); U: kept curvatures; c: weights of the correction."""
    zi = np.einsum("ikd,id->ik", pb.J, T)
    de = np.einsum("ikd,d->ik", pb.J, w) - zi
    Pi, P = softmax(zi), pb.P(w)
    lin = theta * np.einsum("ikl,il->ik", U, de)
    r = Pi - pb.Y + lin + c[:, None] * (P - Pi - lin)
    return np.einsum("ikd,ik->d", pb.J, r) / pb.n + pb.lam * w


NOISE = 1e-13                                                                    # rounding of a difference of two gradients in the norm of H*^-1


def omega(x):
    return math.expm1(x) - x


# ---------------------------------------------------------------------------------------------------------------------------------- bound
def part_bound():
    worst_a = worst_b = 0.0
    for case in range(int(30 * args.effort)):
        n, K, d = int(rng.integers(4, 14)), int(rng.integers(2, 5)), int(rng.integers(1, 5))
        pb = Problem(n, K, d, 10.0 ** rng.uniform(-3, -1), rng.uniform(0, 1.0))
        Q, size = int(rng.integers(1, 6)), 10.0 ** rng.uniform(-4, 0) / pb.S

        def value(z):
            path = np.cumsum(z["steps"], 0)                                      # W_{t-Q}, ..., W_t (Q + 1 points), rows visited at one of the first Q
            pts = pb.w + path @ pb.ihalf.T * size
            w, T = pts[-1], pts[z["last"]]
            C = pb.curv(softmax(np.einsum("ikd,id->ik", pb.J, T)))
            U = laplacian(K, pairs(softmax(np.einsum("ikd,id->ik", pb.J, T))) * z["u"])
            th = 1.0 - z["u"]
            vt = float(np.abs(th).max())
            err = np.linalg.norm(pb.ihalf @ (gradient(pb, w, T, U, 1.0, z["c"]) - pb.grad(w)))
            a = pb.S * max(pb.norm(t - pb.w) for t in T)
            D = max(pb.norm(w - t) for t in T)
            A, cb = math.sqrt(((1 - z["c"]) ** 2).mean()), float(np.abs(1 - z["c"]).max())
            plen = sum(pb.norm(pts[j + 1] - pts[j]) for j in range(Q))
            bd_a = math.exp(a / 2) * A / 2 * (vt * pb.S * D + omega(pb.S * D))
            bd_b = math.exp(a / 2) * (vt * cb * plen + A / 2 * omega(pb.S * D))
            return max(err - NOISE, 0.0) / max(bd_a, 1e-300), max(err - NOISE, 0.0) / max(bd_b, 1e-300)   # without the rounding of the gradients

        for which in (0, 1):
            z = {"steps": rng.normal(size=(Q + 1, pb.D)), "last": rng.integers(0, Q, n), "u": rng.uniform(0, 2, (n, K * (K - 1) // 2)), "c": rng.choice([0.0, 1.0, n / 2, n], n)}
            best = value(z)[which]
            for it in range(int(400 * args.effort)):
                y = {k: v.copy() for k, v in z.items()}
                s = 10.0 ** rng.uniform(-2, 0)
                m = rng.integers(0, 4)
                if m == 0:
                    y["steps"] = y["steps"] + s * rng.normal(size=y["steps"].shape)
                elif m == 1:
                    y["last"][rng.integers(0, n)] = rng.integers(0, Q)
                elif m == 2:
                    y["u"][rng.integers(0, n), rng.integers(0, y["u"].shape[1])] = rng.choice([0.0, 2.0, 1.0])
                else:
                    y["c"][rng.integers(0, n)] = rng.choice([0.0, 1.0, n / 2, n])
                v = value(y)[which]
                if v > best:
                    z, best = y, v
            if which == 0:
                worst_a = max(worst_a, best)
            else:
                worst_b = max(worst_b, best)
    print(f"bound: largest ratio error/bound after hill climbing: (a) {worst_a:.4f}, without S {worst_b:.4f}  (above 1 = refuted)")
    worst_c = 0.0
    for case in range(int(20 * args.effort)):
        N, b, K, d = int(rng.integers(2, 6)), int(rng.integers(1, 3)), int(rng.integers(2, 4)), int(rng.integers(1, 4))
        n = N * b
        pb = Problem(n, K, d, 10.0 ** rng.uniform(-3, -1), rng.uniform(0, 1.0))
        size, np_ = 1e-6 / pb.S, K * (K - 1) // 2
        c2 = math.sqrt(sum((j - 1.0) ** 2 for j in range(1, N + 1)))

        def ratio(z):
            unit = z["steps"] / max(np.linalg.norm(z["steps"], axis=1).max(), 1e-300)  # longest move: 1e-6 / S, so that the second order is negligible
            pts = pb.w + np.cumsum(unit, 0) @ pb.ihalf.T * size                    # W_0, ..., W_{2N-1}
            mv = [pb.norm(pts[j + 1] - pts[j]) for j in range(2 * N - 1)]
            last, total, table = np.zeros(n, dtype=int), 0.0, 0.0
            for t in range(2 * N):
                B = z["o"][t // N][(t % N) * b:(t % N + 1) * b]
                if t >= N:
                    T, cc = pts[last], np.zeros(n)
                    cc[B] = N - t % N
                    C = pairs(softmax(np.einsum("ikd,id->ik", pb.J, T)))
                    g = gradient(pb, pts[t], T, laplacian(K, C * z["u"][t - N]), 1.0, cc)
                    total += np.linalg.norm(pb.ihalf @ (g - pb.grad(pts[t])))
                    table += sum(mv[last.min():t])
                last[B] = t
            return total / max(np.abs(1 - z["u"]).max() * (table + c2 * sum(mv)), 1e-300)

        z = {"steps": rng.normal(size=(2 * N, pb.D)), "u": rng.choice([0.0, 2.0], (N, n, np_)), "o": np.array([rng.permutation(n), rng.permutation(n)])}
        best = ratio(z)
        for it in range(int(300 * args.effort)):
            y = {k: v.copy() for k, v in z.items()}
            m = rng.integers(0, 4)
            if m == 0:
                y["steps"] = y["steps"] + 10.0 ** rng.uniform(-2, 0) * rng.normal(size=y["steps"].shape)
            elif m == 1:
                y["steps"][rng.integers(0, 2 * N)] *= rng.choice([0.0, 0.3, 3.0])
            elif m == 2:
                y["u"][tuple(rng.integers(0, k) for k in y["u"].shape)] = rng.choice([0.0, 2.0])
            else:
                i, j = rng.integers(0, n, 2)
                q = rng.integers(0, 2)
                y["o"][q][[i, j]] = y["o"][q][[j, i]]
            v = ratio(y)
            if v > best:
                z, best = y, v
        worst_c = max(worst_c, best)
    print(f"bound: sum over a pass of the errors / bound without S (linear part, longest move 1e-6 / S): at most {worst_c:.4f}")
    # one balanced row (soft label 1/2, so w* = 0) holds almost all the curvature and is read first in the pass, b = 1, theta = 0, small move
    for n in (4, 16, 64):
        pb = Problem(n, 2, 1, 1e-9, 0.0)
        pb.X = np.full((n, 1), 1e-4)
        pb.X[0] = 1.0
        pb.J, pb.Y = np.einsum("ka,id->ikad", pb.Q, pb.X).reshape(n, 2, 1), np.full((n, 2), 0.5)
        pb.w = np.zeros(1)
        pb.H = pb.hess(pb.w)
        S = float(np.sqrt((((pb.J[:, 0] - pb.J[:, 1]) ** 2)[:, 0] / pb.H[0, 0]).max()))
        w, T, c = np.array([1e-5]), np.zeros((n, 1)), np.zeros(n)
        c[0] = n
        err = abs((gradient(pb, w, T, np.zeros((n, 2, 2)), 0.0, c) - pb.grad(w))[0]) / math.sqrt(pb.H[0, 0])
        D, A = 1e-5 * math.sqrt(pb.H[0, 0]), math.sqrt(((1 - c) ** 2).mean())
        print(f"bound: one heavy row, n = {n:2d}, b = 1, theta = 0: error / bound (a) = {err / (A / 2 * (S * D + omega(S * D))):.4f}, "
              f"error / bound without S = {err / ((n - 1) * D + A / 2 * omega(S * D)):.4f}")


# ------------------------------------------------------------------------------------------------------------------------------------ run
def orders(kind, n, b, passes):
    first = rng.permutation(n)
    for k in range(passes):
        o = first if kind == "same" else (first[::-1] if (kind == "reversed" and k % 2) else (first if kind == "reversed" else rng.permutation(n)))
        for j in range(0, n, b):
            yield o[j:j + b], n - j


def metric(pb, lo, hi, mode):
    """A symmetric V with lo H* <= V <= hi H*, eigenvalues (relative to H*) at the ends of the interval."""
    if mode == "const":
        return pb.H * lo
    O = np.linalg.qr(rng.normal(size=(pb.D, pb.D)))[0]
    e = rng.choice([lo, hi], pb.D) if mode == "ends" else rng.uniform(lo, hi, pb.D)
    return pb.half @ (O * e) @ O.T @ pb.half


def one_run(pb, b, gam, b1, vt, lo, hi, kind, policy, start, passes):
    n, D = pb.n, pb.D
    w = pb.w + pb.ihalf @ (lambda v: v / np.linalg.norm(v))(rng.normal(size=D)) * start
    T = pb.w + (lambda v: v / np.linalg.norm(v, axis=1, keepdims=True))(rng.normal(size=(n, D))) @ pb.ihalf.T * start
    m, t, dist, peak = np.zeros(D), 0, [start], start
    np_ = pb.K * (pb.K - 1) // 2
    for B, u in orders(kind, n, b, passes):
        c = np.zeros(n)
        c[B] = u / len(B)
        extra = rng.choice(n, int(rng.integers(0, 2)), replace=False)
        extra = np.setdiff1d(extra, B)
        # rows read again count as visited only in the next statement of the table (weight 1), as if they had been read before in the pass
        c[extra] = 1.0
        C = pairs(softmax(np.einsum("ikd,id->ik", pb.J, T)))
        if policy == "random":
            fac, th = rng.uniform(1 - vt, 1 + vt, (n, np_)), 1.0
        elif policy == "ends":
            fac, th = rng.choice([1 - vt, 1 + vt], (n, np_)), 1.0
        elif policy == "theta":                                                  # U = C, theta_t arbitrary in [1 - vt, 1]
            fac, th = np.ones((n, np_)), rng.choice([max(0.0, 1 - vt), 1.0])
        else:                                                                    # greedy: the sign that pushes the point away from the solution
            de = np.einsum("ikd,d->ik", pb.J, w) - np.einsum("ikd,id->ik", pb.J, T)
            ze = np.einsum("ikd,d->ik", pb.J, w - pb.w)
            a_, c_ = np.triu_indices(pb.K, 1)
            s = (1 - c)[:, None] * (de[:, a_] - de[:, c_]) * (ze[:, a_] - ze[:, c_])
            fac, th = np.where(s > 0, 1 - vt, 1 + vt), 1.0
        g = gradient(pb, w, T, laplacian(pb.K, C * fac), th, c)
        m = b1 * m + (1 - b1) * g
        t += 1
        w_old = w
        w = w - gam * np.linalg.solve(metric(pb, lo, hi, "ends" if policy != "random" else "unif"), m / (1 - b1 ** t))
        T[B] = w_old
        T[extra] = w_old
        dist.append(pb.norm(w - pb.w))
        peak = max(peak, dist[-1])
        if dist[-1] < 1e-10 or not np.isfinite(dist[-1]) or dist[-1] > 1e3:
            break
    return dist, peak


def part_run():
    tally = {}
    for case in range(int(40 * args.effort)):
        n, K, d = 12, int(rng.integers(2, 4)), int(rng.integers(1, 4))
        b = int(rng.choice([3, 4, 6]))
        pb = Problem(n, K, d, 10.0 ** rng.uniform(-2, -1), rng.uniform(0, 0.7))
        N = n // b
        kind = ["same", "fresh", "reversed"][case % 3]
        Q = N if kind == "same" else 2 * N - 1
        A = math.sqrt(max(1.0, N - 1.0))
        policy = ["random", "ends", "theta", "greedy"][case % 4]
        vt = 1.0 if policy == "theta" else float(rng.choice([0.3, 1.0]))
        for cond in ("b", "weak"):
            b1 = float(rng.choice([0.0, 0.5, 0.9]))
            if cond == "b":
                tau = float(rng.uniform(0, 0.45))
                lo, hi = 1 - tau, 1 + tau
                gam = min((1 - 2 * tau) / (vt * A * pb.S * Q), (1 - math.sqrt(b1)) / (1 + math.sqrt(b1)))
            else:
                lo, hi = float(rng.uniform(0.2, 1.0)), float(rng.uniform(1.0, 3.0))
                Gam = vt * min(0.5 * A * pb.S * Q, Q + 2 * math.sqrt(sum((j - 1.0) ** 2 for j in range(1, N + 1))))
                gam = min(lo, lo ** 2 / ((lo + hi) * Gam + hi * b1 / (1 - b1)))
            gam *= 0.98
            dist, peak = one_run(pb, b, gam, b1, vt, lo, hi, kind, policy, 0.02 / pb.S, int(40 / gam * hi / N) + 10)
            ok = dist[-1] < 1e-10
            k = len(dist) // 2
            rate = (dist[-1] / dist[k]) ** (1.0 / max(1, len(dist) - 1 - k))
            tally.setdefault((cond, policy), []).append((ok, peak / dist[0], (1 - rate) / gam, dist[-1]))
    for k, v in sorted(tally.items()):
        print(f"run: condition {k[0]:5s} errors {k[1]:7s}: {sum(x[0] for x in v)}/{len(v)} below 1e-10, largest excursion {max(x[1] for x in v):.2f} x start, "
              f"(1 - factor)/step from {min(x[2] for x in v):.2f} to {max(x[2] for x in v):.2f}, largest last distance {max(x[3] for x in v):.1e}")


# ---------------------------------------------------------------------------------------------------------------------------------- worst
class Linear:
    """Linearised iteration in the norm of H* = I (lambda = 0, block of one row, V = H*): state (e, mu, e^1..e^n). phi[t, i] is the relative error of the
    curvature counted for row i at update t; the map of update t is affine in phi[t]."""

    def __init__(self, x, C, order, b1):
        self.x, self.C, self.order, self.b1 = x, C, order, b1
        self.n, self.D = x.shape
        self.m = self.D * (self.n + 2)
        self.w = np.array([[(1.0 - (u if i == r else 0.0)) * C[i] / self.n for i in range(self.n)] for r, u in order])

    def step(self, t, phi, gam):
        n, D, x = self.n, self.D, self.x
        a = self.w[t] * phi
        G = np.zeros((D, self.m))
        G[:, :D] = np.eye(D) - (x.T * a) @ x
        G[:, 2 * D:] = (a[:, None, None] * x[:, :, None] * x[:, None, :]).transpose(1, 0, 2).reshape(D, n * D)
        T = np.eye(self.m)
        T[D:2 * D] = (1 - self.b1) * G
        T[D:2 * D, D:2 * D] += self.b1 * np.eye(D)
        T[:D] -= gam * T[D:2 * D]
        i = self.order[t][0]
        T[D * (i + 2):D * (i + 3)] = 0.0
        T[D * (i + 2):D * (i + 3), :D] = np.eye(D)
        return T

    def radius(self, phi, gam, derivative=False):
        """Spectral radius of the period and its derivative with respect to phi (first order perturbation of the leading eigenvalue)."""
        P, D, n = len(self.order), self.D, self.n
        T = [self.step(t, phi[t], gam) for t in range(P)]
        R = [np.eye(self.m)]
        for t in range(P):
            R.append(T[t] @ R[-1])
        e, V = np.linalg.eig(R[-1])
        k = int(np.argmax(np.abs(e)))
        if not derivative:
            return float(abs(e[k]))
        f, L = np.linalg.eig(R[-1].T)
        j = int(np.argmin(np.abs(f - e[k])))
        r, l = V[:, k], L[:, j]
        s = np.conj(e[k]) / (abs(e[k]) * (l @ r) + 1e-300)
        out, left = np.zeros((P, n)), l
        for t in range(P - 1, -1, -1):
            q = R[t] @ r
            u = (1 - self.b1) * (left[D:2 * D] - gam * left[:D])
            out[t] = np.real(s * (self.x @ u) * self.w[t] * (self.x * (q[2 * D:].reshape(n, D) - q[:D])).sum(1))
            left = T[t].T @ left
        return float(abs(e[k])), out

    def worst(self, gam, mode, tries):
        P, n, best = len(self.order), self.n, 0.0
        for k in range(tries + 2):
            if mode == "any":
                phi = rng.choice([-1.0, 1.0], (P, n)) if k > 1 else np.where(self.w > 0, 1.0, -1.0) * (1 if k else -1)
            else:
                phi = np.repeat(rng.choice([0.0, 1.0], (P, 1)), n, 1) if k > 1 else np.full((P, n), 1.0 - 0.01 * k)
            for it in range(25):
                rho, g = self.radius(phi, gam, True)
                best = max(best, rho)
                if best >= 1.0:
                    return best
                y = np.where(g > 0, 1.0, -1.0) if mode == "any" else np.repeat((g.sum(1, keepdims=True) > 0) * 1.0, n, 1)
                if (y == phi).all():
                    break
                phi = y
        return best


def part_worst():
    print("worst: smallest unstable step found for one period of the linearised iteration (block of one row, V = H*), against the steps allowed")
    cases = [(n, 1, "heavy", "same") for n in (4, 8, 16, 32)] + [(n, 2, "gauss", "same") for n in (4, 8, 16, 32)] + \
            [(n, 4, "gauss", "same") for n in (8, 16, 24)] + [(n, n, "alone", "same") for n in (4, 6, 8)] + [(n, 2, "gauss", "reversed") for n in (4, 8, 12)]
    for n, D, rows, kind in cases:
        x = rng.normal(size=(n, D))
        if rows == "heavy":
            x = np.full((n, 1), 1e-3)
            x[0] = 1.0
        if rows == "alone":
            x = np.eye(n)
        C = np.full(n, 0.25)
        e, U = np.linalg.eigh((x.T * C) @ x / n)
        x = x @ (U / np.sqrt(e)) @ U.T
        S = float(np.sqrt((x * x).sum(1).max()))
        order = [(t, n - t) for t in range(n)]
        if kind == "reversed":
            order += [(n - 1 - t, n - t) for t in range(n)]
        Q = n if kind == "same" else 2 * n - 1
        g_b = 1 / (math.sqrt(n - 1) * S * Q)
        g_w = 1 / (2 * min(0.5 * math.sqrt(n - 1) * S * Q, Q + 2 * math.sqrt(sum((j - 1.0) ** 2 for j in range(1, n + 1)))))
        text = []
        for b1 in (0.0, 0.5):
            lin = Linear(x, C, order, b1)
            for mode in ("any", "theta"):
                hi = None
                for g in np.geomspace(0.05 / Q, 3.0, 40):
                    if lin.worst(g, mode, int(6 * args.effort)) >= 1.0:
                        hi = g
                        break
                text.append("none" if hi is None else f"{hi * Q:.2f} ({hi / g_b:.0f}, {hi / g_w:.0f})")
        print(f"worst: n={n:2d} D={D} rows {rows:5s} order {kind:8s} S={S:5.2f}; step x Q at instability (ratio to condition (b), to the one without S): "
              f"beta1=0: any error in [-1,1] {text[0]}, theta_t in {{0,1}} {text[1]}; beta1=0.5: {text[2]}, {text[3]}", flush=True)


def part_default():
    """The default step min(1/2, 5 b / n) with theta_t in {0, 1} chosen by an adversary: two equal heavy rows of opposite labels (w* = 0) form one block."""
    # the linear example of Proposition "with an arbitrary theta": factor per pass when the heavy block comes at a random place (fresh orders)
    for N in (16, 32, 64, 128):
        for theta in (0.0, 0.5, 0.8, 1.0):
            text = []
            for fixed in (True, False):
                e, f, m, log = 1.0, 0.0, 0.0, 0.0
                for q in range(2000):
                    place = 0 if fixed else int(rng.integers(0, N))
                    for t in range(N):
                        c = float(N - t) if t == place else 0.0
                        g = e - (1.0 - c) * (1.0 - theta) * (e - f)
                        if t == place:
                            f = e
                        m = 0.5 * m + 0.5 * g
                        e -= min(0.5, 5.0 / N) * m
                    z = max(abs(e), abs(f), abs(m), 1e-300)
                    e, f, m, log = e / z, f / z, m / z, log + math.log(z)
                text.append(math.exp(log / 2000))
            print(f"default: linear example, N = {N}, theta = {theta}: factor of the distance per pass {text[0]:.3g} (first at every pass), {text[1]:.3g} (random place)")
    for N in (16, 32, 64):
        x, order = np.full((N, 1), 1e-3), [(t, N - t) for t in range(N)]
        x[0] = 1.0
        x = x / math.sqrt(0.25 * float((x * x).sum()) / N)
        lin, gam = Linear(x, np.full(N, 0.25), order, 0.5), min(0.5, 5.0 / N)
        best, bphi = 0.0, None
        for k in range(8):
            phi = np.repeat(rng.choice([0.0, 1.0], (N, 1)), N, 1)
            for it in range(30):
                rho, g = lin.radius(phi, gam, True)
                if rho > best:
                    best, bphi = rho, phi
                y = np.repeat((g.sum(1, keepdims=True) > 0) * 1.0, N, 1)
                if (y == phi).all():
                    break
                phi = y
        # the same sequence of theta in the full softmax iteration, block of 2 rows, start at distance 1e-6
        n = 2 * N
        pb = Problem(n, 2, 1, 1e-6, 0.0)
        pb.X = np.full((n, 1), 1e-3)
        pb.X[:2] = 1.0
        pb.J, pb.Y = np.einsum("ka,id->ikad", pb.Q, pb.X).reshape(n, 2, 1), np.eye(2)[np.arange(n) % 2]
        pb.w = np.zeros(1)
        pb.H = pb.hess(pb.w)
        for name, theta in (("adversarial", 1.0 - bphi[:, 0]), ("1", np.ones(N)), ("0", np.zeros(N))):
            w, T, m, dist = np.array([1e-6]), np.zeros((n, 1)), np.zeros(1), []
            for t in range(60 * N):
                c = np.zeros(n)
                B = np.arange(2 * (t % N), 2 * (t % N) + 2)
                c[B] = N - t % N
                g = gradient(pb, w, T, laplacian(2, pairs(softmax(np.einsum("ikd,id->ik", pb.J, T)))), theta[t % N], c)
                m = 0.5 * m + 0.5 * g
                T[B] = w
                w = w - gam * m / (1 - 0.5 ** (t + 1)) / pb.H[0, 0]
                dist.append(abs(float(w[0])))
            print(f"worst: default step, N = {N}: spectral radius per pass {best:.3g} for the adversary; softmax iteration from 1e-6 with theta {name}: "
                  f"largest distance in passes 1, 5, 20, 60: " + ", ".join(f"{max(dist[(q - 1) * N:q * N]):.1e}" for q in (1, 5, 20, 60)), flush=True)


# ----------------------------------------------------------------------------------------------------------------------------------- mean
def part_mean():
    g, eps = 0.1, 1e-3
    print(f"mean: V = {eps} H* or {2 - eps} H* with probability 1/2 each (right in the mean), exact gradient, step {g}: "
          f"mean log factor per update {0.5 * math.log(abs(1 - g / eps)) + 0.5 * math.log(abs(1 - g / (2 - eps))):+.2f} (positive = diverges almost surely)")
    here = os.path.expanduser("~/adam-study-v2/meancurv/adam/bench/methods")
    if not os.path.isdir(here):
        print("mean: engine not found, second test skipped")
        return
    sys.path.insert(0, here)
    from _ct_adam2 import thinned
    n, d, tol = 4000, 10, 0.3
    for spread in (0.0, 1.0, 2.0):
        X = rng.normal(size=(n, d)) * np.exp(0.5 * spread * rng.normal(size=(n, 1)))
        new = np.full(n, 0.25)                                                   # the point no longer moves: the exact weights are fixed
        n2 = (X * X).sum(1)
        for rule in ("sampled", "largest first"):
            U = np.zeros(n)                                                      # worst start: nothing paid yet
            H = (X.T * new) @ X / n
            L = np.linalg.cholesky(H)
            V, log, done, high = None, [], None, 0.0
            for ps in range(1, 61):
                o, paid = rng.permutation(n), 0
                for g_ in np.array_split(o, 20):
                    ch = new[g_] - U[g_]
                    size = np.abs(ch) * n2[g_]
                    small = np.abs(ch) <= tol * new[g_]
                    ch[small], size[small] = 0.0, 0.0
                    bud = 0.25 * len(g_)
                    if np.count_nonzero(size) > bud:
                        if rule == "sampled":
                            ch = thinned(ch, U[g_], size, bud, rng)
                        else:
                            keep = np.argsort(-size)[:int(bud)]
                            z = np.zeros_like(ch)
                            z[keep] = ch[keep]
                            ch = z
                    paid += np.count_nonzero(ch)
                    U[g_] += ch
                    Ht = (X.T * U) @ X / n
                    V = Ht if V is None else 0.5 * V + 0.5 * Ht
                high = max(high, U.max() / 0.25)
                if done is None and (np.abs(U - new) <= tol * new).all():
                    done = ps
                if ps in (1, 4, 10, 30, 60):
                    ev = np.linalg.eigvalsh(np.linalg.solve(L, np.linalg.solve(L, V).T))
                    log.append(f"{ps}: {np.mean(np.abs(U - new) > tol * new):.2f} off, U/C up to {U.max() / 0.25:.0f}, V in [{ev[0]:.2f}, {ev[-1]:.2f}], {paid / n:.2f} paid")
            print(f"mean: spread {spread}, {rule}: all within the tolerance after pass {done}, largest U/C {high:.0f}; pass " + "; ".join(log), flush=True)


for p in args.part.split(","):
    {"bound": part_bound, "run": part_run, "worst": part_worst, "mean": part_mean, "default": part_default}[p]()
