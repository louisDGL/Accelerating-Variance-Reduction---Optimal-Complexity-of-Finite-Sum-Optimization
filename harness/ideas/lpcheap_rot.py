"""lpcheap_rot: Laplace propagation (Smola, Vishwanathan, Eskin 2003) with a block structured, shift-invariant curvature in the model of each row.

The classes are rotated by an orthogonal K x K matrix Q whose last column is 1/sqrt(K) (the direction along which softmax does not change); that rotated
class is dropped (its weights stay 0: the ridge alone acts on it, and the optimum has none), the K - 1 others get one d x d block each. The curvature of a
row's model is gamma * diag(Q_k' C Q_k), C = diag(p) - p p': any positive semi-definite curvature keeps LP's fixed point (each model is tangent to its row's
loss where it was last visited). With two classes and gamma = 1 this is exactly LP. A visit costs about 2 (K - 1) d^2 multiplications (exact LP: K (K-1)^2 d^2).
basis = "helmert" (fixed) or "data" (the rotation that diagonalizes the mean of C over the rows of the first pass, fixed after it).
Counting: one read per visit (prob.rows pays the score); products with the blocks are arithmetic, as in the study's count for LP (gritl.c)."""
import numpy as np

KNOBS = {"gamma": 1.0, "newton": 30, "basis": "helmert"}


def _dense(x):
    return x.toarray() if hasattr(x, "toarray") else np.asarray(x, float)


def _soft(u):
    e = np.exp(u - u.max())
    return e / e.sum()


def helmert(K):
    """Orthonormal K x K, last column 1/sqrt(K)."""
    A = np.concatenate([np.ones((K, 1)), np.eye(K)[:, :K - 1]], axis=1)
    Q, _ = np.linalg.qr(A)
    Q = Q[:, list(range(1, K)) + [0]]
    Q[:, -1] = np.abs(Q[:, -1])
    return Q


def _solve(zm, a, y, Qk, u0, iters):
    """min over rotated scores t of loss(Qk t) + sum a (t - zm)^2 / 2; damped Newton."""
    t = u0.copy()

    def obj(t):
        u = Qk @ t
        m = u.max()
        return m + np.log(np.exp(u - m).sum()) - u[y] + 0.5 * (a * (t - zm) ** 2).sum()
    f = obj(t)
    for _ in range(iters):
        p = _soft(Qk @ t)
        r = p.copy()
        r[y] -= 1.0
        g = Qk.T @ r + a * (t - zm)
        if (g * g).sum() < 1e-26:
            break
        Qp = Qk.T @ p
        H = (Qk.T * p) @ Qk - np.outer(Qp, Qp) + np.diag(a)
        step = -np.linalg.solve(H, g)
        s = 1.0
        while True:
            tn = t + s * step
            fn = obj(tn)
            if fn <= f + 1e-12 * (1 + abs(f)) or s < 1e-8:
                break
            s *= 0.5
        t, f = tn, fn
    return t


def run(prob, knobs, seed, rec):
    n, d, K, lam = prob.n, prob.d, prob.K, prob.lam
    k = K - 1
    gam, iters = float(knobs["gamma"]), int(knobs["newton"])
    Q = helmert(K)
    Qk = Q[:, :k]
    y_all = np.asarray(prob.labels(), int)
    order = np.random.default_rng(seed).permutation(n)
    Wt = np.zeros((k, d))                                   # rotated weights; W = Qk Wt
    ZO, GO, CO = np.zeros((n, k)), np.zeros((n, k)), np.zeros((n, k))
    seen = np.zeros(n, bool)
    P = np.repeat((np.eye(d) / (n * lam))[None], k, axis=0)
    rec.note_memory(k * d * d + 3 * n * k)
    eK = np.eye(K)
    while True:
        for i in order:
            x = _dense(prob.rows([i]))[0]                  # one read: pays the score below
            y = y_all[i]
            z = Wt @ x
            v = P @ x
            s = v @ x
            co = CO[i]
            den = 1.0 - co * s
            sm = s / den
            gm = GO[i] + co * (z - ZO[i])
            zm = z + sm * gm
            t = _solve(zm, 1.0 / sm, y, Qk, z if seen[i] else zm, iters)
            p = _soft(Qk @ t)
            r = Qk.T @ (p - eK[y])
            C = np.diag(p) - np.outer(p, p)
            cn = gam * np.einsum("aj,ab,bj->j", Qk, C, Qk)
            Wt += (v / den[:, None]) * (gm - r)[:, None]
            alpha = co / den - cn / (den * den * (1.0 + cn * sm))
            P += alpha[:, None, None] * (v[:, :, None] * v[:, None, :])
            CO[i], ZO[i], GO[i], seen[i] = cn, t, r, True
            if rec(Qk @ Wt):
                return
