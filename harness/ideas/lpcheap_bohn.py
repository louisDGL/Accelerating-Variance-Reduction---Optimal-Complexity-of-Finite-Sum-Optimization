"""lpcheap_bohn: Laplace propagation with a fixed curvature in every row's model (Boehning's bound): LP's implicit visit at the arithmetic of a row method.

Any positive semi-definite curvature in a row's model keeps LP's fixed point (each model is tangent where its row was last visited). With the bound
C = diag(p) - p p' <= Pi / 2 (Boehning 1992; Pi = I - 11'/K) for every row, the sum of the models has the fixed matrix M = n lam I + X'X / 2 in each of the
K - 1 rotated classes (Helmert basis, the direction 1 dropped). It is formed once (the rows of one pass: n reads), the rows are whitened by its Cholesky
factor once (a product with a matrix made from the data alone), and then a visit costs about 2 (K - 1) d multiplications plus a small Newton solve: the
row's true loss plus the cavity (isotropic in the whitened coordinates) is minimized exactly, the model is made again at the new scores, the point moves
along the whitened row. Start: every model tangent at w = 0 (the scores there are 0, no read), i.e. one exact majorization step from 0.
Counting: the pass that forms X'X (n reads), then one read per visit (prob.charge: the whitened rows are held out of sight of the meter).
Memory: a whitened copy of the rows (n d numbers), as a compiled form would whiten each row on the fly at d^2 / 2 multiplications instead.
rec is called at the checkpoints of the harness's grid, as methods/ramp_newton.py does."""
import numpy as np

KNOBS = {"beta": 0.5, "newton": 30}

GRID = np.array([0.05, 0.1, 0.15, 0.2] + [i / 4 for i in range(1, 33)] + [8 + i / 2 for i in range(1, 25)] + list(range(21, 101)), float)


def _dense(x):
    return x.toarray() if hasattr(x, "toarray") else np.asarray(x, float)


def _soft(u):
    e = np.exp(u - u.max())
    return e / e.sum()


def helmert(K):
    A = np.concatenate([np.ones((K, 1)), np.eye(K)[:, :K - 1]], axis=1)
    Q, _ = np.linalg.qr(A)
    Q = Q[:, list(range(1, K)) + [0]]
    return Q


def _solve(zm, a, y, Qk, t0, iters):
    """min over rotated scores t of loss(Qk t) + a |t - zm|^2 / 2; damped Newton."""
    t = t0.copy()

    def obj(t):
        u = Qk @ t
        m = u.max()
        return m + np.log(np.exp(u - m).sum()) - u[y] + 0.5 * a * ((t - zm) ** 2).sum()
    f = obj(t)
    k = len(t)
    for _ in range(iters):
        p = _soft(Qk @ t)
        r = p.copy()
        r[y] -= 1.0
        g = Qk.T @ r + a * (t - zm)
        if g @ g < 1e-26:
            break
        Qp = Qk.T @ p
        H = (Qk.T * p) @ Qk - np.outer(Qp, Qp) + a * np.eye(k)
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
    beta, iters = float(knobs["beta"]), int(knobs["newton"])
    Qk = helmert(K)[:, :k]
    y_all = np.asarray(prob.labels(), int)
    X = _dense(prob.rows())                                # one pass: n reads, pays for the matrix below
    M = n * lam * np.eye(d) + beta * (X.T @ X)
    R = np.linalg.cholesky(M).T                            # M = R'R, R upper
    Xt = np.linalg.solve(R.T, X.T).T                       # whitened rows: x~ = R^-T x, so x'M^-1 x = |x~|^2
    del X
    s_all = (Xt * Xt).sum(1)
    G0 = (np.full((n, K), 1.0 / K) - np.eye(K)[y_all]) @ Qk  # slopes at w = 0, rotated (n, k)
    Th = -(G0.T @ Xt)                                      # minimizer of the models tangent at 0 (whitened)
    ZO, GO = np.zeros((n, k)), G0
    rec.note_memory(n * d + 2 * n * k + d * d)
    order = np.random.default_rng(seed).permutation(n)
    eK = np.eye(K)

    def point():
        return Qk @ np.linalg.solve(R, Th.T).T             # W = Qk Th R^-T

    nxt = [0]

    def report(force=False):
        ps = rec.passes()
        while nxt[0] < len(GRID) and ps >= GRID[nxt[0]] - 1e-12:
            nxt[0] += 1
            force = True
        return rec(point()) if force else False

    if report(True):
        return
    while True:
        for i in order:
            prob.charge(1)                                 # the score of this visit: one read
            xt, s, y = Xt[i], s_all[i], y_all[i]
            z = Th @ xt
            gm = GO[i] + beta * (z - ZO[i])
            den = 1.0 - beta * s
            sm = s / den
            zm = z + sm * gm
            t = _solve(zm, 1.0 / sm, y, Qk, z, iters)
            r = Qk.T @ (_soft(Qk @ t) - eK[y])
            Th += np.outer(gm - r, xt / den)
            ZO[i], GO[i] = t, r
            if report():
                return
