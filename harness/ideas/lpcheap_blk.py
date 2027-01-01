"""lpcheap_blk: Laplace propagation (Smola, Vishwanathan, Eskin 2003, one row per factor) with a structured curvature in the quadratic model of each row.

Any positive semi-definite curvature in the model of a row leaves LP's fixed point unchanged (each model is tangent to its row's loss where that row was last
visited), so the curvature may be chosen for its cost. Here the softmax curvature C = diag(p) - p p' of a row is replaced by gamma * diag(p (1 - p)): the
sum of the models then has K separate d x d blocks (one per class), and a visit costs about 2 K d^2 multiplications instead of (1 + k) k^2 d^2 (k = K - 1) for
exact LP. gamma = 2 is a majorizer of C (C is diagonally dominant) and, with two classes, gives exactly LP's iterates; gamma = 1 is the diagonal of C.
curv = "full" keeps the exact softmax curvature in K d unknowns (exact LP, a check; used when K d <= full_max); with rank = r > 0 the curvature of a
row's model is C truncated to its r largest eigenpairs (below C: no curvature is added where the row has none), which makes LP's updates of rank r.
Each visit: the row's model is taken out (cavity), the scores u minimize the row's true loss plus the cavity (K coupled numbers, damped Newton), the model is
made again at u, the point and the blocks are corrected by rank-one (rank-K) updates. Rows in one random order, the same at every pass. No step size.
Counting: one read per visit (prob.rows pays the score w.x); the products with the blocks are arithmetic, as in the study's count for LP (gritl.c)."""
import numpy as np

KNOBS = {"gamma": 2.0, "curv": "block", "full_max": 0, "newton": 30, "rank": 0}


def _dense(x):
    return x.toarray() if hasattr(x, "toarray") else np.asarray(x, float)


def _soft(u):
    e = np.exp(u - u.max())
    return e / e.sum()


def _solve_block(zm, sm, y, u0, iters):
    """min_u loss(u) + sum (u - zm)^2 / (2 sm), loss = logsumexp(u) - u_y; damped Newton, the Hessian diag(p + 1/sm) - p p' solved by Sherman-Morrison."""
    a = 1.0 / sm
    u = u0.copy()

    def obj(u):
        m = u.max()
        return m + np.log(np.exp(u - m).sum()) - u[y] + 0.5 * (a * (u - zm) ** 2).sum()
    f = obj(u)
    for _ in range(iters):
        p = _soft(u)
        g = p + a * (u - zm)
        g[y] -= 1.0
        if (g * g).sum() < 1e-26:
            break
        Dg = p + a
        q = p / Dg
        step = -(g / Dg + q * (q @ g) / (1.0 - p @ q))
        t = 1.0
        while True:
            un = u + t * step
            fn = obj(un)
            if fn <= f + 1e-12 * (1 + abs(f)) or t < 1e-8:
                break
            t *= 0.5
        u, f = un, fn
    return u


def _solve_full(zm, A, y, u0, iters):
    """min_u loss(u) + (u - zm)' A (u - zm) / 2, A = inverse of the cavity covariance of the scores (K x K); damped Newton."""
    u = u0.copy()

    def obj(u):
        m = u.max()
        e = u - zm
        return m + np.log(np.exp(u - m).sum()) - u[y] + 0.5 * e @ A @ e
    f = obj(u)
    for _ in range(iters):
        p = _soft(u)
        g = p + A @ (u - zm)
        g[y] -= 1.0
        if (g * g).sum() < 1e-26:
            break
        H = np.diag(p) - np.outer(p, p) + A
        step = -np.linalg.solve(H, g)
        t = 1.0
        while True:
            un = u + t * step
            fn = obj(un)
            if fn <= f + 1e-12 * (1 + abs(f)) or t < 1e-8:
                break
            t *= 0.5
        u, f = un, fn
    return u


def _curv(p, rank):
    C = np.diag(p) - np.outer(p, p)
    if rank <= 0 or rank >= len(p) - 1:
        return C
    e, U = np.linalg.eigh(C)
    U = U[:, -rank:] * np.maximum(e[-rank:], 0.0)
    return U @ np.linalg.eigh(C)[1][:, -rank:].T


def run(prob, knobs, seed, rec):
    n, d, K, lam = prob.n, prob.d, prob.K, prob.lam
    gam, iters, rank = float(knobs["gamma"]), int(knobs["newton"]), int(knobs["rank"])
    full = knobs["curv"] == "full" or K * d <= int(knobs["full_max"])
    y_all = np.asarray(prob.labels(), int)
    order = np.random.default_rng(seed).permutation(n)
    W = prob.start(seed)                                   # (K, d)
    ZO, GO = np.zeros((n, K)), np.zeros((n, K))            # scores and slopes of each row's model, where it was made
    seen = np.zeros(n, bool)
    if full:
        D = K * d
        P = np.eye(D) / (n * lam)
        PO = np.zeros((n, K))                              # probabilities at the last visit (curvature diag(p) - p p')
        rec.note_memory(D * D + 3 * n * K)
    else:
        P = np.repeat((np.eye(d) / (n * lam))[None], K, axis=0)   # (K, d, d): inverse of each class block
        CO = np.zeros((n, K))                              # curvature of each row's model, per class
        rec.note_memory(K * d * d + 3 * n * K)
    eK = np.eye(K)
    while True:
        for i in order:
            x = _dense(prob.rows([i]))[0]                  # one read: pays the score w.x below
            y = y_all[i]
            z = W @ x
            if full:
                V = (P.reshape(D, K, d) @ x)               # (D, K): P (e_a (x) x)
                G = (V.reshape(K, d, K) * x[None, :, None]).sum(1)      # (K, K)
                if seen[i]:
                    po = PO[i]
                    Co = _curv(po, rank)
                    gm = GO[i] + Co @ (z - ZO[i])
                    T = np.linalg.inv(eK - G @ Co)
                    CoT = Co @ T
                    Vm = V + V @ (CoT @ G)
                    Gm = G + G @ CoT @ G
                else:
                    Co = CoT = None
                    gm, Vm, Gm = np.zeros(K), V, G
                Gm = 0.5 * (Gm + Gm.T)
                zm = z + Gm @ gm
                u = _solve_full(zm, np.linalg.inv(Gm), y, z if seen[i] else zm, iters)
                p = _soft(u)
                r = p - eK[y]
                W += (Vm @ (gm - r)).reshape(K, d)
                Cn = _curv(p, rank)
                M = Cn @ np.linalg.inv(eK + Gm @ Cn)
                if CoT is not None:
                    P += V @ CoT @ V.T
                P -= Vm @ M @ Vm.T
                PO[i] = p
            else:
                v = P @ x                                  # (K, d)
                s = v @ x                                  # (K,)
                co = CO[i]
                den = 1.0 - co * s
                sm = s / den
                gm = GO[i] + co * (z - ZO[i])
                zm = z + sm * gm
                u = _solve_block(zm, sm, y, z if seen[i] else zm, iters)
                p = _soft(u)
                r = p - eK[y]
                cn = gam * p * (1.0 - p)
                W += (v / den[:, None]) * (gm - r)[:, None]
                alpha = co / den - cn / (den * den * (1.0 + cn * sm))
                P += alpha[:, None, None] * (v[:, :, None] * v[:, None, :])
                CO[i] = cn
            ZO[i], GO[i], seen[i] = u, r, True
            if rec(W):
                return
