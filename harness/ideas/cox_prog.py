"""cox_prog: progressive-subsample Newton for ridge Cox regression (exploration of 1 January 2027, agent cox).

Stage k runs Newton (one fused pass per iteration, as R survival's coxfit6: loss, score and information accumulated in one loop in time order) on a nested random
subsample of m_k = m0 * grow^k rows, with the risk sets restricted to the subsample and the same ridge per row; the stage stops when the Newton decrement satisfies
dec^2 / 2 <= c * d / m_k (the order of the subsample's own sampling error, derived from F_m(w_m) - F_m(w*) ~ d / (2m)), then the last stage is Newton on all rows.
A pass over m rows counts m/n reads. Rows of P are sorted by decreasing time, so sorted subsample indices keep the time order.
"""
import time
import numpy as np


def newton_pass(Q, w):
    """One fused pass at w: F, gradient, Hessian (numpy stands in for the fused loop; it reads each of the m rows once)."""
    eta = Q.X @ w
    g, A = Q.grad_hess(eta, w)
    return Q.F(eta, w), g, A


def grad_pass(Q, w):
    """One fused pass at w: F and gradient only (about 3 d multiply-adds a row)."""
    eta = Q.X @ w
    u, S, H, loss, m = Q.breslow(eta)
    return loss + 0.5 * Q.lam * (w @ w), Q.X.T @ (u * H - Q.e) / Q.n + Q.lam * w


def frozen_stage(Q, w, A, maxit, on_pass, refresh=0.0):
    """Full rows, the Hessian of the last subsample stage kept fixed: D = -A^-1 g, step halving on F; one cheap pass per iteration.
    refresh > 0: when the decrement g'A^-1 g shrank by less than the factor `refresh` in one step, or after a halving, one full Newton pass (its Hessian on all
    rows) replaces A (a safeguard against a Hessian frozen from too few rows)."""
    Lc = np.linalg.cholesky(A)
    F, g = grad_pass(Q, w)
    if on_pass(Q, w, F, gram=False):
        return w
    beta, half, dec_old, bad = w.copy(), 0, None, False
    while maxit > 0:
        D = -np.linalg.solve(Lc.T, np.linalg.solve(Lc, g))
        dec2 = -(g @ D)
        if refresh > 0 and (bad or (dec_old is not None and dec2 > refresh * dec_old)):
            maxit -= 1
            F, g, A = newton_pass(Q, beta)
            if on_pass(Q, beta, F):
                return beta
            Lc = np.linalg.cholesky(A)
            D = -np.linalg.solve(Lc.T, np.linalg.solve(Lc, g))
            dec2 = -(g @ D)
        dec_old, bad = dec2, False
        new = beta + D
        stop = False
        while maxit > 0:
            maxit -= 1
            Fn, gn = grad_pass(Q, new)
            stop = on_pass(Q, new, Fn, gram=False)
            if Fn <= F:
                beta, F, g, half = new, Fn, gn, 0
                break
            half += 1
            bad = True
            new = (new + half * beta) / (half + 1)
            if stop:
                return beta
        if stop:
            return beta
    return beta


def newton_stage(Q, w, stop_dec2, maxit, on_pass, final=False, keep=None):
    F, g, A = newton_pass(Q, w); on_pass(Q, w, F)
    half, beta = 0, w.copy()
    while maxit > 0:
        D = -np.linalg.solve(A, g)
        dec2 = -(g @ D)
        if keep is not None:
            keep["A"] = A
        if not final and dec2 / 2 <= stop_dec2:
            return beta
        new = beta + D
        while maxit > 0:
            maxit -= 1
            Fn, gn, An = newton_pass(Q, new)
            stop = on_pass(Q, new, Fn)
            if Fn <= F or not np.isfinite(F):
                beta, F, g, A, half = new, Fn, gn, An, 0
                break
            half += 1
            new = (new + half * beta) / (half + 1)              # coxfit6's step halving
            if stop:
                return beta
        if final and on_pass(Q, beta, None):
            return beta
    return beta


def run(P, seed=0, m0=None, grow=4, c=0.1, maxit_stage=8, maxit_final=40, checker=None, final="newton", cap=None, refresh=0.0):
    """checker(w) -> True when the oracle says the target is reached (it is paused out of the clock). Returns list of (reads, seconds, units, F_full or None, w)."""
    rng = np.random.default_rng(seed)
    n, d = P.n, P.d
    m = n if m0 is None else int(min(n, m0))
    perm = rng.permutation(n)
    pts, st = [], {"reads": 0.0, "units": 0.0, "paused": 0.0, "t0": time.perf_counter(), "done": False}

    def on_pass(Q, w, F, gram=True):
        if F is None:
            return st["done"]
        st["reads"] += Q.n / n
        st["units"] += (Q.n / n) * ((d + 1) / 2 * (1 + len(Q.gend) / Q.n) + 2) + d ** 3 / (3 * n) if gram else 2 + d * d / n
        t = time.perf_counter()
        sec = t - st["t0"] - st["paused"]
        pts.append((st["reads"], sec, st["units"], w.copy()))
        if checker is not None:
            st["done"] = bool(checker(w))
        st["paused"] += time.perf_counter() - t
        return st["done"]

    w = np.zeros(d)
    sizes = []
    top = n if cap is None else min(n, max(m, int(cap * n / d)))          # cap: largest stage about cap * n / d rows (its Gram costs about cap/2 full passes of d)
    while m < top:
        sizes.append(m); m *= grow
    keep = {}
    for mk in sizes:
        idx = np.sort(perm[:mk])
        Q = P.sub(idx)
        w = newton_stage(Q, w, c * d / mk, maxit_stage, on_pass, keep=keep)
        if st["done"]:
            return pts
    if final == "frozen" and "A" in keep:
        frozen_stage(P, w, keep["A"], maxit_final * 4, on_pass, refresh=refresh)
    else:
        newton_stage(P, w, 0.0, maxit_final, on_pass, final=True)
    return pts
