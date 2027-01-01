"""cox_saga: a SAGA-type step for ridge Cox regression, written on the Poisson form of the partial likelihood (exploration of 1 January 2027, agent cox).

The gradient of F(w) = (1/n) sum_events [log S_i(w) - x_i'w] + lam/2 |w|^2 is (1/n) X' r + lam w with r_j = exp(eta_j) H_j - delta_j, where H_j is the Breslow cumulative
hazard at t_j (a suffix sum over event times of d_g / S_g). With H held fixed, r_j is the error of a Poisson row with offset log H_j. The method keeps a table of stored
scores eta_j (one float per row) and stored errors r_j; the risk-set sums S and H are recomputed from the table of scores (O(n) arithmetic, no read of the data) `refresh`
times per pass; each row visit is an implicit (proximal) Poisson step solved in closed form with the Wright omega function; J is the mean of x_j r_j over the table.

Rows sorted by decreasing time (risk sets are prefixes); P is a coxbench.Cox problem (X centred and scaled, tie groups by Breslow).
"""
import time
import numpy as np
from scipy.special import wrightomega


def run(P, gamma_mult=1.0, b=16, refresh=4, passes=30, seed=0, every=0.25, average=0.0):
    """Returns a list of (reads, seconds, nd_units, w) checkpoints; F is evaluated afterwards by the caller (not timed, not counted)."""
    rng = np.random.default_rng(seed)
    X, e, lam, n, d = P.X, P.e, P.lam, P.n, P.d
    t0 = time.perf_counter()
    w = np.zeros(d)
    eta_tab = np.zeros(n)
    u, S, H, _, m = P.breslow(eta_tab)                      # w = 0: scores known without a read
    Hs = np.maximum(H, 1e-300)
    r_tab = u * H - e
    J = X.T @ r_tab / n                                     # first read of every row (the row norms come in the same pass)
    rn2 = np.einsum("ij,ij->i", X, X)
    reads, units = 1.0, 1.0
    L = float(np.mean(u * H * rn2))                         # mean curvature of the Poisson rows at the start
    gamma = gamma_mult / L
    chk, next_chk = [(reads, time.perf_counter() - t0, units, w.copy())], reads + every
    since, per_refresh = 0, max(b, n // max(1, refresh))
    wbar, nbar = np.zeros(d), 0
    for p in range(passes):
        perm = rng.permutation(n)
        for k in range(0, n, b):
            B = perm[k:k + b]
            nb = len(B)
            XB = X[B]
            etaB = XB @ w
            s = gamma * rn2[B] / nb
            a = etaB - m + s * (r_tab[B] + e[B]) + np.log(Hs[B])
            y = wrightomega(np.log(s) + a).real / s           # y = q + delta solves y = exp(eta - m - s (y - delta - r_old)) H
            q = y - e[B]
            g = XB.T @ (q - r_tab[B])
            w -= gamma * (g / nb + J + lam * w)
            J += g / n
            r_tab[B] = q
            eta_tab[B] = np.log(np.maximum(y, 1e-300) / Hs[B]) + m   # the score at which the stored error holds
            reads += nb / n
            units += 2.0 * nb / n
            since += nb
            if since >= per_refresh:
                u, S, H, _, m = P.breslow(eta_tab)
                Hs = np.maximum(H, 1e-300)
                since = 0
            if average > 0 and p + k / n >= passes - average:
                wbar += w; nbar += 1
            if reads >= next_chk:
                chk.append((reads, time.perf_counter() - t0, units, w.copy()))
                next_chk += every
    if nbar:
        chk.append((reads, time.perf_counter() - t0, units, wbar / nbar))
    return chk
