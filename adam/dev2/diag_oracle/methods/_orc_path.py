"""Path-metric engine of the ORACLE diagnostics of agent diag_oracle (not a method of the benchmark).

SAGA table estimator of core.saga_run (table filled at W = 0 and charged one pass, b = prob.b, iid batches) and a
step preconditioned by the inverse of the EXACT Hessian of F at the CURRENT iterate, H(W_r) = (1/n) sum_i C_i (x)
x_i x_i^T + lam I restricted to the gauge subspace 1^T W = 0, recomputed from all the rows, NOT charged (an
oracle), at the first update and then whenever the passes reach max(P + 1, 1.5 P), P the passes at the previous
refresh: refreshes at about 1, 2, 3, 4.5, 6.75, 10.1, 15.2, 22.8, 34.2, 51.3, 76.9 passes. Step forms:
    linear      S = lr H(W_r)^-1 omega                   (lr = 1: the Newton step taken with the SAGA estimate)
    normalized  S = lr q^passes H(W_r)^-1 omega / |omega|_{H(W_r)^-1}
Dense data only. A legal method building the same operator would pay K(K-1)/2 matrix passes per refresh
(Problem.weighted_gram charges s/n per Gram matrix of s rows)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

GROWTH = 1.5


def reduced_hessian_inverse(prob, W):
    """(Q, inverse of Q_f^T H(W) Q_f), Q = core.gauge_basis(K), Q_f = kron(Q, I_d) (row-major vec of W)."""
    X = prob._X
    n, d, K = prob.n, prob.d, prob.K
    P = core.softmax_rows(X @ W.T)
    Q = core.gauge_basis(K)
    m = K - 1
    PQ = P @ Q
    H = np.empty((m * d, m * d))
    for a in range(m):
        for c in range(a, m):
            w = (P @ (Q[:, a] * Q[:, c]) - PQ[:, a] * PQ[:, c]) / n
            B = (X * w[:, None]).T @ X
            H[a * d:(a + 1) * d, c * d:(c + 1) * d] = B
            if c != a:
                H[c * d:(c + 1) * d, a * d:(a + 1) * d] = B.T
    H[np.diag_indices_from(H)] += prob.lam
    H = 0.5 * (H + H.T)
    return Q, np.linalg.inv(H)


def run_path(prob, cfg, seed, rec, form):
    K, d, n = prob.K, prob.d, prob.n
    lr = float(cfg["lr"])
    q = float(cfg.get("q", 1.0))
    st = {"next": -1.0, "Q": None, "Hinv": None}

    def step(state, W, omega, t, info):
        p = float(info["passes"])
        if t == 0:
            info["rec"].note_memory(n * K + K * d + ((K - 1) * d) ** 2)
        if p >= st["next"]:
            st["Q"], st["Hinv"] = reduced_hessian_inverse(prob, W)
            st["next"] = max(p + 1.0, GROWTH * p)
        Q, Hinv = st["Q"], st["Hinv"]
        z = (Q.T @ omega).ravel()
        u = Hinv @ z
        if form == "linear":
            s = lr * u
        else:
            nrm = float(np.sqrt(max(z @ u, 0.0)))
            if nrm == 0.0:
                return np.zeros_like(W)
            s = (lr * q ** p / nrm) * u
        return Q @ s.reshape(K - 1, d)

    return core.saga_run(prob, cfg, seed, rec, step, b=prob.b, order="iid", remean=cfg.get("remean", True))
