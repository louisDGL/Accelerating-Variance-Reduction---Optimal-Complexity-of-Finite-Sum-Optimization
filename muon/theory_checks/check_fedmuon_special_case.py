"""FedMuon (Takezawa, Koloskova, Jiang, Stich, arXiv:2509.26337v1, Algorithm 1) against SAGA-Muon at batch one.

Claim checked (a derivation from the algorithm box, not a statement of that paper): with S = 1 sampled client per
round, K = 1 local step, alpha = 1 (no momentum), exact local gradients, control variates initialised at the local
gradients and the undefined "N" of line 17 read as n, one round of FedMuon in the spectral norm is

    X <- X - (eta / n) polar( grad f_i(X) - C_i + mean_j C_j ),      C_i <- grad f_i(X),

that is the batch-one SAGA estimator with a per-component table inside the fixed-length polar step, at the constant
step eta / n. The identity needs the ridge term inside the table (client i holds f_i = g_i + lam/2 |W|^2); the study
keeps the ridge term exact and outside the table, which gives other iterates when lam > 0. With S >= 2 FedMuon
averages S polar factors, the study takes the polar factor of the minibatch estimator: other iterates as well.

Least squares, n = 12 samples, W in R^{3 x 5}, 200 rounds, the same sampled indices on both sides.
Output of 2026-12-01: 4.4e-15, 2.0e-12 (identical iterates), 8.6e-02, 4.7e-01 (other iterates).
Run: python muon/theory_checks/check_fedmuon_special_case.py     (numpy only, about 1 s)
"""
import numpy as np

rng = np.random.default_rng(0)
n, K, d = 12, 3, 5
X = rng.standard_normal((n, d))
Y = rng.standard_normal((n, K))


def polar(M):
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    return U @ Vt


def lmo(M):                                    # argmin of <M, D> over the unit ball of the spectral norm
    return -polar(M)


def g(W, i):                                   # gradient of the loss part g_i(W) = |W x_i - y_i|^2 / 2
    return np.outer(W @ X[i] - Y[i], X[i])


def fedmuon(lam, S, eta, rounds, seed, alpha=1.0, local_steps=1):
    """Literal transcription of Algorithm 1 (lines 3-18), exact local gradients."""
    r = np.random.default_rng(seed)
    W = np.zeros((K, d))
    grad = lambda V, i: g(V, i) + lam * V      # noqa: E731   client i holds f_i = g_i + lam/2 |W|^2
    M = [grad(W, i) for i in range(n)]
    C = [m.copy() for m in M]
    Cbar = sum(C) / n
    out = [W.copy()]
    for _ in range(rounds):
        sampled = r.choice(n, size=S, replace=False)                     # line 3
        Xi, newC = {}, {}
        for i in sampled:
            Xl, Ml = W.copy(), M[i]                                      # line 6
            for _k in range(local_steps):
                Ml = (1 - alpha) * Ml + alpha * grad(Xl, i)              # line 8
                Xl = Xl + eta * lmo(Ml - C[i] + Cbar)                    # line 9
            M[i], newC[i], Xi[i] = Ml, Ml, Xl                            # line 11
        Cbar = Cbar + sum(newC[i] - C[i] for i in sampled) / n           # line 17, N read as n
        for i in sampled:
            C[i] = newC[i]
        W = (n - S) / n * W + sum(Xi[i] for i in sampled) / n            # line 18
        out.append(W.copy())
    return out


def saga_muon(lam, b, eta, rounds, seed, ridge_in_table):
    """Polar factor of the joint minibatch SAGA estimator, fixed length eta (the study: ridge_in_table=False)."""
    r = np.random.default_rng(seed)
    W = np.zeros((K, d))
    z = [g(W, i) + (lam * W if ridge_in_table else 0) for i in range(n)]
    zbar = sum(z) / n
    out = [W.copy()]
    for _ in range(rounds):
        B = r.choice(n, size=b, replace=False)
        fresh = {i: g(W, i) + (lam * W if ridge_in_table else 0) for i in B}
        omega = zbar + (0 if ridge_in_table else lam * W) + sum(fresh[i] - z[i] for i in B) / b
        W = W - eta * polar(omega)
        zbar = zbar + sum(fresh[i] - z[i] for i in B) / n
        for i in B:
            z[i] = fresh[i]
        out.append(W.copy())
    return out


def gap(a, b):
    return max(float(np.abs(x - y).max()) for x, y in zip(a, b))


eta, rounds = 0.3, 200
same0 = gap(fedmuon(0.0, 1, eta, rounds, 1), saga_muon(0.0, 1, eta / n, rounds, 1, False))
same1 = gap(fedmuon(0.5, 1, eta, rounds, 1), saga_muon(0.5, 1, eta / n, rounds, 1, True))
diff_ridge = gap(fedmuon(0.5, 1, eta, rounds, 1), saga_muon(0.5, 1, eta / n, rounds, 1, False))
diff_batch = gap(fedmuon(0.0, 4, eta, rounds, 1), saga_muon(0.0, 4, 4 * eta / n, rounds, 1, False))
print(f"S = 1, lam = 0  : FedMuon(eta) against SAGA-Muon b = 1 at step eta/n           max |difference| = {same0:.1e}")
print(f"S = 1, lam = 0.5: the same with the ridge term inside the table                max |difference| = {same1:.1e}")
print(f"S = 1, lam = 0.5: against the study's estimator (exact ridge term outside)     max |difference| = {diff_ridge:.1e}")
print(f"S = 4, lam = 0  : against the joint minibatch SAGA-Muon, b = 4, step 4 eta/n   max |difference| = {diff_batch:.1e}")
assert same0 < 1e-10 and same1 < 1e-10, "the special case S = K = alpha = 1 should coincide with batch-one SAGA-Muon"
assert diff_ridge > 1e-3 and diff_batch > 1e-3, "the two qualifiers (ridge outside the table, S >= 2) should matter"
print("OK")
