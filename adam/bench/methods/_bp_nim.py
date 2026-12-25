"""Engine of bp_nim: NIM, the Newton-type incremental method of Rodomanov and Kropotov, "A Superlinearly-Convergent
Proximal Newton-Type Method for the Optimization of Finite Sums", ICML 2016, PMLR 48 (rendered pages 3 to 8 of the
proceedings PDF read by the auditor audit_pub). Role published. Dense data (needs Gram matrices).

METHOD. Page 2-3: the model m_k(x) = (1/n) sum_i [f_i(v_i) + grad f_i(v_i)'(x - v_i) + (1/2)(x - v_i)' H_i(v_i) (x - v_i)] + h(x),
v_i = the point where component i was last visited; x_{k+1} = alpha argmin m_k + (1 - alpha) x_k; then component i_k of
the model is moved to x_{k+1}. Algorithm 1, page 4, with (6), (7): H, u = (1/n) sum H_i v_i, g = (1/n) sum grad f_i updated
by differences. Section 4.1, page 5: H = 0, u = 0, g = 0 at the start and no subtraction during the first pass ("In our
experiments we use the third strategy"). Section 4.2, page 5: cyclic order ("In all our experiments we observed that NIM
always converges faster under the cyclic order"). Section 4.3: linear models store scalars. Section 5, page 6: unit step,
x_0 = 0, lambda = 1/n, problem (12) = the binary problem of this benchmark; mini-batches (their best size 100).

SOFTMAX FORM (derived). f_i(W) = logsumexp(W x_i) - (W x_i)_{y_i}; H_i = (diag(p) - p p') (x) x x', and H_i(v) v needs the
logits z = v x_i only up to a constant, which log p gives: H_i(v) v = (p o z - p (p.z)) (x) x. h = (lam/2)|W|^2: the inner
problem is (H + lam I) x = u - g, solved exactly (Cholesky; the paper uses conjugate gradients to the tolerance (9)).

IMPLEMENTER'S CHOICES. The cycle is one permutation of the rows drawn from the seed and kept for the whole run ("cyc":
the paper does not say in which order its files are read; stored orders sorted by class would be unfair to it); option
"rr": a fresh permutation per pass. Batch: prob.b = 128.
CHARGES. Per batch: prob.residuals (b component gradients), one prob.backproject on the same rows (their second half),
K(K-1)/2 prob.weighted_gram on the same rows with weights new minus old (b/n matrix passes each). So one pass costs
1 + K(K-1)/2. The linear solve is not charged (seconds only), as for every Newton-type method of the roster."""
import os
import sys

import numpy as np
import scipy.linalg as sla

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402,F401

KD_MAX = 4096
LAST = {}


def nim_loop(prob, rec, seed, alpha=1.0, order="cyc"):
    n, K, d, lam, b = prob.n, prob.K, prob.d, prob.lam, int(prob.b)
    W = np.zeros((K, d))
    LAST.clear()
    LAST.update({"declined": False, "iters": 0})
    if K * d > KD_MAX or prob.sparse:
        LAST["declined"] = True
        rec.note_memory(0)
        return W
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
    H = np.zeros((K, d, K, d))
    ug = np.zeros((K, d))                  # u - g
    Pold = np.zeros((n, K))                # p_i(v_i); 0 = component not in the model yet
    Qold = np.zeros((n, K))                # row coefficients of u - g
    rec.note_memory(2 * n * K + 2 * (K * d) ** 2 + 2 * K * d)
    diag = np.arange(K * d)
    perm = rng.permutation(n)
    while not rec.stop:
        for s in range(0, n, b):
            idx = np.sort(perm[s:s + b])
            if rec.stop or not rec.room(len(idx)):
                return W
            R = prob.residuals(W, idx)
            P = np.asarray(prob.probabilities(R, idx))
            Z = np.log(np.maximum(P, 1e-300))
            PZ = P * Z
            Q = PZ - P * PZ.sum(axis=1, keepdims=True) - R
            ug += prob.backproject(Q - Qold[idx], idx) / n
            Po = Pold[idx]
            for k in range(K):
                for j in range(k + 1, K):
                    B = prob.weighted_gram(idx, (Po[:, k] * Po[:, j] - P[:, k] * P[:, j]) / n)
                    H[k, :, j, :] += B
                    H[j, :, k, :] += B
                    H[k, :, k, :] -= B
                    H[j, :, j, :] -= B
            Pold[idx], Qold[idx] = P, Q
            A = H.reshape(K * d, K * d).copy()
            A[diag, diag] += lam
            try:
                x = sla.cho_solve(sla.cho_factor(A, lower=True, overwrite_a=True, check_finite=False), ug.ravel(),
                                  check_finite=False).reshape(K, d)
            except sla.LinAlgError:
                x = np.linalg.lstsq(A, ug.ravel(), rcond=None)[0].reshape(K, d)
            W = alpha * x + (1.0 - alpha) * W
            LAST["iters"] += 1
            rec.after_update(W)
        if order == "rr":
            perm = rng.permutation(n)
    return W
