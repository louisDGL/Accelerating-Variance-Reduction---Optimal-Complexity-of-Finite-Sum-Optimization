"""Engine of the lineage base_published: Regularized Newton with Lazy Hessians (Doikov, Chayti, Jaggi, "Second-order
optimization with lazy Hessians", ICML 2023, arXiv:2212.00781v3; no SPEC: not a method file).

As read on the rendered pages of arXiv:2212.00781v3:
  * Algorithm 2, page 6: input x_0, m >= 1, M >= 0; for k = 0, 1, ...: z_k = x_{pi(k)} (last snapshot point);
    lambda_k = sqrt(M ||grad f(x_k)||_*); x_{k+1} = x_k - (grad^2 f(z_k) + lambda_k B)^{-1} grad f(x_k).
  * eq. (10), page 4: pi(k) = k - k mod m (the Hessian is recomputed every m iterations).
  * eq. (2), page 3: ||x|| = <Bx, x>^(1/2) for a fixed symmetric positive definite B, ||g||_* = <g, B^{-1} g>^(1/2).
  * page 5 (first paragraph): for f(x) = (1/n) sum phi(<a_i, x>) "it is convenient to use the matrix B := A^T A to
    define our primal norm (2)": the Lipschitz constant of the Hessian then depends only on phi; with B = I it
    depends on ||A||. Experiments, page 8, eq. (31): B = sum_i a_i a_i^T + delta I, delta > 0 "a small perturbation
    parameter", and "the regularization parameter is fixed as M := 1"; "the best frequency is m := d".
  * eq. (20), page 6: the theory's M = 3 m L (L the Lipschitz constant of the Hessian in the norm of B: not known
    here; M is tuned).
  * Section 6.1, page 7: one factorization of B^{-1/2} grad^2 f(z) B^{-1/2} = V Lambda V^T per snapshot, after
    which every lazy step costs a matrix-vector product: implemented as the generalized symmetric eigenproblem
    (scipy.linalg.eigh(H, B): V^T B V = I, V^T H V = diag(w)), so that (H + lambda B)^{-1} = V diag(1/(w + lambda))
    V^T and ||g||_*^2 = ||V^T g||^2 (B^{-1} = V V^T).

Softmax form used here. B = I_K (x) (X^T X/n + lam I): the matrix A^T A of the paper for the features (one weighted
Gram matrix on all rows, one matrix pass, charged once per run), divided by n like the objective, with delta = lam
(our fixed rule for the paper's "small perturbation parameter": the ridge of the objective itself), one copy per
class. The Hessian at the snapshot is exact: lam I + (1/n) sum_i (diag(p_i) - p_i p_i^T) (x) x_i x_i^T, assembled from
the K (K - 1)/2 weighted Gram matrices of its off-diagonal blocks on all rows (prob.weighted_gram: one matrix pass
each), the diagonal blocks from the zero row sums (as newton_exact.py and sketchysaga_ssn.py); the probabilities are
those of the full residuals already computed for the gradient at the snapshot (free).

Charges: one pass per iteration (the full gradient at x_k: prob.full_residuals, n component gradients, then
prob.full_backproject, free); no function value and no line search (Algorithm 2 has none); K (K - 1)/2 matrix passes
per snapshot (every m iterations) and one matrix pass for B; eigendecompositions in seconds only.

Resource rule (as _bp_ssn.py, fixed before any run): K d > KD_MAX = 4096 is not attempted (MNIST); the run makes no
update. Dense data only (weighted_gram)."""
import numpy as np
import scipy.linalg as sla

KD_MAX = 4096
LAST = {}


def exact_hessian(prob, R):
    """(K d) x (K d) Hessian of F at the point whose full residuals are R. Charges K (K - 1)/2 matrix passes."""
    K, d, n = prob.K, prob.d, prob.n
    P = prob.probabilities(R)
    H = np.zeros((K, d, K, d))
    for k in range(K):
        for j in range(k + 1, K):
            Bkj = prob.weighted_gram(None, -P[:, k] * P[:, j] / n)
            H[k, :, j, :] = Bkj
            H[j, :, k, :] = Bkj
            H[k, :, k, :] -= Bkj
            H[j, :, j, :] -= Bkj
    H = H.reshape(K * d, K * d)
    H[np.diag_indices_from(H)] += prob.lam
    return H


def lazy_loop(prob, rec, M, m):
    n, K, d, lam = prob.n, prob.K, prob.d, prob.lam
    LAST.clear()
    LAST.update({"M": M, "m": m, "iterations": 0, "snapshots": 0, "declined": False})
    if K * d > KD_MAX:
        LAST["declined"] = True
        rec.note_memory(0)
        return np.zeros((K, d))
    Gd = prob.weighted_gram(None) / n                     # one matrix pass
    Gd[np.diag_indices_from(Gd)] += lam
    B = np.kron(np.eye(K), Gd)
    rec.note_memory(n * K + 3 * (K * d) ** 2 + d * d + 4 * K * d)   # residuals, B, H, V, the feature Gram, vectors
    W = np.zeros((K, d))
    R = prob.full_residuals(W)
    G = prob.full_backproject(R) / n + lam * W
    k = 0
    w = V = None
    while not rec.stop:
        if k % m == 0:                                    # snapshot z_k = x_k: exact Hessian, one factorization
            H = exact_hessian(prob, R)
            w, V = sla.eigh(H, B, check_finite=True)
            del H
            LAST["snapshots"] += 1
        gv = V.T @ G.ravel()
        lam_k = np.sqrt(M * float(np.linalg.norm(gv)))    # sqrt(M ||g||_*)
        h = V @ (gv / (w + lam_k))
        W = W - h.reshape(K, d)
        LAST["iterations"] += 1
        rec.after_update(W)
        if rec.stop or not rec.room(n):
            break
        R = prob.full_residuals(W)
        G = prob.full_backproject(R) / n + lam * W
        k += 1
    return W
