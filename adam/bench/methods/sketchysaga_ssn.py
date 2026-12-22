"""SketchySAGA with the subsampled-Newton (SSN) preconditioner, PROMISE suite.

Source: Frangella, Rathore, Zhao, Udell, "PROMISE: Preconditioned Stochastic Optimization Methods by Incorporating
Scalable Curvature Estimates", arXiv:2309.02014v3 (metadata checked through the arXiv API). Read on the rendered
pages of the arXiv PDF: Section 2.1.1, eq. (1)-(2) and Lemma 1 (page 8); Algorithms 1 and 2 (page 9); Section 2.2,
defaults rho = 1e-3, r = 10, b_H = floor(sqrt(n)) (page 11); Algorithm 4, SketchySAGA (page 17); its default
hyperparameters and the step actually used, eta = max{1/(2(nu n + lambda_P)), 1/(3 lambda_P)} (pages 17-18).
Details not in the paper were read in the authors' public code (github.com/udellgroup/PROMISE, files
opts/sketchysaga.py, preconditioners/ssn.py, nystrom.py, preconditioner.py, models/logistic.py, experiment.py,
utils.py; read as text, never executed).

The loop (Algorithm 4, with the table of residuals of the paper's "improved algorithm", page 18):
    table psi_0 = 0 (no initial pass), table average x_0 = 0;
    every u = ceil(n/b) updates (once per pass, the paper's rule for a non-constant Hessian), starting at k = 0:
        two independent Hessian batches S1, S2 of b_H = floor(sqrt(n)) rows, P <- (1/b_H) sum_{i in S1} hess f_i(W)
        + rho I, lambda_P <- lambda_max((H_S2(W) + lam I) P^{-1}), eta <- max{1/(2(lam n + lambda_P)), 1/(3 lambda_P)};
    g = x + (1/|B|) sum_{i in B} (grad f_i(W) - psi_i);  x += (1/n) sum (...);  psi_i <- grad f_i(W), i in B;
    W <- W - eta P^{-1} (g + lam W).
Batches: a fresh permutation per pass cut into blocks of b (utils.minibatch_indices of the public code), so the
preconditioner is refreshed exactly once per pass.

ADAPTATION TO K CLASSES. The paper treats binary GLMs f_i(w) = phi_i(a_i^T w), w in R^p; its definition of the
preconditioner, eq. (1), is written for general f_i. Here f_i is the softmax loss of W in R^{K x d} (p = K d) and
    hess f_i(W) = (diag(p_i) - p_i p_i^T) (x) x_i x_i^T        (a K d x K d matrix, classes coupled),
so eq. (1) is applied as it stands: P is the full subsampled Hessian of the K d variables plus rho I, NOT a
per-class block-diagonal surrogate (which would drop the coupling -p_ik p_il between the classes, and is only an
upper bound of the Hessian up to a factor 2). For K = 2 the Hessian lives on the antisymmetric subspace
w = w_1 - w_0, where the update is exactly the paper's binary update with nu = lam/2 and rho/2 in the binary
parametrization (the factor 2 of the change of variables); lambda_P is the same number in both. The step rule is
applied with nu = lam, the coefficient of the benchmark objective (with lam/2 the step would be at most 17 % larger
on the main track, lam n = 1, and the same when lambda_P <= 1).
The harness gives no access to rows of the data, so the paper's two factorizations (Cholesky of X^T X + rho I if
b_H >= p, Woodbury with X X^T otherwise; page 8) are replaced by one that gives the SAME operator P^{-1}:
the blocks (k, l) of the subsampled Hessian are weighted Gram matrices sum_i a_i[k,l] x_i x_i^T (primitive
weighted_gram; K (K - 1)/2 of them, the diagonal blocks follow from the zero row sums of diag(p) - p p^T), written,
when b_H < d, in an orthonormal basis V of the row space of X_S1 (rank at most b_H):
    P^{-1} G = [(H_red + rho I)^{-1} (G V)] V^T + (G - G V V^T)/rho.
lambda_P: the paper powers with matrix-free Hessian products on S2 (scipy eigs); here the Hessian of S2 is built
the same way and eigs runs on dense blocks, so that no Hessian-vector product is charged as a gradient: the cost
appears in the matrix passes (K (K - 1)/2 + 1 Gram matrices of b_H rows per batch) and in the seconds.
Charged per pass: 2 b_H gradients (probabilities of the two Hessian batches) and the matrix passes above.

Tuned (two): step_scale multiplies the automatic step (1 = the published rule; the paper recommends a multiplier
alpha in [1/3, 1/2] of 1/lambda_P, i.e. scales 1 to 1.5), and the damping rho (published 1e-3; the paper requires
rho >= nu, enforced as max(rho, lam)). Fixed at the published values: b_H, the update period, the table at zero.
Not the paper's: the gradient batch size is the one of the benchmark cell (prob.b = 128; the paper suggests 256).
"""
import math
import os
import sys

import numpy as np
import scipy.linalg as sla
from scipy.sparse.linalg import LinearOperator, eigs

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

FIXED = {"order": "rr",            # reshuffled batches, as in the public code
         "hessian_batch": "floor(sqrt(n))", "update_every_passes": 1, "table_init": "zero",
         "eig_tol": 1e-4,          # relative tolerance of the largest eigenvalue (the public code: machine precision)
         "rank_tol": 1e-10}        # eigenvalues of X_S^T X_S below rank_tol * largest are outside the row space

SPEC = {
    "name": "sketchysaga_ssn",
    "hypers": {"step_scale": {"center": 1.0, "kind": "log", "ratio": 2.0},
               "rho": {"center": 1e-3, "kind": "log", "ratio": 16.0}},
    "fixed": FIXED,
    "default": lambda prob: {"step_scale": 1.0, "rho": 1e-3},
    "source": "Frangella, Rathore, Zhao, Udell, PROMISE, arXiv:2309.02014v3: SSN preconditioner eq. (1)-(2) p. 8, "
              "Algorithms 1-2 p. 9, defaults rho = 1e-3 and b_H = floor(sqrt(n)) p. 11, SketchySAGA Algorithm 4 "
              "p. 17, step rule max{1/(2(nu n + lambda_P)), 1/(3 lambda_P)} pp. 17-18 (rendered pages read); public "
              "code github.com/udellgroup/PROMISE read for the reshuffled batches, the 1/b_H scaling and eigs",
    "needs_dense": True,
}


# ------------------------------------------------------------------ largest eigenvalue, shared with sketchysaga_nys
def top_eigenvalue(matvec, shape, rng, tol, ncv=None):
    """Largest eigenvalue of the operator x -> matvec(x) on R^size (real and positive spectrum: it is similar to
    P^{-1/2} H P^{-1/2}), by ARPACK as in the public code (scipy eigs, k = 1, 'LM'). The start vector is drawn from
    the run's generator so that a run is reproducible. Returns (value, number of products)."""
    count = [0]
    size = int(np.prod(shape))

    def mv(x):
        count[0] += 1
        return matvec(np.asarray(x, dtype=float).reshape(shape)).ravel()

    op = LinearOperator((size, size), matvec=mv, dtype=float)
    v0 = rng.standard_normal(size)
    if size <= 3:                                     # ARPACK needs k < size - 1: plain power iteration
        v = v0 / np.linalg.norm(v0)
        val = 1.0
        for _ in range(100):
            u = mv(v)
            val = float(np.linalg.norm(u))
            v = u / val
        return val, count[0]
    val = eigs(op, k=1, which="LM", return_eigenvectors=False, v0=v0, tol=tol, ncv=ncv)
    return float(np.real(val[0])), count[0]


def auto_step(lam, n, lam_p):
    """The step of the paper's implementation (pages 17-18): max{1/(2(nu n + lambda_P)), 1/(3 lambda_P)}."""
    return max(0.5 / (lam * n + lam_p), 1.0 / (3.0 * lam_p))


# ------------------------------------------------------------------ the SSN preconditioner
class SubsampledNewton:
    """P = H_S(W) + rho I on R^{K x d}, H_S the mean Hessian of the data term over the rows S (eq. (1))."""

    def __init__(self, prob, rho, rng):
        self.prob, self.rho, self.rng = prob, float(rho), rng
        self.V, self.chol, self.floats = None, None, 0

    def hessian(self, W, S):
        """(V, H): the subsampled Hessian is G -> [H (G V)] V^T, H of shape (K r, K r) in the row-major layout of
        a K x r matrix; V = None means the identity (r = d). Charges len(S) gradients (the probabilities) and
        (K (K - 1)/2 [+ 1]) len(S)/n matrix passes."""
        prob, K, d, m = self.prob, self.prob.K, self.prob.d, len(S)
        Pm = prob.probabilities(prob.residuals(W, S), S)
        V = None
        if m < d:                                     # row space of X_S: rank at most m < d
            ev, Q = np.linalg.eigh(prob.weighted_gram(S))
            V = np.ascontiguousarray(Q[:, ev > FIXED["rank_tol"] * ev[-1]])
        r = d if V is None else V.shape[1]
        H = np.zeros((K, r, K, r))
        for k in range(K):
            for j in range(k + 1, K):
                # block (k, j) of the mean of (diag(p) - p p^T) (x) x x^T: weights -p_k p_j / m
                B = prob.weighted_gram(S, -Pm[:, k] * Pm[:, j] / m)
                if V is not None:
                    B = V.T @ B @ V
                H[k, :, j, :] = B
                H[j, :, k, :] = B                    # B is symmetric
                H[k, :, k, :] -= B                    # rows of diag(p) - p p^T sum to zero:
                H[j, :, j, :] -= B                    # block (k, k) = - sum over j != k of block (k, j)
        return V, H.reshape(K * r, K * r)

    @staticmethod
    def apply_hessian(V, H, G):
        if V is None:
            return (H @ G.ravel()).reshape(G.shape)
        Gr = G @ V
        return (H @ Gr.ravel()).reshape(Gr.shape) @ V.T

    def update(self, W, S):
        self.V, H = self.hessian(W, S)
        H[np.diag_indices_from(H)] += self.rho
        self.chol = sla.cho_factor(H, lower=True, overwrite_a=True, check_finite=True)
        self.floats = H.size + (0 if self.V is None else self.V.size)

    def direction(self, G):
        """P^{-1} G."""
        if self.V is None:
            return sla.cho_solve(self.chol, G.ravel(), check_finite=False).reshape(G.shape)
        Gr = G @ self.V
        Z = sla.cho_solve(self.chol, Gr.ravel(), check_finite=False).reshape(Gr.shape)
        return (Z - Gr / self.rho) @ self.V.T + G / self.rho

    def smoothness(self, W, S):
        """lambda_P = lambda_max((H_S(W) + lam I) P^{-1}) on a second, independent batch (Algorithm 1, phase 2)."""
        V2, H2 = self.hessian(W, S)
        lam = self.prob.lam

        def mv(G):
            D = self.direction(G)
            return self.apply_hessian(V2, H2, D) + lam * D

        val, _ = top_eigenvalue(mv, (self.prob.K, self.prob.d), self.rng, FIXED["eig_tol"])
        self.floats += H2.size + (0 if V2 is None else V2.size)
        return val

    def update_cost(self, m):
        return 2 * m                                  # gradients charged by one update + smoothness


# ------------------------------------------------------------------ the loop of Algorithm 4
def sketchy_saga(prob, cfg, seed, rec, make_precond, order="rr"):
    """SketchySAGA (Algorithm 4) on the primitives of the harness. make_precond(prob, rho, rng) returns an object
    with update(W, S), smoothness(W, S), direction(G), update_cost(m) (gradients charged per refresh) and
    floats. Returns (W, log) with log = [(passes, lambda_P, eta), ...] at the refreshes."""
    n, K, d, lam, b = prob.n, prob.K, prob.d, prob.lam, prob.b
    rho = max(float(cfg["rho"]), lam)                 # the paper requires rho >= nu (page 8)
    scale = float(cfg.get("step_scale", 1.0))
    bh = int(math.sqrt(n))                            # b_H = floor(sqrt(n)) (page 11)
    period = int(math.ceil(n / b))                    # u = ceil(n / b_g): once per pass (page 17)
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])   # Hessian batches, sketches, eigs
    pre = make_precond(prob, rho, rng)
    W = np.zeros((K, d))
    R = np.zeros((n, K))                              # table of residuals, psi_0 = 0 (Algorithm 4)
    mean = np.zeros((K, d))                           # table average
    stream = core.batches(prob, seed, b, order)
    eta, t, log = 0.0, 0, []
    while not rec.stop:
        if t % period == 0:
            if not rec.room(pre.update_cost(bh) + b):
                break
            if t and (t // period) % core.REMEAN_PASSES == 0:
                mean = prob.full_backproject(R) / n   # same drift control as core.saga_run (not charged)
            S1 = rng.choice(n, bh, replace=False)
            S2 = rng.choice(n, bh, replace=False)
            pre.update(W, S1)
            lam_p = pre.smoothness(W, S2)
            eta = scale * auto_step(lam, n, lam_p)
            log.append((rec.passes(), lam_p, eta))
            rec.note_memory(n * K + K * d + pre.floats)
        if not rec.room(b):
            break
        idx = next(stream)
        cur = prob.residuals(W, idx)
        delta = np.ascontiguousarray(prob.backproject(cur - R[idx], idx))   # sparse data: transposed layout
        g = mean + delta / len(idx) + lam * W         # the regularization is kept out of the table (page 18)
        mean += delta / n
        R[idx] = cur
        W -= eta * pre.direction(g)
        t += 1
        rec.after_update(W)
    return W, log


def run(prob, cfg, seed, rec):
    return sketchy_saga(prob, cfg, seed, rec, SubsampledNewton, order=FIXED["order"])[0]
