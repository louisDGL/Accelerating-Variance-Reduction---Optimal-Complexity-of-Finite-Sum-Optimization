"""SketchySAGA with the Nystrom subsampled-Newton (NySSN) preconditioner, PROMISE suite.

Source: Frangella, Rathore, Zhao, Udell, "PROMISE: Preconditioned Stochastic Optimization Methods by Incorporating
Scalable Curvature Estimates", arXiv:2309.02014v3. Read on the rendered pages of the arXiv PDF: Section 2.1.2,
eq. (3) (page 9) and eq. (4) with the Woodbury formula P^{-1} v = U (Lam + rho I)^{-1} U^T v + (v - U U^T v)/rho
(page 10); defaults rho = 1e-3, r = 10, b_H = floor(sqrt(n)) (page 11); Algorithm 4 and the step rule (pages 17-18).
The stable construction of the factored form U Lam U^T is not written in the paper; it is taken line by line from
preconditioners/nystrom.py of the authors' public code (github.com/udellgroup/PROMISE, read as text): orthonormal
Gaussian test matrix Omega, sketch Y = H Omega, shift v = sqrt(p) eps(||Y||_2), Cholesky of Omega^T (Y + v Omega),
SVD, eigenvalues max(s^2 - v, 0).

The loop, the step rule, the Hessian batches, the update period and the batches are those of sketchysaga_ssn.py
(same function). ADAPTATION TO K CLASSES: H is the subsampled Hessian of the K d variables of the softmax loss
(eq. (1) of the paper with f_i the softmax loss; see sketchysaga_ssn.py), never formed: the sketch H Omega is r
Hessian-matrix products on the Hessian batch S1 (primitive hess_vec_residuals), and lambda_P is computed as in the
paper, by ARPACK (scipy eigs) on matrix-free products with the Hessian of the second batch S2. The rank stays the
published r = 10 for the whole K d x K d Hessian (the paper gives no multiclass rule; a rank growing with K would
cost r b_H counted gradients per pass). Works on dense and on sparse data.

COST IN THE PROTOCOL OF THE BENCHMARK. The paper counts only the stochastic gradients. Here every Hessian product
on one sample is charged one gradient (protocol, Section 4): per pass, r b_H for the sketch plus (number of ARPACK
products) b_H for lambda_P. To keep that overhead small the eigenvalue is computed with a short Arnoldi basis and
a loose tolerance (FIXED["eig_ncv"], FIXED["eig_tol"]; the public code uses the scipy defaults, ncv = 20 and
machine precision, which costs 20 products or more): lambda_P only sets the step 1/(3 lambda_P).

Tuned (two): step_scale (multiplier of the automatic step; 1 = the published rule) and the damping rho (published
1e-3; max(rho, lam) is used, the paper requires rho >= nu). Not the paper's: the gradient batch size prob.b.
"""
import os
import sys

import numpy as np
import scipy.linalg as sla

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sketchysaga_ssn as base  # noqa: E402  (the loop of Algorithm 4, the step rule, the eigenvalue routine)

FIXED = {"order": "rr", "hessian_batch": "floor(sqrt(n))", "update_every_passes": 1, "table_init": "zero",
         "rank": 10,               # published default (page 11)
         "eig_ncv": 6, "eig_tol": 1e-2}

SPEC = {
    "name": "sketchysaga_nys",
    "hypers": {"step_scale": {"center": 1.0, "kind": "log", "ratio": 2.0},
               "rho": {"center": 1e-3, "kind": "log", "ratio": 16.0}},
    "fixed": FIXED,
    "default": lambda prob: {"step_scale": 1.0, "rho": 1e-3},
    "source": "Frangella, Rathore, Zhao, Udell, PROMISE, arXiv:2309.02014v3: NySSN preconditioner eq. (3)-(4) and "
              "Woodbury formula pp. 9-10, defaults rho = 1e-3, r = 10, b_H = floor(sqrt(n)) p. 11, SketchySAGA "
              "Algorithm 4 p. 17, step rule pp. 17-18 (rendered pages read); stable Nystrom construction from "
              "preconditioners/nystrom.py of the public code github.com/udellgroup/PROMISE (read)",
    "needs_dense": False,
}


class NystromSSN:
    """P = U Lam U^T + rho I, U Lam U^T the rank-r randomized Nystrom approximation of the subsampled Hessian
    H_S(W) of the data term (a K d x K d matrix reached only through products)."""

    def __init__(self, prob, rho, rng, rank=None, ncv=None, tol=None):
        self.prob, self.rho, self.rng = prob, float(rho), rng
        self.rank = FIXED["rank"] if rank is None else rank
        self.ncv = FIXED["eig_ncv"] if ncv is None else ncv
        self.tol = FIXED["eig_tol"] if tol is None else tol
        self.U, self.S, self.smod, self.floats, self.products = None, None, None, 0, 0

    def hess(self, W, G, S):
        """H_S(W) G for a K x d matrix G: charges len(S) gradients."""
        return self.prob.backproject(self.prob.hess_vec_residuals(W, G, S), S) / len(S)

    def update(self, W, S):
        K, d, r = self.prob.K, self.prob.d, min(self.rank, self.prob.K * self.prob.d)
        p = K * d
        Om = sla.qr(self.rng.standard_normal((p, r)), mode="economic")[0]
        Y = np.empty((p, r))
        for j in range(r):
            Y[:, j] = np.asarray(self.hess(W, Om[:, j].reshape(K, d), S)).ravel()
        v = np.sqrt(p) * np.spacing(np.linalg.norm(Y, 2))            # stabilizing shift, as in the public code
        Y += v * Om
        C = Om.T @ Y
        C = 0.5 * (C + C.T)
        try:
            L = np.linalg.cholesky(C)
        except np.linalg.LinAlgError:
            if not np.all(np.isfinite(C)):
                raise                                              # a divergence, reported as such by the harness
            v += abs(float(sla.eigh(C, eigvals_only=True).min()))
            L = np.linalg.cholesky(C + v * np.eye(r))
        B = sla.solve_triangular(L, Y.T, lower=True, check_finite=False)
        U, s, _ = sla.svd(B.T, full_matrices=False, check_finite=False)
        self.U = np.ascontiguousarray(U)
        self.S = np.maximum(s * s - v, 0.0)
        self.smod = 1.0 / (self.S + self.rho) - 1.0 / self.rho
        self.floats = U.size

    def direction(self, G):
        """P^{-1} G = G/rho + U [(Lam + rho I)^{-1} - I/rho] U^T G."""
        g = G.ravel()
        out = self.U @ (self.smod * (self.U.T @ g))
        out += g / self.rho
        return out.reshape(G.shape)

    def smoothness(self, W, S):
        lam = self.prob.lam

        def mv(G):
            D = self.direction(G)
            return np.asarray(self.hess(W, D, S)) + lam * D

        val, self.products = base.top_eigenvalue(mv, (self.prob.K, self.prob.d), self.rng, self.tol, ncv=self.ncv)
        return val

    def update_cost(self, m):
        # gradients charged per refresh: the sketch, and the ARPACK products of the last refresh (first: a guess)
        return (min(self.rank, self.prob.K * self.prob.d) + (self.products or 3 * self.ncv)) * m


def run(prob, cfg, seed, rec):
    return base.sketchy_saga(prob, cfg, seed, rec, NystromSSN, order=FIXED["order"])[0]
