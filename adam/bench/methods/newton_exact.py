"""Newton's method with the exact Hessian and a backtracking line search (the textbook damped Newton method), a
full-batch reference added under Amendment 4, A4.6 of the protocol (second round, agent diag_winners, 23 Dec 2026).

Iteration k (W_0 = 0):
  1. g_k = grad F(W_k): one pass at W_0 (newton_cg.full_value_grad); afterwards the residuals of the accepted trial
     point give the gradient at no extra charge (as in newton_cg.py).
  2. H_k = the exact Hessian of F at W_k: the data part (1/n) sum_i (diag(p_i) - p_i p_i^T) (x) x_i x_i^T, a
     (K d) x (K d) matrix, assembled from the K (K - 1)/2 weighted Gram matrices of its off-diagonal blocks
     (primitive prob.weighted_gram on all n rows: one matrix pass each, charged by the primitive; block (k, l) has
     the weights -p_ik p_il / n), the diagonal blocks following from the zero row sums of diag(p) - p p^T (the
     assembly of sketchysaga_ssn.SubsampledNewton.hessian, here on all the rows); plus lam I. The probabilities are
     those of the residuals already computed at W_k (prob.probabilities: no charge). For K = 2 this is ONE matrix
     pass per Hessian; for K classes it is K (K - 1)/2 (the charge of the protocol, Section 4: "building a
     covariance or a Hessian block on s samples is s/n matrix passes", and the charge that sketchysaga_ssn pays for
     its subsampled Hessian).
  3. Newton direction p_k = -H_k^{-1} g_k by a Cholesky factorization (scipy.linalg.cho_factor); its seconds count.
  4. Backtracking line search from the unit step: t = 1, 1/2, 1/4, ... until F(W_k + t p_k) <= F(W_k) +
     c1 t <g_k, p_k>, c1 = 1e-4, at most 40 trials; each trial value is one full pass (newton_cg.full_value_residuals,
     the helper that plays the role of the counted primitive missing from the core, charged n like
     prob.full_residuals). This is exactly the charge of the line search of newton_cg.py and of the function values
     of lbfgs.py.
  5. W_{k+1} = W_k + t p_k, then rec.after_update (the iterate changes only here).

Charges per Newton iteration: 1 pass per trial of the line search (1 when the unit step is accepted), K (K - 1)/2
matrix passes, no Hessian-vector product. Budget: the 100 passes of the protocol (matrix passes are not in the budget,
as for every method); A5.3: the figure of this method is its passes PLUS its matrix passes.

Source: Boyd and Vandenberghe, Convex Optimization (Cambridge University Press, 2004; the authors' PDF
web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf), read on the rendered pages: Algorithm 9.5 "Newton's method", book
page 487 (PDF page 501): Newton step dx_nt = -grad^2 f(x)^{-1} grad f(x), "Choose step size t by backtracking line
search", x := x + t dx_nt (the damped Newton method); Algorithm 9.2 "Backtracking line search", book page 464 (PDF
page 478): t := 1; while f(x + t dx) > f(x) + alpha t grad f(x)^T dx, t := beta t; alpha in (0, 0.5), beta in (0, 1).
The constants alpha = c1 = 1e-4 and beta = 1/2 are those of newton_cg.py (both inside the ranges of the book). The
stopping test of the book (Newton decrement lambda^2/2 <= eps) is replaced by the harness's stop at the target, as for
every method.

No tuned hyperparameter: the tuned track is the method as it is (deterministic: the seed is not used, the ten
reporting seeds give identical runs). Default: None (it would repeat the tuned track exactly). Dense data only
(weighted_gram)."""
import os
import sys

import numpy as np
import scipy.linalg as sla

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import newton_cg  # noqa: E402  (full_value_residuals, full_value_grad: the charged function values)

C1, SHRINK, MAX_TRIALS = newton_cg.C1, newton_cg.SHRINK, newton_cg.MAX_TRIALS

SPEC = {
    "name": "newton_exact",
    "hypers": {},
    "fixed": {"hessian": "exact, all n rows, K(K-1)/2 weighted Gram matrices (matrix passes)", "solve": "cholesky",
              "armijo_c1": C1, "backtracking": SHRINK, "max_trials": MAX_TRIALS, "unit_initial_step": True},
    "default": None,
    "source": "Boyd and Vandenberghe, Convex Optimization, CUP 2004 (authors' PDF): Algorithm 9.5 (Newton's method), "
              "book page 487, and Algorithm 9.2 (backtracking line search, alpha in (0, 0.5), beta in (0, 1)), book "
              "page 464 (rendered pages read). Line-search constants (1e-4, 1/2) and charges as newton_cg.py; the "
              "exact Hessian is built from K(K-1)/2 weighted Gram matrices (matrix passes)",
    "needs_dense": True,
    "role": "published",
}


def exact_hessian(prob, R):
    """(K d) x (K d) Hessian of F at the point whose residuals are R (n x K), row-major layout of a K x d matrix.
    Charges K (K - 1)/2 matrix passes (weighted_gram on all rows)."""
    K, d, n = prob.K, prob.d, prob.n
    P = prob.probabilities(R)
    H = np.zeros((K, d, K, d))
    for k in range(K):
        for j in range(k + 1, K):
            B = prob.weighted_gram(None, -P[:, k] * P[:, j] / n)
            H[k, :, j, :] = B
            H[j, :, k, :] = B
            H[k, :, k, :] -= B
            H[j, :, j, :] -= B
    H = H.reshape(K * d, K * d)
    H[np.diag_indices_from(H)] += prob.lam
    return H


def newton_exact_loop(prob, rec, trace=None):
    n, K, d, lam = prob.n, prob.K, prob.d, prob.lam
    W = np.zeros((K, d))
    F, G, R = newton_cg.full_value_grad(prob, W)
    rec.note_memory(n * K + (K * d) ** 2 + 5 * K * d)     # residuals, Hessian (factor in place), g, p, trial point
    while not rec.stop:
        H = exact_hessian(prob, R)
        c = sla.cho_factor(H, lower=True, overwrite_a=True, check_finite=True)
        p = -sla.cho_solve(c, G.ravel(), check_finite=False).reshape(K, d)
        slope = float(np.vdot(G, p))
        if not slope < 0.0:
            break
        alpha, accepted, trials = 1.0, False, 0
        for _ in range(MAX_TRIALS):
            if not rec.room(n):
                return W
            Wt = W + alpha * p
            Ft, Rt = newton_cg.full_value_residuals(prob, Wt)
            trials += 1
            if Ft <= F + C1 * alpha * slope:
                accepted = True
                break
            alpha *= SHRINK
        if not accepted:                                  # no decrease representable in floating point: stop
            break
        if trace is not None:
            trace.append({"alpha": alpha, "trials": trials, "decrement2": -slope, "F": Ft,
                          "grad_norm": float(np.linalg.norm(G))})
        W, R, F = Wt, Rt, Ft
        G = prob.full_backproject(R) / n + lam * W
        rec.after_update(W)
    return W


def run(prob, cfg, seed, rec):
    return newton_exact_loop(prob, rec)
