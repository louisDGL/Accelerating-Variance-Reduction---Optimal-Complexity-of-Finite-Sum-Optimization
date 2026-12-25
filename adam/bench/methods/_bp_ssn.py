"""Engine of the lineage base_published: sub-sampled Newton methods with full gradients, an exactly solved Newton
system on a sub-sampled Hessian, and an Armijo backtracking line search (no SPEC: not a method file).

Two published methods share this loop (method files bp_ssn_uniform.py and bp_ssn_bns.py):

  * law "uniform": Roosta-Khorasani and Mahoney, "Sub-Sampled Newton Methods I: Globally Convergent Algorithms",
    arXiv:1601.04737v3 (read on the rendered pages): eq. (8), page 8: H(x) = (1/|S|) sum_{j in S} grad^2 f_j(x), S
    drawn uniformly "with or without replacement"; Section 2.1.1, page 10: the exact update (11a) to (11c),
    x+ = x + alpha p, p = -H^{-1} grad F(x), alpha the largest alpha <= alpha_hat with
    F(x + alpha p) <= F(x) + alpha beta p^T grad F(x), beta in (0, 1), alpha_hat >= 1, "approximately solved using
    ... Armijo backtracking line search"; Algorithm 1, page 10 (a fresh sample S at every iteration); Theorem 2, page 11
    (alpha_hat = 1, 0 < beta < 1/2: the unit step is eventually accepted).
  * law "bns": Xu, Yang, Roosta-Khorasani, Re, Mahoney, "Sub-sampled Newton Methods with Non-uniform Sampling",
    arXiv:1607.00559v2 (read on the rendered pages): Algorithm 1, page 7 (q_i = min{s p_i, 1}; block i kept with
    probability q_i and weighted 1/q_i, i.e. independent (Poisson) sampling; H~ = sum_{i in I} A_i^T A_i/q_i + Q);
    block norm squares, eq. (9), page 8: p_i = ||A_i||_F^2/||A||_F^2; for ridge logistic regression A_i =
    sqrt(psi'') x_i^T and Q = lambda I (page 15). Footnote 3, page 8: the analysis is local, and "to ensure global
    convergence, one can incorporate an existing globally convergent method, e.g. [RKM16b] (= arXiv:1601.04737)":
    this is what the engine does (the line search of RKM16 Algorithm 1 around the Hessian of Xu et al.).
    Experiments, page 16: w_0 = 0; sub-problems solved by CG to a relative residual 1e-6 (here: Cholesky, exact);
    footnote 11, page 17: the sample size chosen "from {10d, 20d, ..., 100d, 200d, ..., 1000d}".

Softmax (multinomial) form used here. The data part of the Hessian of F at W is (1/n) sum_i H_i, H_i = (diag(p_i) -
p_i p_i^T) (x) x_i x_i^T (a (K d) x (K d) block, classes coupled), plus lam I (the regularizer, exact, never
sub-sampled). H_i = A_i^T A_i with ||A_i||_F^2 = trace(H_i) = (1 - ||p_i||^2) ||x_i||^2 (for K = 2 this is
2 p_i0 p_i1 ||x_i||^2, proportional to psi''(x_i^T w) ||x_i||^2 of the binary form of the paper): this is the
block-norm-squares weight. The probabilities p_i of every row at the current iterate are those of the full residuals
already computed for the full gradient (prob.probabilities: free); ||x_i||^2 comes from prob.feature_stats() (free,
its time counted), called once per run.

Sample size. The paper's d is the number of parameters; here the Hessian acts on the gauge subspace of dimension
(K - 1) d (the iterates stay in it from W_0 = 0), so the sample size is s = c (K - 1) d (= c d for K = 2), c the
tuned hyperparameter. uniform: exactly min(s, n) distinct rows drawn without replacement, weights 1/s (s >= n:
all rows, the exact Hessian: exact Newton). bns: Poisson sampling with q_i = min(s p_i, 1), weights 1/(n q_i) in the
mean form (s large: every q_i = 1, the exact Hessian).

Charges (the accounting of the roster: newton_cg.py, newton_exact.py, sketchysaga_ssn.py):
  * one pass for the gradient at W_0 (newton_cg.full_value_grad);
  * one pass per trial value of the line search (newton_cg.full_value_residuals, the helper of the roster that plays
    the role of the missing counted primitive, charged n like prob.full_residuals); the residuals of the accepted
    trial give the next full gradient and the next sampling law at no extra charge;
  * the sub-sampled Hessian: K (K - 1)/2 weighted Gram matrices on the |I| sampled rows (prob.weighted_gram, |I|/n
    matrix passes each, charged by the primitive); the diagonal blocks follow from the zero row sums of
    diag(p) - p p^T (the assembly of sketchysaga_ssn.SubsampledNewton.hessian and of newton_exact.exact_hessian);
  * the Cholesky factorization: seconds only (protocol, Section 4).

Line search: alpha = 1, 1/2, 1/4, ... (alpha_hat = 1), beta = c1 = 1e-4, at most 40 trials: the constants of
newton_cg.py (RKM16 gives only beta in (0, 1), and beta < 1/2 for Theorem 2). A line search that finds no decrease
representable in floating point ends the run (as newton_cg.py).

Resource rule (fixed before any run, independent of results): a dense (K d) x (K d) Hessian is not attempted when
K d > KD_MAX = 4096 (MNIST: K d = 7840, 45 Gram matrices of 784 x 784 per Hessian and a Cholesky factorization of
7840 x 7840: about 4.8 minutes per exact Hessian on a workstation, the registered run of newton_exact ran out of
memory and time). On such a dataset the run makes no update and fails (the method "cannot run" there). Sparse
datasets: refused (needs_dense)."""
import os
import sys

import numpy as np
import scipy.linalg as sla

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import newton_cg  # noqa: E402  (full_value_residuals, full_value_grad: the charged function values of the roster)

C1, SHRINK, MAX_TRIALS = newton_cg.C1, newton_cg.SHRINK, newton_cg.MAX_TRIALS
KD_MAX = 4096
LAST = {}          # diagnostics of the last run of the process (iterations, sampled rows, steps)


def sampled_hessian(prob, P, idx, w):
    """lam I + sum_{i in idx} w_i (diag(p_i) - p_i p_i^T) (x) x_i x_i^T as a (K d) x (K d) array (row-major K x d).
    idx sorted distinct row indices, w their weights (mean form: 1/n for the exact Hessian). Charges
    K (K - 1)/2 len(idx)/n matrix passes through prob.weighted_gram."""
    K, d = prob.K, prob.d
    Pi = P[idx]
    H = np.zeros((K, d, K, d))
    for k in range(K):
        for j in range(k + 1, K):
            B = prob.weighted_gram(idx, -w * Pi[:, k] * Pi[:, j])
            H[k, :, j, :] = B
            H[j, :, k, :] = B
            H[k, :, k, :] -= B
            H[j, :, j, :] -= B
    H = H.reshape(K * d, K * d)
    H[np.diag_indices_from(H)] += prob.lam
    return H


def draw_rows(prob, P, law, s, rng, rows_sq):
    """(sorted distinct indices, weights in the mean form) of one sub-sampled Hessian."""
    n = prob.n
    if law == "uniform":
        if s >= n:
            return np.arange(n), np.full(n, 1.0 / n)
        idx = np.sort(rng.choice(n, s, replace=False, shuffle=False))
        return idx, np.full(len(idx), 1.0 / s)
    if law == "bns":
        a = np.clip(1.0 - np.einsum("ik,ik->i", P, P), 0.0, None) * rows_sq      # ||A_i||_F^2
        tot = a.sum()
        if not tot > 0.0:
            return np.arange(n), np.full(n, 1.0 / n)
        q = np.minimum(s * a / tot, 1.0)
        keep = rng.random(n) < q
        idx = np.flatnonzero(keep)
        return idx, 1.0 / (n * q[idx])
    raise ValueError(law)


def ssn_loop(prob, rec, seed, law, c, trace=None):
    n, K, d, lam = prob.n, prob.K, prob.d, prob.lam
    LAST.clear()
    LAST.update({"law": law, "c": c, "iterations": 0, "rows": [], "alphas": [], "declined": False})
    if K * d > KD_MAX:
        LAST["declined"] = True
        rec.note_memory(0)
        return np.zeros((K, d))
    s = max(1, int(np.ceil(c * (K - 1) * d)))
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
    rows_sq = prob.feature_stats()[0] if law == "bns" else None
    W = np.zeros((K, d))
    F, G, R = newton_cg.full_value_grad(prob, W)
    rec.note_memory(n * K + (K * d) ** 2 + 5 * K * d + (n if law == "bns" else 0))
    while not rec.stop:
        P = prob.probabilities(R)
        idx, w = draw_rows(prob, P, law, s, rng, rows_sq)
        H = sampled_hessian(prob, P, idx, w)
        cf = sla.cho_factor(H, lower=True, overwrite_a=True, check_finite=True)
        p = -sla.cho_solve(cf, G.ravel(), check_finite=False).reshape(K, d)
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
        if not accepted:                      # no decrease representable in floating point: stop
            break
        LAST["iterations"] += 1
        LAST["rows"].append(int(len(idx)))
        LAST["alphas"].append(alpha)
        if trace is not None:
            trace.append({"rows": int(len(idx)), "alpha": alpha, "trials": trials, "F": Ft,
                          "grad_norm": float(np.linalg.norm(G)), "matrix": prob.matrix, "passes": prob.grads / n})
        W, R, F = Wt, Rt, Ft
        G = prob.full_backproject(R) / n + lam * W
        rec.after_update(W)
    return W
