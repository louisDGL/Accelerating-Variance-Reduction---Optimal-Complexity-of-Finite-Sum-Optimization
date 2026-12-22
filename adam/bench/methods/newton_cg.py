"""Full-batch inexact Newton method with conjugate gradients (line-search Newton-CG), a full-batch reference of the
benchmark (protocol, Section 6, item 10).

Iteration k (W_0 = 0):
  1. g_k = grad F(W_k) (full gradient, one pass; shared with the last trial value of the previous line search).
  2. Conjugate gradients on H_k p = -g_k from p = 0, H_k the Hessian of F at W_k applied through Hessian-vector
     products (each product on the full data is n component gradients = one pass, charged by
     prob.hess_vec_residuals), stopped when ||H_k p + g_k|| <= eta_k ||g_k|| with the forcing sequence
     eta_k = min(0.5, sqrt(||g_k||)) (Euclidean norms). H_k >= lam I here, so the negative-curvature exit of the
     textbook algorithm never triggers (kept as a guard).
  3. Armijo backtracking from the unit step: alpha = 1, 1/2, 1/4, ... until F(W_k + alpha p) <= F(W_k) +
     c1 alpha <g_k, p>, c1 = 1e-4. Each trial value is one full pass (full_value_residuals below, charged like
     prob.full_residuals); the residuals of the accepted trial give the next gradient at no extra charge.
  4. W_{k+1} = W_k + alpha p, then rec.after_update (the iterate changes only here).

The forcing sequence min(0.5, sqrt(||g||)) is the one specified by the orchestrator and is the textbook choice
(Nocedal and Wright, Numerical Optimization, Algorithm 7.1: book, not opened here, unverified); the same rule is in
scipy's own Newton-CG (scipy 1.9.3, scipy/optimize/_optimize.py, _minimize_newtoncg: eta = min(0.5, sqrt(|g|_1)),
read in the installed source; scipy uses the l1 norm and a Wolfe line search instead). The inexact Newton-CG with
the full gradient and an Armijo backtracking line search is also the "Newton" / "Newton-CG" family of Bollapragada,
Byrd, Nocedal, "Exact and inexact subsampled Newton methods for optimization", arXiv:1609.08502 (IMA J. Numer.
Anal. 2018), Section 5, page 22 of the arXiv PDF (read on the rendered page); that paper does not give the Armijo
constants, so c1 = 1e-4 and the halving factor are the usual constants (Nocedal-Wright, unverified here).

Function values. The core has no counted primitive that returns the loss: from the residuals alone,
-log p_{i, y_i} = -log1p(R_{i, y_i}) loses every probability below about 1e-16 (R stores p - 1), i.e. any sample whose
loss exceeds 36.7 nats, which a line search can meet. `full_value_residuals` below is therefore a helper that plays
the role of the missing primitive: one product X W^T gives both the exact loss (logsumexp - z_y, the arithmetic of
the harness objective) and the residuals (the arithmetic of prob.full_residuals, bit for bit), and it charges n
component gradients, exactly as prob.full_residuals does. It is the only place where this family reads prob._X and
prob._y (reported to the orchestrator as a gap of the core).

No tuned hyperparameter: the tuned track and the default track are the method as it is (deterministic: the seed is
not used)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

C1, SHRINK, MAX_TRIALS = 1e-4, 0.5, 40           # Armijo constant, backtracking factor, trials per line search


def full_value_residuals(prob, W):
    """(F(W), residuals of all the rows) for one pass: the missing counted primitive (see the module docstring).
    Charges n component gradients, like prob.full_residuals; the residuals are those of prob.full_residuals."""
    X, y = prob._X, prob._y
    prob.grads += prob.n
    Z = X @ W.T
    m = Z.max(axis=1)
    lse = np.log(np.exp(Z - m[:, None]).sum(axis=1)) + m
    F = float((lse - Z[np.arange(prob.n), y]).mean() + 0.5 * prob.lam * np.vdot(W, W))
    return F, core.residual_rows(Z, y)


def full_value_grad(prob, W):
    """(F, gradient, residuals) at W: one pass."""
    F, R = full_value_residuals(prob, W)
    return F, prob.full_backproject(R) / prob.n + prob.lam * W, R


class OutOfBudget(Exception):
    pass


def newton_loop(prob, rec, seed, frac=None, zeta=None, maxcg=None, trace=None):
    """Line-search Newton-CG. frac None: full Hessian products and the forcing sequence min(0.5, sqrt(||g||)), no cap
    on the CG iterations (besides the budget). frac in (0, 1]: products on a fresh uniform subsample of
    s = round(frac n) rows per Newton iteration (charged s per product), CG stopped at ||H_S p + g|| <= zeta ||g||
    or after maxcg iterations (Bollapragada, Byrd, Nocedal 2018). trace: optional list that receives, per
    accepted Newton step, (CG iterations, accepted step alpha, ||g|| before the step, forcing tolerance / ||g||)."""
    n, K, d, lam = prob.n, prob.K, prob.d, prob.lam
    W = np.zeros((K, d))
    F, G, R = full_value_grad(prob, W)
    rec.note_memory(n * K + 6 * K * d)            # residuals kept for the products; g, p, r, q, Hq, trial point
    sub = frac is not None and frac < 1.0
    s = max(1, int(round(frac * n))) if sub else n
    stream = core.batches(prob, seed, s, "iid") if sub else None   # Hessian subsamples (uniform, no replacement)
    try:
        while not rec.stop:
            gn = float(np.linalg.norm(G))
            if gn == 0.0:
                break
            if frac is None:
                tol, cap = min(0.5, np.sqrt(gn)) * gn, None
            else:
                tol, cap = zeta * gn, maxcg
            if sub:
                idx = np.sort(next(stream))       # sorted rows: same subsample, contiguous slicing
                Rs = R[idx]

                def hv(V):
                    return prob.backproject(prob.hess_vec_residuals(W, V, idx, R=Rs), idx) / s + lam * V
            else:
                def hv(V):
                    return prob.full_backproject(prob.hess_vec_residuals(W, V, None, R=R)) / n + lam * V
            # conjugate gradients on H p = -g from p = 0 (residual r = -g - H p)
            p = np.zeros_like(W)
            r = -G
            q = r.copy()
            rr = gn * gn
            j = 0
            while np.sqrt(rr) > tol and (cap is None or j < cap):
                if not rec.room(s):
                    raise OutOfBudget
                Hq = hv(q)
                curv = float(np.vdot(q, Hq))
                if curv <= 0.0:                   # negative curvature (impossible here: H >= lam I); guard only
                    if j == 0:
                        p = -G
                    break
                a = rr / curv
                p = p + a * q
                r = r - a * Hq
                rr_new = float(np.vdot(r, r))
                q = r + (rr_new / rr) * q
                rr = rr_new
                j += 1
            # Armijo backtracking from the unit step; each trial value is one pass
            slope = float(np.vdot(G, p))
            alpha, accepted = 1.0, False
            for _ in range(MAX_TRIALS):
                if not rec.room(n):
                    raise OutOfBudget
                Wt = W + alpha * p
                Ft, Rt = full_value_residuals(prob, Wt)
                if Ft <= F + C1 * alpha * slope:
                    accepted = True
                    break
                alpha *= SHRINK
            if not accepted:                      # no decrease representable in floating point: stop
                break
            if trace is not None:
                trace.append((j, alpha, gn, tol / gn))
            W, R, F = Wt, Rt, Ft
            G = prob.full_backproject(R) / n + lam * W
            rec.after_update(W)
    except OutOfBudget:
        pass
    return W


SPEC = {
    "name": "newton_cg",
    "hypers": {},                                 # parameter-free: tuned track = the method as it is
    "fixed": {"forcing": "min(0.5, sqrt(||g||))", "armijo_c1": C1, "backtracking": SHRINK, "max_trials": MAX_TRIALS,
              "hessian": "full (one pass per product)"},
    "default": lambda prob: {},
    "source": "Line-search Newton-CG with forcing sequence min(0.5, sqrt(||g||)) (Nocedal-Wright Algorithm 7.1, book, "
              "not opened: unverified; same rule read in scipy 1.9.3 _minimize_newtoncg); full-gradient inexact "
              "Newton-CG with Armijo backtracking as in Bollapragada, Byrd, Nocedal, arXiv:1609.08502, Section 5, "
              "page 22 (read)",
    "needs_dense": False,
}


def run(prob, cfg, seed, rec):
    return newton_loop(prob, rec, seed)
