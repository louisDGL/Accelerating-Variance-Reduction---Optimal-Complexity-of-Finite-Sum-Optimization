"""Engine of the lineage base_published: SVRN with Hessian Averaging (SVRN-HA) of Derezinski, "Stochastic
Variance-Reduced Newton: Accelerating Finite-Sum Minimization with Large Batches", arXiv:2206.02702v2 (no SPEC: not a
method file). Its global phase alone is SN-HA, the sub-sampled Newton method with Hessian averaging.

As read on the rendered pages of arXiv:2206.02702v2:
  * Algorithm 1, page 9 (SVRN-HA). Input x~_0, gradient batch size m, Hessian sample size k, local iterations t_max;
    eta_{-1} = 0, H~_{-1} = 0. For s = 0, 1, ...: H^_s = (1/k) sum_{i=1}^k grad^2 psi_i(x~_s), psi_i ~ D;
    H~_s = s/(s+1) H~_{s-1} + 1/(s+1) H^_s; g~_s = grad f(x~_s); if eta_{s-1} < 1: solve H~_s v~_s = -g~_s; else:
    x_0 = x~_s, for t = 0 .. t_max - 1: g^_t(x_t) and g^_t(x~_s) on the same m sampled components, g~_t = g^_t(x_t) -
    g^_t(x~_s) + g~_s, solve H~_s v_t = -g~_t, x_{t+1} = x_t + v_t; v~_s = x_{t_max} - x~_s. Then eta_s by the
    Armijo condition for x~_s and v~_s; x~_{s+1} = x~_s + eta_s v~_s.
  * Page 8: "If yes [the last line search returned a unit step], then we start running SVRN with local iterations
    t_max = floor(log2(n/d)) and gradient batch size m = floor(n/log2(n/d)), where n is the number of data points and
    d is the dimension."
  * Page 9: "For both SVRN-HA and SN-HA we use Hessian sample size k = 4d"; SN-HA = "the method we use in the global
    phase of Algorithm 1 (without the SVRN phase)".

Softmax form used here (ours): the dimension d of the paper is read as p = (K - 1) d (the gauge subspace; = d for
K = 2); D = uniform sampling of k distinct rows without replacement (the paper's psi_i ~ D, uniform in its
experiments); grad^2 psi_i includes the regularizer lam I (exact, so the average keeps lam I exactly); the Armijo
condition with c1 = 1e-4, halving from the unit step, at most 40 trials (the constants of newton_cg.py: the paper
does not print them). The m sampled components of an inner step are drawn without replacement.

Charges (the accounting of the roster). g~_s: the full residuals of the accepted trial point (one pass per trial
value, newton_cg.full_value_residuals, the roster's helper; one pass for x~_0), the gradient free from them (as
newton_cg.py). g^_t(x_t): m component gradients (prob.residuals). g^_t(x~_s): read from the stored full residuals at
x~_s (n K floats), free: the stored-residual form of the roster's lsvrg_sr / lkatyusha_sr (README Section 12; same
iterates as the published form, which charges m more per inner step: option store=False). H^_s: K (K - 1)/2 weighted
Gram matrices on the k sampled rows (k/n matrix passes each). Cholesky of H~_s once per outer iteration (seconds).

Resource rule (as _bp_ssn.py): K d > KD_MAX = 4096 is not attempted (MNIST). Dense data only."""
import os
import sys

import numpy as np
import scipy.linalg as sla

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import newton_cg  # noqa: E402
import _bp_ssn  # noqa: E402  (sampled_hessian: the softmax Hessian on a row subset, charged by weighted_gram)

C1, SHRINK, MAX_TRIALS = newton_cg.C1, newton_cg.SHRINK, newton_cg.MAX_TRIALS
KD_MAX = 4096
LAST = {}


def svrn_loop(prob, rec, seed, kmult, local=True, store=True):
    n, K, d, lam = prob.n, prob.K, prob.d, prob.lam
    LAST.clear()
    LAST.update({"outer": 0, "svrn_outer": 0, "etas": [], "declined": False})
    if K * d > KD_MAX:
        LAST["declined"] = True
        rec.note_memory(0)
        return np.zeros((K, d))
    p_dim = (K - 1) * d
    k = int(min(n, max(1, np.ceil(kmult * p_dim))))
    lg = np.log2(n / p_dim) if n > p_dim else 0.0
    t_max = int(np.floor(lg)) if lg >= 1 else 0
    m = int(min(n, np.floor(n / lg))) if lg >= 1 else n
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
    rec.note_memory(n * K + 2 * (K * d) ** 2 + 6 * K * d)
    W = np.zeros((K, d))
    F, G, R = newton_cg.full_value_grad(prob, W)
    Hbar = np.zeros((K * d, K * d))
    eta_prev = 0.0
    s = 0
    while not rec.stop:
        idx = np.sort(rng.choice(n, k, replace=False, shuffle=False))
        P = prob.probabilities(R)
        Hhat = _bp_ssn.sampled_hessian(prob, P, idx, np.full(k, 1.0 / k))
        Hbar *= s / (s + 1.0)
        Hbar += Hhat / (s + 1.0)
        del Hhat
        cf = sla.cho_factor(Hbar, lower=True, overwrite_a=False, check_finite=True)
        if eta_prev < 1.0 or not local or t_max == 0:
            v = -sla.cho_solve(cf, G.ravel(), check_finite=False).reshape(K, d)
        else:
            LAST["svrn_outer"] += 1
            X = W.copy()
            for _ in range(t_max):
                if not rec.room(m * (1 if store else 2)):
                    return W
                b = np.sort(rng.choice(n, m, replace=False, shuffle=False))
                Rb = prob.residuals(X, b)
                if store:
                    Rref = R[b]
                else:
                    Rref = prob.residuals(W, b)
                gt = prob.backproject(Rb - Rref, b) / m + lam * (X - W) + G
                X = X - sla.cho_solve(cf, gt.ravel(), check_finite=False).reshape(K, d)
            v = X - W
        slope = float(np.vdot(G, v))
        if not slope < 0.0:
            break
        a, ok = 1.0, False
        for _ in range(MAX_TRIALS):
            if not rec.room(n):
                return W
            Ft, Rt = newton_cg.full_value_residuals(prob, W + a * v)
            if Ft <= F + C1 * a * slope:
                ok = True
                break
            a *= SHRINK
        if not ok:
            break
        W, F, R = W + a * v, Ft, Rt
        G = prob.full_backproject(R) / n + lam * W
        eta_prev = a
        LAST["outer"] += 1
        LAST["etas"].append(a)
        s += 1
        rec.after_update(W)
    return W
