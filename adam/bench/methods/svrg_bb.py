"""Minibatch SVRG with Barzilai-Borwein step sizes (SVRG-BB) of Tan, Ma, Dai and Qian.

Source: C. Tan, S. Ma, Y.-H. Dai, Y. Qian, "Barzilai-Borwein step size for stochastic gradient descent", NeurIPS 2016;
arXiv:1605.04131v2. Read on the rendered pages of the arXiv PDF (pdftoppm -r 110):
- Algorithm 2, page 6: parameters m (update frequency), x~_0, eta_0 (used in the first epoch only); epoch k:
  g_k = full gradient at x~_k; if k > 0, eta_k = (1/m) ||x~_k - x~_{k-1}||^2 / ((x~_k - x~_{k-1})^T (g_k - g_{k-1}))
  (eq. (3.2)); x_0 = x~_k; m inner steps x_{t+1} = x_t - eta_k (grad f_i(x_t) - grad f_i(x~_k) + g_k); x~_{k+1} = x_m.
- Remark 3.3, page 5: the BB step is divided by m "because in the inner loop for updating x_t, m unbiased gradient
  estimators are added to x_0 to get x_m"; the performance "is not sensitive to the choice of eta_0".
- Section 5.1, page 12: m = 2n in the experiments; eta_0 spans two decades there (no rule is given).

Minibatch version: each inner step uses an independent batch of b distinct indices (core.batches); the inner loop
keeps the paper's 2n samples in the default, i.e. m = round(2n/b) steps, and the divisor of eq. (3.2) is this number
of steps (the number of estimators added, Remark 3.3). Tuned track: the two parameters of Algorithm 2, m (number of
inner steps, first hyperparameter, box centred on 2n/b) and eta_0 (second, box centred on 1/L_mean). m is tuned as
well as eta_0 because, with b = 128, the BB step overshoots at m = 2n/b on ill-conditioned cells: eq. (3.2) gives
eta ~ 1/(m h) with h the curvature of the slow directions that dominate x~_k - x~_{k-1}, while stability needs
eta < 2/L_b, i.e. m > L_b/(2h), which does not shrink with b (measured on phishing, seed 10: the BB quotient grows
to 365 and eta to 2.1 at epoch 15, the gap jumps from 1e-4 to 0.2). Default track: m = round(2n/b) and
eta_0 = 1/L_mean (L_mean = 0.5 mean ||x_i||^2 + lam, cheap): the source gives no rule for eta_0, this one is our
choice. Costs: n gradients per epoch (full gradient) and 2b per inner step (5 passes per epoch at m = 2n/b).
If the BB denominator is not positive (impossible for a strongly convex F unless x~ did not move), the previous step is
kept.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

INNER_SAMPLES = 2          # m = 2n samples per epoch (Section 5.1, page 12)


def mean_constant(prob):
    """L_mean = 0.5 mean_i ||x_i||^2 + lam (no counted work)."""
    return 0.5 * float(prob.feature_stats()[0].mean()) + prob.lam


def default(prob):
    return {"m": float(max(1, round(INNER_SAMPLES * prob.n / prob.b))), "lr0": 1.0 / mean_constant(prob)}


SPEC = {
    "name": "svrg_bb",
    "hypers": {"m": {"center": lambda prob: INNER_SAMPLES * prob.n / prob.b, "kind": "log"},
               "lr0": {"center": lambda prob: 1.0 / mean_constant(prob), "kind": "log"}},
    "fixed": {"order": "iid", "option": "I (last inner iterate)", "m_rounding": "max(1, round(m))"},
    "default": default,       # eta_0 = 1/L_mean: our choice, the source gives no rule (it reports insensitivity)
    "source": "Tan, Ma, Dai, Qian, NeurIPS 2016, arXiv:1605.04131v2: Algorithm 2 and eq. (3.2) (page 6), Remark 3.3 "
              "(page 5), m = 2n (Section 5.1, page 12); read on the rendered PDF pages",
    "needs_dense": False,
}


def full_loss_gradient(prob, W):
    """Gradient of the data term at W, charged n."""
    return prob.full_backproject(prob.full_residuals(W)) / prob.n


def run(prob, cfg, seed, rec):
    n, K, d, lam, b = prob.n, prob.K, prob.d, prob.lam, prob.b
    m = max(1, round(cfg["m"]))                       # inner steps per epoch
    eta = cfg["lr0"]
    stream = core.batches(prob, seed, b, SPEC["fixed"]["order"])
    xt = np.zeros((K, d))                                # x~_k
    prev_x, prev_g = None, None
    rec.note_memory(4 * K * d)                           # x~, its full gradient, and the previous pair
    x = xt
    while not rec.stop and rec.room(n + 2 * b):
        gl = full_loss_gradient(prob, xt)                # data term at x~_k
        gk = gl + lam * xt                               # g_k, full gradient of F
        if prev_x is not None:
            dx = xt - prev_x
            den = float(np.vdot(dx, gk - prev_g))
            if den > 0:
                eta = float(np.vdot(dx, dx)) / den / m   # eq. (3.2)
        prev_x, prev_g = xt, gk
        x = xt.copy()
        for _ in range(m):
            if rec.stop or not rec.room(2 * b):
                break
            idx = next(stream)
            Rx = prob.residuals(x, idx)
            Rr = prob.residuals(xt, idx)
            g = prob.backproject(Rx - Rr, idx) / len(idx) + gl + lam * x   # lam terms of f_i(x)-f_i(x~)+g_k
            x -= eta * g
            rec.after_update(x)
        xt = x                                           # option I: x~_{k+1} = x_m
    return x
